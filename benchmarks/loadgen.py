from __future__ import annotations

import argparse
import contextlib
import csv
import http.client
import json
import math
import mimetypes
import statistics
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from PIL import Image

WorkloadType = Literal["closed", "poisson", "mmpp"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class ArrivalSchedule:
    offsets_sec: list[float]
    workload: WorkloadType
    target_rps: float


@dataclass(frozen=True)
class ImagePayload:
    filename: str
    data: bytes
    mime_type: str
    width: int | None
    height: int | None
    file_size_bytes: int
    rel_path: str


def _guess_mime(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    if guessed and guessed.startswith("image/"):
        return guessed
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    if ext == ".bmp":
        return "image/bmp"
    return "application/octet-stream"


def _load_image_payload(path: Path, base_dir: Path | None = None) -> ImagePayload:
    data = path.read_bytes()
    width: int | None = None
    height: int | None = None
    try:
        with Image.open(path) as im:
            width, height = im.size
    except Exception:
        width, height = None, None
    rel = str(path.relative_to(base_dir)) if base_dir is not None else path.name
    return ImagePayload(
        filename=path.name,
        data=data,
        mime_type=_guess_mime(path),
        width=width,
        height=height,
        file_size_bytes=len(data),
        rel_path=rel.replace("\\", "/"),
    )


def discover_images(
    image_dir: Path,
    manifest_path: Path | None = None,
    max_images: int | None = None,
    seed: int = 42,
) -> list[ImagePayload]:
    """Load image payloads deterministically from a directory or optional JSON manifest."""
    if manifest_path is not None:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = (
            raw_manifest.get("items", raw_manifest)
            if isinstance(raw_manifest, dict)
            else raw_manifest
        )
        paths = [
            image_dir / str(e["path"] if isinstance(e, dict) else e)
            for e in entries
            if (image_dir / str(e["path"] if isinstance(e, dict) else e)).is_file()
        ]
    else:
        paths = sorted(
            p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not paths:
        raise FileNotFoundError(f"No valid images found under {image_dir}")

    if max_images is not None and max_images > 0 and len(paths) > max_images:
        rng = np.random.default_rng(seed)
        indices = sorted(int(i) for i in rng.choice(len(paths), size=max_images, replace=False))
        paths = [paths[i] for i in indices]

    return [_load_image_payload(p, base_dir=image_dir) for p in paths]


def generate_poisson_offsets(rate_rps: float, duration_sec: float, seed: int = 42) -> list[float]:
    """Generate open-loop Poisson arrival offsets (seconds) over [0, duration_sec)."""
    if rate_rps <= 0 or duration_sec <= 0:
        return []
    rng = np.random.default_rng(seed)
    offsets: list[float] = []
    t = 0.0
    while True:
        t += float(rng.exponential(1.0 / rate_rps))
        if t >= duration_sec:
            break
        offsets.append(t)
    return offsets


def generate_mmpp_offsets(
    low_rate_rps: float,
    high_rate_rps: float,
    mean_low_sec: float,
    mean_high_sec: float,
    duration_sec: float,
    seed: int = 42,
) -> list[float]:
    """Generate two-state Markov-Modulated Poisson Process (bursty) arrival offsets."""
    if duration_sec <= 0:
        return []
    rng = np.random.default_rng(seed)
    offsets: list[float] = []
    t = 0.0
    in_high = False
    while t < duration_sec:
        dwell = float(rng.exponential(mean_high_sec if in_high else mean_low_sec))
        state_end = min(duration_sec, t + dwell)
        rate = high_rate_rps if in_high else low_rate_rps
        if rate > 0:
            cur = t
            while True:
                cur += float(rng.exponential(1.0 / rate))
                if cur >= state_end:
                    break
                offsets.append(cur)
        t = state_end
        in_high = not in_high
    return offsets


def _percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo), 3)


def run_load(
    url: str,
    image_path: Path | None = None,
    out_stem: Path = Path("results/loadgen"),
    workload: WorkloadType = "closed",
    concurrency: int = 16,
    requests: int = 300,
    rate_rps: float = 80.0,
    high_rate_rps: float = 200.0,
    duration_sec: float = 10.0,
    warmup: int = 30,
    seed: int = 42,
    slo_ms: float | None = None,
    timeout_sec: float = 30.0,
    image_dir: Path | None = None,
    manifest_path: Path | None = None,
    max_images: int | None = None,
    arrival_offsets: list[float] | None = None,
    image_indices: list[int] | None = None,
    late_threshold_ms: float = 5.0,
    max_open_loop_workers: int = 1024,
) -> dict[str, Any]:
    """Execute closed-loop or open-loop HTTP workload with non-blocking async I/O.

    Open-loop workloads run a dedicated single pacing thread that schedules coroutines onto
    a separate `asyncio` + `httpx.AsyncClient` event loop thread with high bounded capacity
    (`max_open_loop_workers`, default 1024). Even if the inference server stalls and queues
    hundreds of slow requests, the client continues issuing arrivals on schedule without
    thread-pool exhaustion, while explicitly recording `client_saturated_count` separately
    from server-side latency, shedding, and timeouts.
    """
    if image_dir is not None:
        pool = discover_images(
            image_dir=image_dir,
            manifest_path=manifest_path,
            max_images=max_images,
            seed=seed,
        )
        dataset_source = str(image_dir)
    elif image_path is not None:
        pool = [_load_image_payload(image_path)]
        dataset_source = str(image_path)
    else:
        raise ValueError("Either image_path or image_dir must be provided.")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    verify_tls = not url.lower().startswith("http://")

    with httpx.Client(timeout=timeout_sec, trust_env=False, verify=verify_tls) as probe:
        health = probe.get(f"{url}/health").json()
        mode = str(health.get("mode", "unknown"))
        model_name = str(health.get("model_name", "unknown"))

    def _pace_until(target_t: float) -> None:
        """Single-thread coarse sleep followed by short spin for accurate open-loop pacing."""
        remaining = target_t - time.perf_counter()
        if remaining > 0.003:
            time.sleep(remaining - 0.0015)
        while time.perf_counter() < target_t:
            pass

    def _pick_image_indices(count: int, sample_seed: int) -> list[int]:
        if image_indices is not None and len(image_indices) >= count:
            return [int(i) % len(pool) for i in image_indices[:count]]
        if len(pool) == 1:
            return [0] * count
        rng = np.random.default_rng(sample_seed)
        return [int(i) for i in rng.integers(0, len(pool), size=count)]

    def _build_row(
        req_id: int,
        payload: ImagePayload,
        t_sched: float | None,
        t_disp: float | None,
        t_send: float,
        t_recv: float,
        t_window_end: float,
        *,
        status: int | str,
        success: int,
        body: dict[str, Any] | None = None,
        client_saturated: int = 0,
    ) -> dict[str, Any]:
        pacing_lag_ms: float | str = (
            round((t_disp - t_sched) * 1000.0, 3)
            if (t_sched is not None and t_disp is not None)
            else ""
        )
        arrival_lag_ms: float | str = (
            round((t_send - t_sched) * 1000.0, 3) if t_sched is not None else ""
        )
        client_pool_wait_ms: float | str = (
            round((t_send - t_disp) * 1000.0, 3) if t_disp is not None else ""
        )
        late_flag: int | str = (
            int((t_send - t_sched) * 1000.0 > late_threshold_ms) if t_sched is not None else ""
        )
        base: dict[str, Any] = {
            "id": req_id,
            "t_scheduled": round(t_sched, 6) if t_sched is not None else "",
            "t_dispatch": round(t_disp, 6) if t_disp is not None else "",
            "t_send": round(t_send, 6),
            "t_recv": round(t_recv, 6),
            "pacing_lag_ms": pacing_lag_ms,
            "client_pool_wait_ms": client_pool_wait_ms,
            "arrival_lag_ms": arrival_lag_ms,
            "late_arrival": late_flag,
            "client_saturated": client_saturated,
            "in_window": 1 if t_recv <= t_window_end else 0,
            "image": payload.rel_path,
            "mime_type": payload.mime_type,
            "image_width": payload.width if payload.width is not None else "",
            "image_height": payload.height if payload.height is not None else "",
            "file_size_bytes": payload.file_size_bytes,
            "success": success,
            "status": status,
            "latency_ms": round((t_recv - t_send) * 1000.0, 3),
        }
        if success == 1 and body is not None:
            return {
                **base,
                "batch_size": body.get("batch_size", 1),
                "queue_wait_ms": body.get("queue_ms", 0.0),
                "preprocess_ms": body.get("preprocess_ms", 0.0),
                "h2d_ms": body.get("h2d_ms", 0.0),
                "gpu_ms": body.get("gpu_batch_ms", 0.0),
                "postprocess_ms": body.get("postprocess_ms", 0.0),
                "server_total_ms": body.get("server_total_ms", 0.0),
            }
        return {
            **base,
            "batch_size": "",
            "queue_wait_ms": "",
            "preprocess_ms": "",
            "h2d_ms": "",
            "gpu_ms": "",
            "postprocess_ms": "",
            "server_total_ms": "",
        }

    # --- Closed-loop warm-up (excluded from measurements) ---
    if warmup > 0:
        warm_idx = _pick_image_indices(warmup, sample_seed=seed + 1000)
        tls_w = threading.local()
        w_clients: list[httpx.Client] = []
        w_lock = threading.Lock()

        def _warm_one(i: int) -> None:
            c: httpx.Client | None = getattr(tls_w, "client", None)
            if c is None:
                c = httpx.Client(timeout=timeout_sec, trust_env=False, verify=verify_tls)
                tls_w.client = c
                with w_lock:
                    w_clients.append(c)
            p = pool[warm_idx[i]]
            try:
                c.post(
                    f"{url}/predict",
                    files={"file": (p.filename, p.data, p.mime_type)},
                    headers={"X-Deadline-Ms": str(slo_ms)} if slo_ms is not None else None,
                )
            except Exception:
                return

        try:
            with ThreadPoolExecutor(max_workers=min(8, max(1, concurrency))) as wx:
                list(wx.map(_warm_one, range(warmup)))
        finally:
            for c in w_clients:
                c.close()

    planned_count = 0
    offered_window_sec = duration_sec
    t_wall_start = 0.0
    t_wall_end = 0.0
    t_window_wall_end = 0.0
    t_start = 0.0
    max_client_inflight = 0
    client_saturated_count = 0
    unsent_count = 0
    rows: list[dict[str, Any]] = []

    if workload == "closed":
        planned_count = requests
        req_idx = _pick_image_indices(requests, sample_seed=seed)
        tls = threading.local()
        clients_lock = threading.Lock()
        clients: list[httpx.Client] = []
        max_client_inflight = concurrency

        def _init_closed() -> None:
            c = httpx.Client(timeout=timeout_sec, trust_env=False, verify=verify_tls)
            tls.client = c
            with clients_lock:
                clients.append(c)

        def _send_closed(i: int) -> dict[str, Any]:
            c: httpx.Client = getattr(tls, "client", None) or httpx.Client(
                timeout=timeout_sec, trust_env=False, verify=verify_tls
            )
            p = pool[req_idx[i]]
            headers = {"X-Deadline-Ms": str(slo_ms)} if slo_ms is not None else None
            t_send = time.perf_counter()
            try:
                resp = c.post(
                    f"{url}/predict",
                    files={"file": (p.filename, p.data, p.mime_type)},
                    headers=headers,
                )
                t_recv = time.perf_counter()
                if resp.status_code == 200:
                    return _build_row(
                        i,
                        p,
                        None,
                        None,
                        t_send,
                        t_recv,
                        float("inf"),
                        status=200,
                        success=1,
                        body=resp.json(),
                    )
                return _build_row(
                    i,
                    p,
                    None,
                    None,
                    t_send,
                    t_recv,
                    float("inf"),
                    status=resp.status_code,
                    success=0,
                )
            except Exception as exc:
                return _build_row(
                    i,
                    p,
                    None,
                    None,
                    t_send,
                    time.perf_counter(),
                    float("inf"),
                    status=type(exc).__name__,
                    success=0,
                )

        try:
            with ThreadPoolExecutor(max_workers=concurrency, initializer=_init_closed) as ex:
                t_wall_start = time.time()
                t_start = time.perf_counter()
                rows = list(ex.map(_send_closed, range(requests)))
            drain_elapsed = time.perf_counter() - t_start
            t_wall_end = time.time()
            t_window_wall_end = t_wall_end
            offered_window_sec = drain_elapsed
        finally:
            for c in clients:
                c.close()
    else:
        if arrival_offsets is not None:
            offsets = sorted(float(o) for o in arrival_offsets)
        elif workload == "poisson":
            offsets = generate_poisson_offsets(rate_rps, duration_sec, seed=seed)
        else:
            offsets = generate_mmpp_offsets(
                low_rate_rps=rate_rps,
                high_rate_rps=high_rate_rps,
                mean_low_sec=2.0,
                mean_high_sec=1.0,
                duration_sec=duration_sec,
                seed=seed,
            )
        planned_count = len(offsets)
        req_idx = _pick_image_indices(planned_count, sample_seed=seed)

        # Pre-encode multipart bodies ONCE per unique image so workers never burn CPU/GIL
        # building multipart forms or running pure-Python h11/anyio state machines per request.
        parsed_url = urllib.parse.urlparse(url)
        host = parsed_url.hostname or "127.0.0.1"
        port_num = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
        is_https = parsed_url.scheme == "https"
        boundary = "----dbserveopenloop7f3a"
        base_ct = f"multipart/form-data; boundary={boundary}"
        preencoded: dict[int, bytes] = {}
        for idx_i in set(req_idx):
            pl = pool[idx_i]
            preencoded[idx_i] = (
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="file"; filename="{pl.filename}"\r\n'
                    f"Content-Type: {pl.mime_type}\r\n\r\n"
                ).encode()
                + pl.data
                + f"\r\n--{boundary}--\r\n".encode()
            )

        peak_rate = max(rate_rps, high_rate_rps if workload == "mmpp" else rate_rps)
        # Scale blocking-socket worker headroom sensibly without spawning 500+ idle threads
        # when not needed; still large enough to keep slow servers from stalling open-loop load.
        worker_count = min(
            max_open_loop_workers,
            max(concurrency, min(planned_count or 1, 128), int(peak_rate * 5.5)),
        )
        worker_count = max(1, worker_count)

        tls_hc = threading.local()
        conns_lock = threading.Lock()
        all_conns: list[http.client.HTTPConnection] = []
        inflight_lock = threading.Lock()
        inflight_state = {"cur": 0, "max": 0, "saturated": 0}
        t_window_end_val = 0.0

        def _make_conn() -> http.client.HTTPConnection:
            conn: http.client.HTTPConnection = (
                http.client.HTTPSConnection(host, port_num, timeout=timeout_sec)
                if is_https
                else http.client.HTTPConnection(host, port_num, timeout=timeout_sec)
            )
            with conns_lock:
                all_conns.append(conn)
            return conn

        def _get_conn() -> http.client.HTTPConnection:
            conn: http.client.HTTPConnection | None = getattr(tls_hc, "conn", None)
            if conn is None:
                conn = _make_conn()
                tls_hc.conn = conn
            return conn

        def _send_http(
            req_id: int,
            img_i: int,
            sched_t: float,
            disp_t: float,
            was_sat: int,
        ) -> dict[str, Any]:
            payload = pool[img_i]
            mp_body = preencoded[img_i]
            hdrs = {"Content-Type": base_ct, "Connection": "keep-alive"}
            if slo_ms is not None:
                hdrs["X-Deadline-Ms"] = str(slo_ms)

            with inflight_lock:
                inflight_state["cur"] += 1
                if inflight_state["cur"] > inflight_state["max"]:
                    inflight_state["max"] = inflight_state["cur"]

            conn = _get_conn()
            t_send = time.perf_counter()
            try:
                try:
                    conn.request("POST", "/predict", body=mp_body, headers=hdrs)
                    resp = conn.getresponse()
                    raw_resp = resp.read()
                except (http.client.HTTPException, OSError):
                    conn.close()
                    conn = _make_conn()
                    tls_hc.conn = conn
                    conn.request("POST", "/predict", body=mp_body, headers=hdrs)
                    resp = conn.getresponse()
                    raw_resp = resp.read()

                t_recv = time.perf_counter()
                if resp.status == 200:
                    return _build_row(
                        req_id,
                        payload,
                        sched_t,
                        disp_t,
                        t_send,
                        t_recv,
                        t_window_end_val,
                        status=200,
                        success=1,
                        body=json.loads(raw_resp.decode("utf-8")),
                        client_saturated=was_sat,
                    )
                return _build_row(
                    req_id,
                    payload,
                    sched_t,
                    disp_t,
                    t_send,
                    t_recv,
                    t_window_end_val,
                    status=resp.status,
                    success=0,
                    client_saturated=was_sat,
                )
            except Exception as exc:
                return _build_row(
                    req_id,
                    payload,
                    sched_t,
                    disp_t,
                    t_send,
                    time.perf_counter(),
                    t_window_end_val,
                    status=type(exc).__name__,
                    success=0,
                    client_saturated=was_sat,
                )
            finally:
                with inflight_lock:
                    inflight_state["cur"] -= 1

        try:
            with ThreadPoolExecutor(max_workers=worker_count) as ex:
                ready = threading.Barrier(worker_count, timeout=60.0)

                def _prewarm_http(_: int) -> None:
                    _get_conn()
                    ready.wait()

                list(ex.map(_prewarm_http, range(worker_count)))

                t_wall_start = time.time()
                t_start = time.perf_counter()
                t_window_end_val = t_start + duration_sec
                futs = []
                for i, off in enumerate(offsets):
                    sched_t = t_start + off
                    _pace_until(sched_t)
                    disp_t = time.perf_counter()
                    with inflight_lock:
                        was_sat = 1 if inflight_state["cur"] >= worker_count else 0
                        if was_sat:
                            inflight_state["saturated"] += 1
                    futs.append(ex.submit(_send_http, i, req_idx[i], sched_t, disp_t, was_sat))
                t_window_wall_end = time.time()
                rows = [f.result() for f in futs]
            drain_elapsed = time.perf_counter() - t_start
            t_wall_end = time.time()
        finally:
            for c_conn in all_conns:
                with contextlib.suppress(Exception):
                    c_conn.close()

        unsent_count = planned_count - len(rows)
        max_client_inflight = inflight_state["max"]
        client_saturated_count = inflight_state["saturated"]

    ok_rows = [r for r in rows if r["success"] == 1]
    lats = sorted(float(r["latency_ms"]) for r in ok_rows)
    lags = sorted(float(r["arrival_lag_ms"]) for r in rows if r["arrival_lag_ms"] != "")
    pacing_lags = sorted(float(r["pacing_lag_ms"]) for r in rows if r["pacing_lag_ms"] != "")
    pool_waits = sorted(
        float(r["client_pool_wait_ms"]) for r in rows if r["client_pool_wait_ms"] != ""
    )
    shed_count = sum(1 for r in rows if r["status"] == 503)
    timeout_count = sum(1 for r in rows if r["status"] in (504, "ReadTimeout", "TimeoutException"))
    other_fail_count = sum(
        1
        for r in rows
        if r["success"] == 0 and r["status"] not in (503, 504, "ReadTimeout", "TimeoutException")
    )
    total_offered = len(rows)
    unaccounted = planned_count - (
        len(ok_rows) + shed_count + timeout_count + other_fail_count + unsent_count
    )
    late_count = sum(1 for r in rows if r["late_arrival"] == 1)
    past_window_count = sum(1 for r in rows if r["in_window"] == 0)

    t_sends = [float(r["t_send"]) for r in rows if r["t_send"] != ""]
    arrival_window_sec = (
        (max(t_sends) - min(t_sends))
        if (workload != "closed" and len(t_sends) > 1)
        else (offered_window_sec if offered_window_sec > 0 else drain_elapsed)
    )

    ok_within_slo = (
        sum(1 for r in ok_rows if float(r["latency_ms"]) <= slo_ms)
        if slo_ms is not None
        else len(ok_rows)
    )
    ok_in_window = sum(1 for r in ok_rows if r["in_window"] == 1)
    ok_in_window_slo = (
        sum(
            1
            for r in ok_rows
            if r["in_window"] == 1 and (slo_ms is None or float(r["latency_ms"]) <= slo_ms)
        )
        if ok_rows
        else 0
    )

    gaps = sorted(
        float(r["latency_ms"]) - float(r["server_total_ms"])
        for r in ok_rows
        if r["server_total_ms"] != ""
    )

    p95_lag_val = _percentile(lags, 95)
    p95_pool_wait_val = _percentile(pool_waits, 95)
    client_sat_flag = bool(
        client_saturated_count > 0
        or (p95_pool_wait_val is not None and p95_pool_wait_val > late_threshold_ms)
    )
    server_sat_flag = bool(
        (shed_count > 0)
        or (timeout_count > 0)
        or (slo_ms is not None and lats and (_percentile(lats, 95) or 0.0) > slo_ms * 1.5)
    )

    goodput_rps = round(ok_within_slo / drain_elapsed, 3) if drain_elapsed > 0 else 0.0
    actual_arrival_rps = (
        round(total_offered / arrival_window_sec, 3) if arrival_window_sec > 0 else 0.0
    )
    scheduled_arrival_rps = (
        round(planned_count / offered_window_sec, 3) if offered_window_sec > 0 else 0.0
    )
    completion_rate_rps = round(total_offered / drain_elapsed, 3) if drain_elapsed > 0 else 0.0
    in_window_tput_rps = (
        round(ok_in_window / offered_window_sec, 3) if offered_window_sec > 0 else 0.0
    )
    in_window_goodput_rps = (
        round(ok_in_window_slo / offered_window_sec, 3) if offered_window_sec > 0 else 0.0
    )
    deadline_compliance_all = (
        round(ok_within_slo / total_offered, 4)
        if (total_offered > 0 and slo_ms is not None)
        else None
    )
    slo_attainment_ok_only = (
        round(ok_within_slo / len(ok_rows), 4) if (ok_rows and slo_ms is not None) else None
    )

    summary: dict[str, Any] = {
        "mode": mode,
        "model_name": model_name,
        "workload": workload,
        "dataset_source": dataset_source,
        "dataset_pool_size": len(pool),
        "seed": seed,
        "concurrency": concurrency if workload == "closed" else None,
        "offered_rate_rps": rate_rps if workload != "closed" else None,
        "scheduled_arrival_rps": scheduled_arrival_rps if workload != "closed" else None,
        "actual_arrival_rps": actual_arrival_rps if workload != "closed" else None,
        "completion_rate_rps": completion_rate_rps,
        "high_rate_rps": high_rate_rps if workload == "mmpp" else None,
        "planned_requests": planned_count,
        "requests": total_offered,
        "unsent_requests": unsent_count,
        "successes": len(ok_rows),
        "failures": total_offered - len(ok_rows),
        "shed_503": shed_count,
        "timeouts": timeout_count,
        "other_failures": other_fail_count,
        "unaccounted_requests": unaccounted,
        "max_client_inflight": max_client_inflight,
        "client_saturated_count": client_saturated_count,
        "client_saturated_flag": client_sat_flag,
        "server_saturated_flag": server_sat_flag,
        "late_arrivals": late_count,
        "late_arrival_rate": round(late_count / total_offered, 4) if total_offered > 0 else 0.0,
        "late_threshold_ms": late_threshold_ms,
        "past_window_requests": past_window_count,
        "past_window_rate": (
            round(past_window_count / total_offered, 4) if total_offered > 0 else 0.0
        ),
        "rejection_rate": round(shed_count / total_offered, 4) if total_offered > 0 else 0.0,
        "timeout_rate": round(timeout_count / total_offered, 4) if total_offered > 0 else 0.0,
        "offered_window_sec": round(offered_window_sec, 3),
        "arrival_window_sec": round(arrival_window_sec, 3),
        "duration_sec": round(drain_elapsed, 3),
        "t_wall_start": round(t_wall_start, 3),
        "t_window_wall_end": round(t_window_wall_end, 3),
        "t_wall_end": round(t_wall_end, 3),
        "throughput_success_rps": round(len(ok_rows) / drain_elapsed, 3)
        if drain_elapsed > 0
        else 0.0,
        "in_window_throughput_rps": in_window_tput_rps,
        "goodput_rps": goodput_rps,
        "in_window_goodput_rps": in_window_goodput_rps,
        "slo_ms": slo_ms,
        "deadline_compliance_all": deadline_compliance_all,
        "slo_attainment_ok_only": slo_attainment_ok_only,
        "mean_latency_ms": round(statistics.mean(lats), 3) if lats else None,
        "p50_latency_ms": _percentile(lats, 50),
        "p95_latency_ms": _percentile(lats, 95),
        "p99_latency_ms": _percentile(lats, 99),
        "p50_pacing_lag_ms": _percentile(pacing_lags, 50),
        "p95_pacing_lag_ms": _percentile(pacing_lags, 95),
        "p99_pacing_lag_ms": _percentile(pacing_lags, 99),
        "max_pacing_lag_ms": round(pacing_lags[-1], 3) if pacing_lags else None,
        "p50_pool_wait_ms": _percentile(pool_waits, 50),
        "p95_pool_wait_ms": p95_pool_wait_val,
        "max_pool_wait_ms": round(pool_waits[-1], 3) if pool_waits else None,
        "p50_arrival_lag_ms": _percentile(lags, 50),
        "p95_arrival_lag_ms": p95_lag_val,
        "p99_arrival_lag_ms": _percentile(lags, 99),
        "max_arrival_lag_ms": round(lags[-1], 3) if lags else None,
        "client_server_gap_mean_ms": round(statistics.mean(gaps), 3) if gaps else None,
        "client_server_gap_p50_ms": _percentile(gaps, 50),
        "client_server_gap_p95_ms": _percentile(gaps, 95),
        "mean_batch_size_observed": round(
            statistics.mean(float(r["batch_size"]) for r in ok_rows), 3
        )
        if ok_rows
        else None,
        "mean_queue_ms": round(statistics.mean(float(r["queue_wait_ms"]) for r in ok_rows), 3)
        if ok_rows
        else None,
        "mean_gpu_ms": round(statistics.mean(float(r["gpu_ms"]) for r in ok_rows), 3)
        if ok_rows
        else None,
    }

    fieldnames = [
        "id",
        "t_scheduled",
        "t_dispatch",
        "t_send",
        "t_recv",
        "pacing_lag_ms",
        "client_pool_wait_ms",
        "arrival_lag_ms",
        "late_arrival",
        "client_saturated",
        "in_window",
        "image",
        "mime_type",
        "image_width",
        "image_height",
        "file_size_bytes",
        "success",
        "status",
        "latency_ms",
        "batch_size",
        "queue_wait_ms",
        "preprocess_ms",
        "h2d_ms",
        "gpu_ms",
        "postprocess_ms",
        "server_total_ms",
    ]
    with out_stem.with_name(out_stem.name + ".csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    out_stem.with_name(out_stem.name + ".json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop & Open-loop Benchmark Load Generator")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", default="test_images/synthetic.jpg")
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Optional directory of images for deterministic multi-image workloads",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional JSON manifest listing images relative to --image-dir",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on deterministically sampled images from --image-dir",
    )
    parser.add_argument("--workload", choices=["closed", "poisson", "mmpp"], default="closed")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--rate", type=float, default=80.0, help="Poisson/low MMPP rate (req/s)")
    parser.add_argument("--high-rate", type=float, default=200.0, help="MMPP burst rate (req/s)")
    parser.add_argument("--duration", type=float, default=10.0, help="Open-loop duration (sec)")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slo-ms", type=float, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_stem = Path(args.out) if Path(args.out).is_absolute() else root / args.out

    img_dir: Path | None = None
    manifest: Path | None = None
    img_path: Path | None = None
    if args.image_dir:
        img_dir = Path(args.image_dir) if Path(args.image_dir).exists() else root / args.image_dir
        if args.manifest:
            manifest = Path(args.manifest) if Path(args.manifest).exists() else root / args.manifest
    else:
        img_path = Path(args.image) if Path(args.image).exists() else root / args.image

    summary = run_load(
        url=args.url,
        image_path=img_path,
        out_stem=out_stem,
        workload=args.workload,
        concurrency=args.concurrency,
        requests=args.requests,
        rate_rps=args.rate,
        high_rate_rps=args.high_rate,
        duration_sec=args.duration,
        warmup=args.warmup,
        seed=args.seed,
        slo_ms=args.slo_ms,
        image_dir=img_dir,
        manifest_path=manifest,
        max_images=args.max_images,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
