from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np

WorkloadType = Literal["closed", "poisson", "mmpp"]


@dataclass(frozen=True)
class ArrivalSchedule:
    offsets_sec: list[float]
    workload: WorkloadType
    target_rps: float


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
    image_path: Path,
    out_stem: Path,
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
) -> dict[str, Any]:
    """Execute closed-loop or open-loop HTTP workload using non-starving worker threads."""
    data = image_path.read_bytes()
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=timeout_sec, trust_env=False) as probe:
        health = probe.get(f"{url}/health").json()
        mode = str(health.get("mode", "unknown"))
        model_name = str(health.get("model_name", "unknown"))

    tls = threading.local()

    def get_client() -> httpx.Client:
        c: httpx.Client | None = getattr(tls, "client", None)
        if c is None:
            c = httpx.Client(timeout=timeout_sec, trust_env=False)
            tls.client = c
        return c

    def send_one(req_id: int, scheduled_send_t: float | None = None) -> dict[str, Any]:
        if scheduled_send_t is not None:
            wait = scheduled_send_t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        c = get_client()
        t_send = time.perf_counter()
        headers = {"X-Deadline-Ms": str(slo_ms)} if slo_ms is not None else None
        try:
            resp = c.post(
                f"{url}/predict",
                files={"file": ("image.jpg", data, "image/jpeg")},
                headers=headers,
            )
            t_recv = time.perf_counter()
            lat_ms = (t_recv - t_send) * 1000.0
            if resp.status_code == 200:
                body = resp.json()
                return {
                    "id": req_id,
                    "t_send": round(t_send, 6),
                    "t_recv": round(t_recv, 6),
                    "success": 1,
                    "status": 200,
                    "latency_ms": round(lat_ms, 3),
                    "batch_size": body.get("batch_size", 1),
                    "queue_wait_ms": body.get("queue_ms", 0.0),
                    "preprocess_ms": body.get("preprocess_ms", 0.0),
                    "h2d_ms": body.get("h2d_ms", 0.0),
                    "gpu_ms": body.get("gpu_batch_ms", 0.0),
                    "postprocess_ms": body.get("postprocess_ms", 0.0),
                    "server_total_ms": body.get("server_total_ms", 0.0),
                }
            return {
                "id": req_id,
                "t_send": round(t_send, 6),
                "t_recv": round(t_recv, 6),
                "success": 0,
                "status": resp.status_code,
                "latency_ms": round(lat_ms, 3),
                "batch_size": "",
                "queue_wait_ms": "",
                "preprocess_ms": "",
                "h2d_ms": "",
                "gpu_ms": "",
                "postprocess_ms": "",
                "server_total_ms": "",
            }
        except Exception as exc:
            t_recv = time.perf_counter()
            return {
                "id": req_id,
                "t_send": round(t_send, 6),
                "t_recv": round(t_recv, 6),
                "success": 0,
                "status": type(exc).__name__,
                "latency_ms": round((t_recv - t_send) * 1000.0, 3),
                "batch_size": "",
                "queue_wait_ms": "",
                "preprocess_ms": "",
                "h2d_ms": "",
                "gpu_ms": "",
                "postprocess_ms": "",
                "server_total_ms": "",
            }

    # Warm-up excluded from measurements
    if warmup > 0:
        with ThreadPoolExecutor(max_workers=min(8, max(1, concurrency))) as wx:
            list(wx.map(lambda i: send_one(i, None), range(warmup)))

    if workload == "closed":
        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            rows = list(ex.map(lambda i: send_one(i, None), range(requests)))
        elapsed = time.perf_counter() - t_start
    else:
        if workload == "poisson":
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
        worker_count = min(256, max(concurrency, 64, int(max(rate_rps, high_rate_rps) * 2)))
        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=worker_count) as ex:
            futs = [ex.submit(send_one, i, t_start + off) for i, off in enumerate(offsets)]
            rows = [f.result() for f in futs]
        elapsed = time.perf_counter() - t_start

    ok_rows = [r for r in rows if r["success"] == 1]
    lats = sorted(float(r["latency_ms"]) for r in ok_rows)
    shed_count = sum(1 for r in rows if r["status"] == 503)
    goodput_rps = (
        round(sum(1 for r in ok_rows if float(r["latency_ms"]) <= slo_ms) / elapsed, 3)
        if (slo_ms is not None and elapsed > 0)
        else round(len(ok_rows) / elapsed, 3)
        if elapsed > 0
        else 0.0
    )

    summary: dict[str, Any] = {
        "mode": mode,
        "model_name": model_name,
        "workload": workload,
        "concurrency": concurrency if workload == "closed" else None,
        "offered_rate_rps": rate_rps if workload != "closed" else None,
        "requests": len(rows),
        "successes": len(ok_rows),
        "failures": len(rows) - len(ok_rows),
        "shed_503": shed_count,
        "duration_sec": round(elapsed, 3),
        "throughput_success_rps": round(len(ok_rows) / elapsed, 3) if elapsed > 0 else 0.0,
        "goodput_rps": goodput_rps,
        "slo_ms": slo_ms,
        "mean_latency_ms": round(statistics.mean(lats), 3) if lats else None,
        "p50_latency_ms": _percentile(lats, 50),
        "p95_latency_ms": _percentile(lats, 95),
        "p99_latency_ms": _percentile(lats, 99),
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
        "t_send",
        "t_recv",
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
    with out_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    out_stem.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop & Open-loop Benchmark Load Generator")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", default="test_images/synthetic.jpg")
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
    img_path = Path(args.image) if Path(args.image).exists() else root / args.image
    out_stem = Path(args.out) if Path(args.out).is_absolute() else root / args.out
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
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
