from __future__ import annotations

import argparse
import contextlib
import csv
import http.client
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.loadgen import generate_poisson_offsets  # noqa: E402
from benchmarks.run_experiment import _summarize_gpu_csv  # noqa: E402


def _preprocess_f32_chw_array(
    image_path: Path, resize_size: int = 256, crop_size: int = 224
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Preprocess image to NCHW float32 matching torchvision IMAGENET1K_V2 transforms."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w < h:
            nw, nh = resize_size, max(1, int(round(resize_size * (h / w))))
        else:
            nh, nw = resize_size, max(1, int(round(resize_size * (w / h))))
        rgb = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        left = max(0, (nw - crop_size) // 2)
        top = max(0, (nh - crop_size) // 2)
        cropped = rgb.crop((left, top, left + crop_size, top + crop_size))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        chw = ((arr - mean) / std).transpose(2, 0, 1)
        return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def _build_binary_v2_body(tensor: np.ndarray[Any, np.dtype[np.float32]]) -> tuple[bytes, int]:
    """Encode KServe v2 binary HTTP inference payload (header JSON + raw FP32 bytes)."""
    raw = tensor.tobytes(order="C")
    header = {
        "inputs": [
            {
                "name": "input",
                "shape": list(tensor.shape),
                "datatype": "FP32",
                "parameters": {"binary_data_size": len(raw)},
            }
        ],
        "outputs": [
            {
                "name": "output",
                "parameters": {"binary_data": True},
            }
        ],
    }
    header_bytes = json.dumps(header).encode("utf-8")
    return header_bytes + raw, len(header_bytes)


def _pace_until(target: float) -> None:
    while True:
        rem = target - time.perf_counter()
        if rem <= 0:
            return
        if rem > 0.002:
            time.sleep(rem - 0.001)


def _fetch_model_stats(host: str, port: int, model_name: str) -> dict[str, Any]:
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", f"/v2/models/{model_name}/stats")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status == 200:
            data = json.loads(body.decode("utf-8"))
            models = data.get("model_stats", [])
            return dict(models[0]) if models else {}
        return {}
    finally:
        conn.close()


def _verify_parity_with_pytorch(
    host: str, port: int, model_name: str, tensor: np.ndarray[Any, np.dtype[np.float32]]
) -> dict[str, Any]:
    """Verify Triton ONNX output matches PyTorch resnet50 IMAGENET1K_V2 FP32 logits."""
    body, header_len = _build_binary_v2_body(tensor)
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        conn.request(
            "POST",
            f"/v2/models/{model_name}/infer",
            body=body,
            headers={
                "Content-Type": "application/octet-stream",
                "Inference-Header-Content-Length": str(header_len),
            },
        )
        resp = conn.getresponse()
        raw_resp = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Triton parity call failed: HTTP {resp.status} {raw_resp[:200]!r}")
        r_hdr_len = int(resp.getheader("Inference-Header-Content-Length", "0"))
        triton_logits = np.frombuffer(raw_resp[r_hdr_len:], dtype=np.float32).reshape(1, -1)
    finally:
        conn.close()

    from torchvision.models import ResNet50_Weights, resnet50

    pt_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval()
    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(tensor)).numpy()

    diff = np.abs(triton_logits - pt_logits)
    pt_top1 = int(np.argmax(pt_logits[0]))
    tr_top1 = int(np.argmax(triton_logits[0]))
    return {
        "pytorch_top1": pt_top1,
        "triton_top1": tr_top1,
        "top1_agreement": 1.0 if pt_top1 == tr_top1 else 0.0,
        "max_logit_abs_diff": round(float(np.max(diff)), 6),
        "mean_logit_abs_diff": round(float(np.mean(diff)), 6),
    }


def _stat_counter(stats: dict[str, Any], name: str) -> int:
    return int(stats.get("inference_stats", {}).get(name, {}).get("count", 0))


def _stat_ns(stats: dict[str, Any], name: str) -> int:
    return int(stats.get("inference_stats", {}).get(name, {}).get("ns", 0))


def _run_trial(
    *,
    host: str,
    port: int,
    model_name: str,
    body: bytes,
    header_len: int,
    rate_rps: float,
    duration_sec: float,
    warmup: int,
    slo_ms: float,
    seed: int,
    out_stem: Path,
    rep: int,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/octet-stream",
        "Inference-Header-Content-Length": str(header_len),
    }
    path = f"/v2/models/{model_name}/infer"

    # Warm-up sequential + light concurrency
    wc = http.client.HTTPConnection(host, port, timeout=30)
    try:
        for _ in range(warmup):
            wc.request("POST", path, body=body, headers=headers)
            resp = wc.getresponse()
            resp.read()
            if resp.status != 200:
                raise RuntimeError(f"Warmup HTTP {resp.status}")
    finally:
        wc.close()

    offsets = generate_poisson_offsets(rate_rps, duration_sec, seed=seed)
    planned = len(offsets)
    worker_count = min(1024, max(128, int(rate_rps * 5.5)))

    tls = threading.local()
    all_conns: list[http.client.HTTPConnection] = []
    conns_lock = threading.Lock()
    inflight_lock = threading.Lock()
    inflight_state = {"cur": 0, "max": 0, "saturated": 0}

    def _get_conn() -> http.client.HTTPConnection:
        c: http.client.HTTPConnection | None = getattr(tls, "conn", None)
        if c is None:
            c = http.client.HTTPConnection(host, port, timeout=15)
            tls.conn = c
            with conns_lock:
                all_conns.append(c)
        return c

    def _send(req_id: int, sched_t: float, disp_t: float, was_sat: int) -> dict[str, Any]:
        with inflight_lock:
            inflight_state["cur"] += 1
            if inflight_state["cur"] > inflight_state["max"]:
                inflight_state["max"] = inflight_state["cur"]
        t_send = time.perf_counter()
        try:
            c = _get_conn()
            try:
                c.request("POST", path, body=body, headers=headers)
                resp = c.getresponse()
                resp.read()
                status: int | str = resp.status
            except (http.client.HTTPException, OSError):
                with contextlib.suppress(Exception):
                    c.close()
                c = http.client.HTTPConnection(host, port, timeout=15)
                tls.conn = c
                with conns_lock:
                    all_conns.append(c)
                c.request("POST", path, body=body, headers=headers)
                resp = c.getresponse()
                resp.read()
                status = resp.status
            t_recv = time.perf_counter()
            ok = 1 if status == 200 else 0
            return {
                "id": req_id,
                "t_scheduled": round(sched_t, 6),
                "t_dispatch": round(disp_t, 6),
                "t_send": round(t_send, 6),
                "t_recv": round(t_recv, 6),
                "arrival_lag_ms": round((t_send - sched_t) * 1000.0, 3),
                "status": status,
                "success": ok,
                "latency_ms": round((t_recv - t_send) * 1000.0, 3),
                "client_saturated": was_sat,
            }
        except Exception as exc:
            t_recv = time.perf_counter()
            return {
                "id": req_id,
                "t_scheduled": round(sched_t, 6),
                "t_dispatch": round(disp_t, 6),
                "t_send": round(t_send, 6),
                "t_recv": round(t_recv, 6),
                "arrival_lag_ms": round((t_send - sched_t) * 1000.0, 3),
                "status": type(exc).__name__,
                "success": 0,
                "latency_ms": round((t_recv - t_send) * 1000.0, 3),
                "client_saturated": was_sat,
            }
        finally:
            with inflight_lock:
                inflight_state["cur"] -= 1

    gpu_raw_csv = out_stem.with_name(out_stem.name + "_gpu_raw.csv")
    gpu_active_csv = out_stem.with_name(out_stem.name + "_gpu.csv")
    gpu_proc = subprocess.Popen(
        [
            sys.executable,
            str(_ROOT / "benchmarks" / "monitor_gpu.py"),
            "--out",
            str(gpu_raw_csv),
            "--interval",
            "0.25",
        ]
    )
    time.sleep(0.5)

    stats_before = _fetch_model_stats(host, port, model_name)
    try:
        with ThreadPoolExecutor(max_workers=worker_count) as ex:
            ready = threading.Barrier(worker_count, timeout=60.0)

            def _prewarm(_: int) -> None:
                _get_conn()
                ready.wait()

            list(ex.map(_prewarm, range(worker_count)))

            t_wall_start = time.time()
            t_start = time.perf_counter()
            futs = []
            for i, off in enumerate(offsets):
                sched_t = t_start + off
                _pace_until(sched_t)
                disp_t = time.perf_counter()
                with inflight_lock:
                    was_sat = 1 if inflight_state["cur"] >= worker_count else 0
                    if was_sat:
                        inflight_state["saturated"] += 1
                futs.append(ex.submit(_send, i, sched_t, disp_t, was_sat))
            rows = [f.result() for f in futs]
            elapsed = time.perf_counter() - t_start
            t_wall_end = time.time()
    finally:
        for c in all_conns:
            with contextlib.suppress(Exception):
                c.close()
        gpu_proc.terminate()
        gpu_proc.wait(timeout=5)
    stats_after = _fetch_model_stats(host, port, model_name)

    gpu_summary = _summarize_gpu_csv(
        gpu_raw_csv,
        t_wall_start=t_wall_start,
        t_wall_end=t_wall_end,
        active_out_csv=gpu_active_csv,
    )

    ok_rows = [r for r in rows if r["success"] == 1]
    lats = [float(r["latency_ms"]) for r in ok_rows]
    lags = [float(r["arrival_lag_ms"]) for r in rows]
    send_times = [float(r["t_send"]) for r in rows]
    arr_span = (max(send_times) - min(send_times)) if len(send_times) >= 2 else duration_sec
    good_cnt = sum(1 for v in lats if v <= slo_ms)

    # Triton server-side batching & latency stats delta
    d_req = _stat_counter(stats_after, "success") - _stat_counter(stats_before, "success")
    d_exec = int(stats_after.get("execution_count", 0)) - int(
        stats_before.get("execution_count", 0)
    )
    d_queue_ns = _stat_ns(stats_after, "queue") - _stat_ns(stats_before, "queue")
    d_compute_ns = _stat_ns(stats_after, "compute_infer") - _stat_ns(stats_before, "compute_infer")
    avg_bs = (d_req / d_exec) if d_exec > 0 else None
    avg_queue_ms = (d_queue_ns / d_req / 1e6) if d_req > 0 else None
    avg_compute_ms = (d_compute_ns / d_exec / 1e6) if d_exec > 0 else None

    summary: dict[str, Any] = {
        "backend": "nvidia_triton_24.08_onnxruntime_onnx_fp32_binary_http_v2",
        "model_name": model_name,
        "workload": "poisson",
        "offered_rate_rps": rate_rps,
        "repeat": rep,
        "seed": seed,
        "duration_sec": round(elapsed, 3),
        "arrival_window_sec": round(arr_span, 3),
        "planned_requests": planned,
        "requests": len(rows),
        "successes": len(ok_rows),
        "failures": len(rows) - len(ok_rows),
        "unaccounted_requests": planned - len(rows),
        "client_saturated_count": inflight_state["saturated"],
        "actual_arrival_rps": round(len(rows) / arr_span, 3) if arr_span > 0 else 0.0,
        "throughput_success_rps": round(len(ok_rows) / elapsed, 3) if elapsed > 0 else 0.0,
        "goodput_rps": round(good_cnt / elapsed, 3) if elapsed > 0 else 0.0,
        "slo_ms": slo_ms,
        "deadline_compliance_all": round(good_cnt / planned, 4) if planned > 0 else 0.0,
        "p50_latency_ms": round(float(np.percentile(lats, 50)), 3) if lats else None,
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 3) if lats else None,
        "p99_latency_ms": round(float(np.percentile(lats, 99)), 3) if lats else None,
        "p50_arrival_lag_ms": round(float(np.percentile(lags, 50)), 3) if lags else None,
        "p95_arrival_lag_ms": round(float(np.percentile(lags, 95)), 3) if lags else None,
        "max_arrival_lag_ms": round(float(max(lags)), 3) if lags else None,
        "triton_req_delta": d_req,
        "triton_exec_delta": d_exec,
        "triton_avg_batch_size": round(avg_bs, 3) if avg_bs is not None else None,
        "triton_avg_queue_ms": round(avg_queue_ms, 3) if avg_queue_ms is not None else None,
        "triton_avg_batch_compute_ms": round(avg_compute_ms, 3)
        if avg_compute_ms is not None
        else None,
        "protocol_note": (
            "Pre-decoded FP32 NCHW binary tensor over HTTP v2 (no JPEG decode on server), "
            "onnxruntime_onnx FP32 max_batch_size=16 preferred=[4,8,16] max_queue_delay=20ms."
        ),
        **gpu_summary,
    }
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    with out_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(
            fp,
            fieldnames=[
                "id",
                "t_scheduled",
                "t_dispatch",
                "t_send",
                "t_recv",
                "arrival_lag_ms",
                "status",
                "success",
                "latency_ms",
                "client_saturated",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    out_stem.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Rigorous Triton v2 binary HTTP benchmark")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--image", default="test_images/synthetic.jpg")
    parser.add_argument("--rates", default="30,60,100,140")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--slo-ms", type=float, default=80.0)
    parser.add_argument("--seed-base", type=int, default=2027)
    parser.add_argument("--out-dir", default="results/exp_triton_campaign")
    args = parser.parse_args()

    img_path = Path(args.image) if Path(args.image).exists() else _ROOT / args.image
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else _ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tensor = _preprocess_f32_chw_array(img_path)
    body, header_len = _build_binary_v2_body(tensor)

    print("Verifying Triton vs PyTorch FP32 numerical parity...")
    parity = _verify_parity_with_pytorch(args.host, args.port, args.model, tensor)
    print("PARITY:", json.dumps(parity))
    (out_dir / "parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

    rates = [float(x.strip()) for x in args.rates.split(",") if x.strip()]
    summaries: list[dict[str, Any]] = []
    for rep in range(1, args.repeats + 1):
        for rate in rates:
            seed = args.seed_base + int(rate) * 100 + rep
            stem = out_dir / f"triton_{args.model}_poisson_{int(rate)}_r{rep}"
            s = _run_trial(
                host=args.host,
                port=args.port,
                model_name=args.model,
                body=body,
                header_len=header_len,
                rate_rps=rate,
                duration_sec=args.duration,
                warmup=args.warmup,
                slo_ms=args.slo_ms,
                seed=seed,
                out_stem=stem,
                rep=rep,
            )
            summaries.append(s)
            print(
                f"  [triton r={rate:5.0f} rep={rep}] arr={s['actual_arrival_rps']:6.2f} "
                f"tput={s['throughput_success_rps']:6.2f} gp={s['goodput_rps']:5.2f} "
                f"dc={s['deadline_compliance_all']:.3f} p95={s['p95_latency_ms']}ms "
                f"bs={s['triton_avg_batch_size']} q={s['triton_avg_queue_ms']}ms "
                f"gpu={s['triton_avg_batch_compute_ms']}ms lag95={s['p95_arrival_lag_ms']}ms "
                f"sm={s.get('sm_clock_median_mhz')}MHz csat={s['client_saturated_count']}",
                flush=True,
            )
            time.sleep(2.0)

    (out_dir / "experiment_summaries.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(f"\nSaved {len(summaries)} Triton trials to {out_dir}")


if __name__ == "__main__":
    main()
