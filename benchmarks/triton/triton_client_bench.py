from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.loadgen import generate_poisson_offsets  # noqa: E402


def _preprocess_f32_chw(
    image_path: Path, resize_size: int = 232, crop_size: int = 224
) -> list[float]:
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
        arr = ((arr - mean) / std).transpose(2, 0, 1)
        return arr.reshape(-1).tolist()


def bench_triton_v2(
    url: str,
    model_name: str,
    image_path: Path,
    rate_rps: float,
    duration_sec: float,
    warmup: int,
    seed: int,
    out_stem: Path,
) -> dict[str, Any]:
    """Benchmark NVIDIA Triton v2 HTTP endpoint using identical Poisson traffic."""
    flat_data = _preprocess_f32_chw(image_path)
    payload = {
        "inputs": [
            {
                "name": "input",
                "shape": [1, 3, 224, 224],
                "datatype": "FP32",
                "data": flat_data,
            }
        ]
    }
    endpoint = f"{url}/v2/models/{model_name}/infer"
    tls = threading.local()

    def get_client() -> httpx.Client:
        c: httpx.Client | None = getattr(tls, "c", None)
        if c is None:
            c = httpx.Client(timeout=30, trust_env=False)
            tls.c = c
        return c

    def send_one(req_id: int, sched_t: float | None) -> dict[str, Any]:
        if sched_t is not None:
            wait = sched_t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        c = get_client()
        t0 = time.perf_counter()
        try:
            r = c.post(endpoint, json=payload)
            t1 = time.perf_counter()
            return {
                "id": req_id,
                "t_send": round(t0, 6),
                "t_recv": round(t1, 6),
                "success": 1 if r.status_code == 200 else 0,
                "status": r.status_code,
                "latency_ms": round((t1 - t0) * 1000.0, 3),
            }
        except Exception as exc:
            t1 = time.perf_counter()
            return {
                "id": req_id,
                "t_send": round(t0, 6),
                "t_recv": round(t1, 6),
                "success": 0,
                "status": type(exc).__name__,
                "latency_ms": round((t1 - t0) * 1000.0, 3),
            }

    with ThreadPoolExecutor(max_workers=8) as wx:
        list(wx.map(lambda i: send_one(i, None), range(warmup)))

    offsets = generate_poisson_offsets(rate_rps, duration_sec, seed=seed)
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=128) as ex:
        futs = [ex.submit(send_one, i, t_start + off) for i, off in enumerate(offsets)]
        rows = [f.result() for f in futs]
    elapsed = time.perf_counter() - t_start

    ok = sorted(float(r["latency_ms"]) for r in rows if r["success"] == 1)
    summary = {
        "backend": "triton",
        "mode": "triton_dynamic",
        "model_name": model_name,
        "workload": "poisson",
        "offered_rate_rps": rate_rps,
        "requests": len(rows),
        "successes": len(ok),
        "failures": len(rows) - len(ok),
        "duration_sec": round(elapsed, 3),
        "throughput_success_rps": round(len(ok) / elapsed, 3) if elapsed > 0 else 0.0,
        "mean_latency_ms": round(statistics.mean(ok), 3) if ok else None,
        "p50_latency_ms": round(float(np.percentile(ok, 50)), 3) if ok else None,
        "p95_latency_ms": round(float(np.percentile(ok, 95)), 3) if ok else None,
        "p99_latency_ms": round(float(np.percentile(ok, 99)), 3) if ok else None,
    }
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    with out_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(
            fp, fieldnames=["id", "t_send", "t_recv", "success", "status", "latency_ms"]
        )
        w.writeheader()
        w.writerows(rows)
    out_stem.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def bench_ort_fallback(
    model_name: str,
    image_path: Path,
    rate_rps: float,
    duration_sec: float,
    warmup: int,
    seed: int,
    port: int,
    out_stem: Path,
) -> dict[str, Any]:
    """Launch ONNX Runtime dynamic-batching baseline server and run identical loadgen workload."""
    from benchmarks.loadgen import run_load

    env = os.environ.copy()
    env["ORT_MODEL_NAME"] = model_name
    env["MAX_BATCH_SIZE"] = "16"
    env["MAX_WAIT_MS"] = "20.0"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "benchmarks.triton.ort_baseline_server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            "1",
            "--log-level",
            "warning",
        ],
        env=env,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(timeout=10, trust_env=False) as c:
            ready = False
            for _ in range(60):
                if proc.poll() is not None:
                    raise RuntimeError(f"ORT server exited early with code {proc.returncode}")
                try:
                    h = c.get(f"{url}/health")
                    if h.status_code == 200:
                        print("ORT baseline server ready:", h.json())
                        ready = True
                        break
                except httpx.HTTPError:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError("ORT baseline server did not start in time")

        return run_load(
            url=url,
            image_path=image_path,
            out_stem=out_stem,
            workload="poisson",
            rate_rps=rate_rps,
            duration_sec=duration_sec,
            warmup=warmup,
            seed=seed,
            slo_ms=80.0,
        ) | {"system": "4060"}
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Triton or ONNX Runtime fallback baseline"
    )
    parser.add_argument("--backend", choices=["triton", "ort"], default="ort")
    parser.add_argument("--url", default="http://127.0.0.1:8001", help="Triton HTTP URL")
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--image", default="test_images/synthetic.jpg")
    parser.add_argument("--rate", type=float, default=60.0)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--port", type=int, default=8009)
    parser.add_argument("--out", default="results/baseline_ort")
    args = parser.parse_args()

    img_path = Path(args.image) if Path(args.image).exists() else _ROOT / args.image
    out_stem = Path(args.out) if Path(args.out).is_absolute() else _ROOT / args.out

    if args.backend == "triton":
        res = bench_triton_v2(
            url=args.url,
            model_name=args.model,
            image_path=img_path,
            rate_rps=args.rate,
            duration_sec=args.duration,
            warmup=args.warmup,
            seed=args.seed,
            out_stem=out_stem,
        )
    else:
        res = bench_ort_fallback(
            model_name=args.model,
            image_path=img_path,
            rate_rps=args.rate,
            duration_sec=args.duration,
            warmup=args.warmup,
            seed=args.seed,
            port=args.port,
            out_stem=out_stem,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
