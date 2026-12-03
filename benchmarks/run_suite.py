from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarks.analyze import analyze_directory  # noqa: E402
from benchmarks.loadgen import WorkloadType, run_load  # noqa: E402


def start_server(
    mode: str,
    model_name: str,
    precision: str,
    port: int,
    max_batch: int = 16,
    max_wait_ms: float = 20.0,
    slo_ms: float = 50.0,
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["BATCH_MODE"] = mode
    env["MODEL_NAME"] = model_name
    env["PRECISION"] = precision
    env["MAX_BATCH_SIZE"] = str(max_batch)
    env["MAX_WAIT_MS"] = str(max_wait_ms)
    env["SLO_MS"] = str(slo_ms)
    env["PREPROCESS_WORKERS"] = "0"
    env["LOG_LEVEL"] = "WARNING"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "dbserve.app:app",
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
    with httpx.Client(timeout=10, trust_env=False) as client:
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
            try:
                h = client.get(f"{url}/health")
                c = client.get(f"{url}/config")
                if h.status_code == 200 and c.status_code == 200:
                    h_data = h.json()
                    c_data = c.json()
                    if h_data.get("mode") != mode or c_data.get("model_name") != model_name:
                        raise RuntimeError(
                            f"Verification mismatch: expected ({mode}, {model_name}), "
                            f"got ({h_data.get('mode')}, {c_data.get('model_name')})"
                        )
                    return proc
            except httpx.HTTPError:
                time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"Server at {url} did not become healthy in time")


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate full benchmark suite across policies")
    parser.add_argument("--quick", action="store_true", help="Run ~2-3 min smoke sweep")
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--system", default="4060")
    parser.add_argument("--slo-ms", type=float, default=80.0)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / "results" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    img_path = root / "test_images" / "synthetic.jpg"

    if args.quick:
        models = [("resnet50", "fp16")]
        policies = ["none", "fixed", "adaptive", "slo_aware"]
        workloads: list[tuple[WorkloadType, list[int | float]]] = [
            ("closed", [4, 16, 32]),
            ("poisson", [60.0, 140.0]),
        ]
        repeats = 1
        closed_reqs = 120
        open_dur = 5.0
    else:
        models = [("resnet18", "fp32"), ("resnet50", "fp16"), ("vit_b_16", "fp16")]
        policies = ["none", "fixed", "adaptive", "slo_aware"]
        workloads = [
            ("closed", [1, 4, 16, 32]),
            ("poisson", [40.0, 80.0, 140.0]),
            ("mmpp", [40.0, 80.0]),
        ]
        repeats = 3
        closed_reqs = 300
        open_dur = 8.0

    for model_name, precision in models:
        for mode in policies:
            print(f"\n=== Benchmarking model={model_name} ({precision}) mode={mode} ===")
            gpu_log = run_dir / f"{args.system}_{model_name}_{mode}_gpu.csv"
            gpu_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(root / "benchmarks" / "monitor_gpu.py"),
                    "--out",
                    str(gpu_log),
                    "--interval",
                    "0.5",
                ]
            )
            srv_proc = start_server(
                mode=mode,
                model_name=model_name,
                precision=precision,
                port=args.port,
                slo_ms=args.slo_ms,
            )
            url = f"http://127.0.0.1:{args.port}"
            try:
                for wl, levels in workloads:
                    for lvl in levels:
                        for r in range(1, repeats + 1):
                            stem = run_dir / f"{args.system}_{model_name}_{mode}_{wl}_{lvl}_r{r}"
                            summary = run_load(
                                url=url,
                                image_path=img_path,
                                out_stem=stem,
                                workload=wl,
                                concurrency=int(lvl) if wl == "closed" else 16,
                                requests=closed_reqs,
                                rate_rps=float(lvl),
                                duration_sec=open_dur,
                                warmup=20 if args.quick else 30,
                                seed=42 + r,
                                slo_ms=args.slo_ms,
                            )
                            summary["system"] = args.system
                            stem.with_suffix(".json").write_text(
                                __import__("json").dumps(summary, indent=2), encoding="utf-8"
                            )
                            print(
                                f"  [{wl} lvl={lvl} r={r}] rps={summary['throughput_success_rps']} "
                                f"p95={summary['p95_latency_ms']}ms bs={summary['mean_batch_size_observed']}"
                            )
            finally:
                srv_proc.terminate()
                srv_proc.wait(timeout=10)
                gpu_proc.terminate()
                gpu_proc.wait(timeout=5)

    df = analyze_directory(run_dir, slo_ms=args.slo_ms)
    print(f"\nSuite completed! Summary saved under {run_dir}:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
