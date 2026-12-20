from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dbserve.models.runner import ImageModel


def _query_gpu_telemetry() -> dict[str, Any]:
    """Read current GPU telemetry via nvidia-smi without forcing clock/power overrides."""
    fields = (
        "name,driver_version,power.limit,clocks.current.sm,clocks.max.sm,"
        "temperature.gpu,power.draw,pstate"
    )
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return {}
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 8:
            return {}

        def _num(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "power_limit_w": _num(parts[2]),
            "sm_clock_mhz": _num(parts[3]),
            "sm_clock_max_mhz": _num(parts[4]),
            "temperature_c": _num(parts[5]),
            "power_draw_w": _num(parts[6]),
            "pstate": parts[7],
        }
    except Exception:
        return {}


def profile_model(
    model_name: str,
    device: str | None = None,
    precision: str = "fp32",
    max_batch: int = 32,
    repeats: int = 20,
    warmup: int = 10,
    stabilize_sec: float = 1.5,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Profile GPU batch execution time vs batch size and record full hardware metadata."""
    model = ImageModel(
        model_name=model_name,
        device=device,
        precision=precision,
        max_batch_size=max_batch,
        warmup=True,
    )
    batch_sizes = [b for b in (1, 2, 4, 8, 12, 16, 24, 32) if b <= max_batch]
    if max_batch not in batch_sizes:
        batch_sizes.append(max_batch)

    crop = model.spec.crop_size

    # Controlled warm-up window to let natural GPU boost/cuDNN kernels settle (no forced clocks).
    if model.device.type == "cuda" and stabilize_sec > 0:
        stab_tensors = [
            torch.randint(0, 256, (3, crop, crop), dtype=torch.uint8)
            for _ in range(min(16, max_batch))
        ]
        t_stab0 = time.perf_counter()
        while (time.perf_counter() - t_stab0) < stabilize_sec:
            model.infer_timed(stab_tensors)
        torch.cuda.synchronize()

    meta_start = _query_gpu_telemetry() if model.device.type == "cuda" else {}
    measurements: list[dict[str, Any]] = []
    sm_clocks_all: list[float] = []
    temps_all: list[float] = []
    powers_all: list[float] = []

    for b in batch_sizes:
        tensors = [torch.randint(0, 256, (3, crop, crop), dtype=torch.uint8) for _ in range(b)]
        for _ in range(warmup):
            model.infer_timed(tensors)

        gpu_samples: list[float] = []
        h2d_samples: list[float] = []
        post_samples: list[float] = []
        total_samples: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _, timings = model.infer_timed(tensors)
            total_ms = (time.perf_counter() - t0) * 1000.0
            gpu_samples.append(float(timings["gpu_ms"]))
            h2d_samples.append(float(timings["h2d_ms"]))
            post_samples.append(float(timings["postprocess_ms"]))
            total_samples.append(total_ms)

        telem = _query_gpu_telemetry() if model.device.type == "cuda" else {}
        if telem.get("sm_clock_mhz") is not None:
            sm_clocks_all.append(float(telem["sm_clock_mhz"]))
        if telem.get("temperature_c") is not None:
            temps_all.append(float(telem["temperature_c"]))
        if telem.get("power_draw_w") is not None:
            powers_all.append(float(telem["power_draw_w"]))

        mean_gpu_ms = statistics.mean(gpu_samples)
        mean_total_ms = statistics.mean(total_samples)
        samples_per_sec = (b / (mean_gpu_ms / 1000.0)) if mean_gpu_ms > 0 else 0.0
        server_sps = (b / (mean_total_ms / 1000.0)) if mean_total_ms > 0 else 0.0
        measurements.append(
            {
                "batch_size": b,
                "mean_h2d_ms": round(statistics.mean(h2d_samples), 3),
                "mean_gpu_ms": round(mean_gpu_ms, 3),
                "std_gpu_ms": round(statistics.stdev(gpu_samples), 3)
                if len(gpu_samples) > 1
                else 0.0,
                "mean_postprocess_ms": round(statistics.mean(post_samples), 3),
                "mean_server_batch_ms": round(mean_total_ms, 3),
                "std_server_batch_ms": round(statistics.stdev(total_samples), 3)
                if len(total_samples) > 1
                else 0.0,
                "gpu_throughput_sps": round(samples_per_sec, 1),
                "server_batch_throughput_sps": round(server_sps, 1),
                "sm_clock_mhz": telem.get("sm_clock_mhz"),
                "temperature_c": telem.get("temperature_c"),
                "power_draw_w": telem.get("power_draw_w"),
            }
        )

    xs = np.array([m["batch_size"] for m in measurements], dtype=np.float64)
    ys = np.array([m["mean_gpu_ms"] for m in measurements], dtype=np.float64)
    if len(xs) >= 2:
        slope, intercept = np.polyfit(xs, ys, 1)
    else:
        slope, intercept = 0.5, float(ys[0])

    payload: dict[str, Any] = {
        "model_name": model_name,
        "device": str(model.device),
        "precision": model.precision,
        "gpu_name": meta_start.get("gpu_name"),
        "driver_version": meta_start.get("driver_version"),
        "power_limit_w": meta_start.get("power_limit_w"),
        "sm_clock_mhz_median": round(statistics.median(sm_clocks_all), 1)
        if sm_clocks_all
        else None,
        "sm_clock_max_mhz": meta_start.get("sm_clock_max_mhz"),
        "temperature_c_mean": round(statistics.mean(temps_all), 1) if temps_all else None,
        "power_draw_w_mean": round(statistics.mean(powers_all), 2) if powers_all else None,
        "torch_version": torch.__version__,
        "profiled_at": datetime.now(UTC).isoformat(),
        "max_batch": max_batch,
        "repeats": repeats,
        "warmup": warmup,
        "linear_fit": {
            "intercept_ms": round(max(0.0, float(intercept)), 4),
            "slope_ms": round(max(0.01, float(slope)), 4),
        },
        "measurements": measurements,
    }

    target_dir = out_dir or (Path(__file__).resolve().parent.parent / "configs" / "profiles")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_file = target_dir / f"{model_name}.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved profile to {out_file}")
    print(
        f"  GPU={payload['gpu_name']} driver={payload['driver_version']} "
        f"sm_med={payload['sm_clock_mhz_median']}MHz "
        f"temp={payload['temperature_c_mean']}C pwr={payload['power_draw_w_mean']}W"
    )
    print(json.dumps(payload["linear_fit"], indent=2))
    for m in measurements:
        print(
            f"  bs={m['batch_size']:2d}: gpu={m['mean_gpu_ms']:6.3f}ms "
            f"srv={m['mean_server_batch_ms']:6.3f}ms "
            f"| {m['gpu_throughput_sps']:7.1f} img/s (gpu) "
            f"| sm={m['sm_clock_mhz']}MHz {m['power_draw_w']}W"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile GPU latency vs batch size")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "resnet50", "vit_b_16"],
        help="Model names to profile",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", default=None, help="Override precision (fp32/fp16)")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--stabilize-sec", type=float, default=1.5)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    for model_name in args.models:
        prec = args.precision or ("fp32" if model_name == "resnet18" else "fp16")
        profile_model(
            model_name=model_name,
            device=args.device,
            precision=prec,
            max_batch=args.max_batch,
            repeats=args.repeats,
            warmup=args.warmup,
            stabilize_sec=args.stabilize_sec,
            out_dir=out_dir,
        )


if __name__ == "__main__":
    main()
