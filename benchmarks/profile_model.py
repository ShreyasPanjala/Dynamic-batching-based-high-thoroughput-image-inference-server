from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dbserve.models.runner import ImageModel


def profile_model(
    model_name: str,
    device: str | None = None,
    precision: str = "fp32",
    max_batch: int = 32,
    repeats: int = 20,
    warmup: int = 5,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Profile GPU batch execution time vs batch size and fit linear latency model a + c*b."""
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
    measurements: list[dict[str, Any]] = []

    for b in batch_sizes:
        tensors = [torch.randint(0, 256, (3, crop, crop), dtype=torch.uint8) for _ in range(b)]
        for _ in range(warmup):
            model.infer_timed(tensors)

        gpu_samples: list[float] = []
        total_samples: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _, timings = model.infer_timed(tensors)
            total_ms = (time.perf_counter() - t0) * 1000.0
            gpu_samples.append(float(timings["gpu_ms"]))
            total_samples.append(total_ms)

        mean_gpu_ms = statistics.mean(gpu_samples)
        mean_total_ms = statistics.mean(total_samples)
        samples_per_sec = (b / (mean_gpu_ms / 1000.0)) if mean_gpu_ms > 0 else 0.0
        measurements.append(
            {
                "batch_size": b,
                "mean_gpu_ms": round(mean_gpu_ms, 3),
                "std_gpu_ms": round(statistics.stdev(gpu_samples), 3)
                if len(gpu_samples) > 1
                else 0.0,
                "mean_server_batch_ms": round(mean_total_ms, 3),
                "gpu_throughput_sps": round(samples_per_sec, 1),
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
        "max_batch": max_batch,
        "repeats": repeats,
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
    print(json.dumps(payload["linear_fit"], indent=2))
    for m in measurements:
        print(
            f"  bs={m['batch_size']:2d}: gpu_ms={m['mean_gpu_ms']:6.3f} +/- {m['std_gpu_ms']:5.3f} ms "
            f"| {m['gpu_throughput_sps']:8.1f} img/s"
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
    args = parser.parse_args()

    for model_name in args.models:
        prec = args.precision or ("fp32" if model_name == "resnet18" else "fp16")
        profile_model(
            model_name=model_name,
            device=args.device,
            precision=prec,
            max_batch=args.max_batch,
            repeats=args.repeats,
        )


if __name__ == "__main__":
    main()
