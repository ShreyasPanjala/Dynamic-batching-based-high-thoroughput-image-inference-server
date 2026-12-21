from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dbserve.models.registry import load_torchvision_model  # noqa: E402
from dbserve.models.runner import ImageModel  # noqa: E402


def _add_torch_cuda_dlls() -> None:
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if torch_lib.exists():
        os.environ["PATH"] = f"{torch_lib}{os.pathsep}{os.environ.get('PATH', '')}"
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))


def _gpu_snapshot() -> dict[str, Any]:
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
        parts = [p.strip() for p in out.splitlines()[0].split(",")]

        def _f(v: str) -> float | None:
            try:
                return float(v)
            except ValueError:
                return None

        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "power_limit_w": _f(parts[2]),
            "sm_clock_mhz": _f(parts[3]),
            "sm_clock_max_mhz": _f(parts[4]),
            "temperature_c": _f(parts[5]),
            "power_draw_w": _f(parts[6]),
            "pstate": parts[7],
        }
    except Exception:
        return {}


def _ensure_fp32_onnx(model_name: str, onnx_path: Path) -> None:
    if onnx_path.exists():
        return
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    net, _, spec, _ = load_torchvision_model(model_name)
    net.eval()
    dummy = torch.randn(1, 3, spec.crop_size, spec.crop_size, dtype=torch.float32)
    torch.onnx.export(
        net,
        (dummy,),
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=17,
    )


def run_parity_benchmark(
    *,
    model_name: str = "resnet50",
    batch_sizes: list[int] | None = None,
    repeats: int = 20,
    warmup: int = 10,
    stabilize_sec: float = 1.5,
    onnx_path: Path | None = None,
    out_stem: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare PyTorch FP32 and ONNX Runtime CUDA EP FP32 under matched conditions.

    Reports two strictly matched timing boundaries for BOTH backends:
      1. `mean_compute_ms`: GPU forward pass on an already-normalized GPU tensor
         (PyTorch `torch.cuda.Event` vs ORT `IOBinding` with pre-allocated CUDA buffers).
      2. `mean_full_batch_ms`: CPU normalized float32 batch -> H2D -> forward -> D2H -> argmax.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for matched PyTorch vs ORT GPU parity benchmark.")

    _add_torch_cuda_dlls()
    import onnxruntime as ort

    bs_list = batch_sizes or [1, 4, 8, 16]
    default_onnx = (
        _ROOT / "benchmarks" / "triton" / "model_repository" / model_name / "1" / "model.onnx"
    )
    resolved_onnx = onnx_path or default_onnx
    _ensure_fp32_onnx(model_name, resolved_onnx)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # PyTorch FP32 model (channels_last=False for fair NCHW match with ONNX FP32)
    pt_model = ImageModel(
        model_name=model_name,
        device="cuda:0",
        precision="fp32",
        channels_last=False,
        pinned_memory=True,
        max_batch_size=max(bs_list),
        top_k=1,
        warmup=True,
    )
    crop = pt_model.spec.crop_size

    # ORT CUDAExecutionProvider session (FP32)
    sess = ort.InferenceSession(
        str(resolved_onnx),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    active_providers = sess.get_providers()
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    if "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(f"CUDAExecutionProvider inactive; got {active_providers}")

    # Numerical logit parity check on bs=4
    parity_x_np = np.random.randn(4, 3, crop, crop).astype(np.float32)
    parity_x_t = torch.from_numpy(parity_x_np).to("cuda:0")
    with torch.inference_mode():
        pt_logits = pt_model.model(parity_x_t).float().cpu().numpy()
    ort_logits = sess.run(None, {input_name: parity_x_np})[0]
    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_logit_diff = float(np.mean(np.abs(pt_logits - ort_logits)))
    top1_agree = float(np.mean(np.argmax(pt_logits, axis=1) == np.argmax(ort_logits, axis=1)))

    # Natural boost stabilization (no forced clocks)
    stab_t = torch.randn(min(16, max(bs_list)), 3, crop, crop, device="cuda:0", dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.inference_mode():
        while time.perf_counter() - t0 < stabilize_sec:
            pt_model.model(stab_t)
    torch.cuda.synchronize()

    gpu_meta_start = _gpu_snapshot()
    results: list[dict[str, Any]] = []

    for b in bs_list:
        cpu_arr = np.random.randn(b, 3, crop, crop).astype(np.float32)
        cpu_tensors = [torch.from_numpy(cpu_arr[i]) for i in range(b)]
        gpu_tensor = torch.from_numpy(cpu_arr).to("cuda:0")

        # --- Backend 1: PyTorch FP32 (NCHW, matched weights) ---
        # Interleave compute-only and full-batch measurements within the same loop so both
        # share identical GPU thermal/clock state (fixes independent-window bs=1 inversion).
        with torch.inference_mode():
            for _ in range(warmup):
                pt_model.model(gpu_tensor)
            torch.cuda.synchronize()
        for _ in range(max(3, warmup // 2)):
            pt_model.infer_timed(cpu_tensors)

        pt_compute_ms: list[float] = []
        pt_full_ms: list[float] = []
        with torch.inference_mode():
            for _ in range(repeats):
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                pt_model.model(gpu_tensor)
                ev_e.record()
                torch.cuda.synchronize()
                pt_compute_ms.append(float(ev_s.elapsed_time(ev_e)))

                ts = time.perf_counter()
                pt_model.infer_timed(cpu_tensors)
                pt_full_ms.append((time.perf_counter() - ts) * 1000.0)
        telem_pt = _gpu_snapshot()

        pt_c_mean = statistics.mean(pt_compute_ms)
        pt_f_mean = statistics.mean(pt_full_ms)
        results.append(
            {
                "backend": "pytorch_fp32_nchw",
                "precision": "fp32",
                "batch_size": b,
                "mean_compute_ms": round(pt_c_mean, 3),
                "median_compute_ms": round(statistics.median(pt_compute_ms), 3),
                "std_compute_ms": round(statistics.stdev(pt_compute_ms), 3)
                if len(pt_compute_ms) > 1
                else 0.0,
                "compute_throughput_sps": round(b / (pt_c_mean / 1000.0), 1),
                "mean_full_batch_ms": round(pt_f_mean, 3),
                "median_full_batch_ms": round(statistics.median(pt_full_ms), 3),
                "std_full_batch_ms": round(statistics.stdev(pt_full_ms), 3)
                if len(pt_full_ms) > 1
                else 0.0,
                "full_batch_throughput_sps": round(b / (pt_f_mean / 1000.0), 1),
                "paired_full_minus_compute_ms": round(pt_f_mean - pt_c_mean, 3),
                "sm_clock_mhz": telem_pt.get("sm_clock_mhz"),
                "temperature_c": telem_pt.get("temperature_c"),
                "power_draw_w": telem_pt.get("power_draw_w"),
            }
        )

        # --- Backend 2: ONNX Runtime CUDAExecutionProvider FP32 (interleaved paired window) ---
        io_binding = sess.io_binding()
        ort_out = torch.empty((b, 1000), dtype=torch.float32, device="cuda:0")
        io_binding.bind_input(
            name=input_name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(gpu_tensor.shape),
            buffer_ptr=gpu_tensor.data_ptr(),
        )
        io_binding.bind_output(
            name=output_name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(ort_out.shape),
            buffer_ptr=ort_out.data_ptr(),
        )

        for _ in range(warmup):
            sess.run_with_iobinding(io_binding)
        torch.cuda.synchronize()
        for _ in range(max(3, warmup // 2)):
            _ = np.argmax(sess.run(None, {input_name: cpu_arr})[0], axis=1)

        ort_compute_ms: list[float] = []
        ort_full_ms: list[float] = []
        for _ in range(repeats):
            ts = time.perf_counter()
            sess.run_with_iobinding(io_binding)
            torch.cuda.synchronize()
            ort_compute_ms.append((time.perf_counter() - ts) * 1000.0)

            ts_f = time.perf_counter()
            stacked = np.stack([t.numpy() for t in cpu_tensors], axis=0)
            logits = sess.run(None, {input_name: stacked})[0]
            _ = np.argmax(logits, axis=1).tolist()
            ort_full_ms.append((time.perf_counter() - ts_f) * 1000.0)
        telem_ort = _gpu_snapshot()

        ort_c_mean = statistics.mean(ort_compute_ms)
        ort_f_mean = statistics.mean(ort_full_ms)
        results.append(
            {
                "backend": "onnxruntime_cuda_fp32",
                "precision": "fp32",
                "batch_size": b,
                "mean_compute_ms": round(ort_c_mean, 3),
                "median_compute_ms": round(statistics.median(ort_compute_ms), 3),
                "std_compute_ms": round(statistics.stdev(ort_compute_ms), 3)
                if len(ort_compute_ms) > 1
                else 0.0,
                "compute_throughput_sps": round(b / (ort_c_mean / 1000.0), 1),
                "mean_full_batch_ms": round(ort_f_mean, 3),
                "median_full_batch_ms": round(statistics.median(ort_full_ms), 3),
                "std_full_batch_ms": round(statistics.stdev(ort_full_ms), 3)
                if len(ort_full_ms) > 1
                else 0.0,
                "full_batch_throughput_sps": round(b / (ort_f_mean / 1000.0), 1),
                "paired_full_minus_compute_ms": round(ort_f_mean - ort_c_mean, 3),
                "sm_clock_mhz": telem_ort.get("sm_clock_mhz"),
                "temperature_c": telem_ort.get("temperature_c"),
                "power_draw_w": telem_ort.get("power_draw_w"),
            }
        )

    payload: dict[str, Any] = {
        "benchmark": "runtime_parity_matched_fp32",
        "model_name": model_name,
        "precision": "fp32",
        "onnx_path": str(resolved_onnx),
        "onnxruntime_version": ort.__version__,
        "ort_active_providers": active_providers,
        "torch_version": torch.__version__,
        "gpu_meta_start": gpu_meta_start,
        "warmup": warmup,
        "repeats": repeats,
        "seed": seed,
        "measured_at": datetime.now(UTC).isoformat(),
        "numerical_parity_bs4": {
            "max_logit_abs_diff": round(max_logit_diff, 6),
            "mean_logit_abs_diff": round(mean_logit_diff, 6),
            "top1_agreement": round(top1_agree, 4),
        },
        "timing_boundary_notes": (
            "mean_compute_ms measures GPU forward pass only on pre-placed normalized CUDA tensors "
            "(PyTorch cuda.Event vs ORT IOBinding + sync). mean_full_batch_ms measures CPU float32 "
            "list -> H2D -> compute -> D2H -> argmax/topk on both backends. Neither is HTTP E2E."
        ),
        "results": results,
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = out_stem or (_ROOT / "results" / f"runtime_parity_{model_name}_{stamp}")
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_name(stem.name + ".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with stem.with_name(stem.name + ".csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print(f"Saved matched parity results to {stem}.json and {stem}.csv")
    print("Numerical parity (bs=4):", payload["numerical_parity_bs4"])
    for r in results:
        print(
            f"  {r['backend']:22s} bs={r['batch_size']:2d} | "
            f"compute={r['mean_compute_ms']:6.3f}ms ({r['compute_throughput_sps']:6.1f} img/s) | "
            f"full={r['mean_full_batch_ms']:6.3f}ms ({r['full_batch_throughput_sps']:6.1f} img/s) | "
            f"sm={r['sm_clock_mhz']}MHz {r['power_draw_w']}W"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Matched PyTorch vs ONNX Runtime CUDA parity benchmark"
    )
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out-stem", default=None)
    args = parser.parse_args()

    run_parity_benchmark(
        model_name=args.model,
        batch_sizes=args.batch_sizes,
        repeats=args.repeats,
        warmup=args.warmup,
        out_stem=Path(args.out_stem) if args.out_stem else None,
    )


if __name__ == "__main__":
    main()
