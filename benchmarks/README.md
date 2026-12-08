# Benchmarking Suite & Methodology

This directory contains the reproducible benchmarking, GPU profiling, telemetry, and analysis suite for `dbserve`.

## Overview of Scripts

- **`make_test_image.py`**: Generates a deterministic 256x256 synthetic RGB test JPEG at `test_images/synthetic.jpg`.
- **`system_info.py`**: Records host OS, CPU, RAM, NVIDIA driver, PyTorch, and CUDA versions to `results/system_info.json`.
- **`profile_model.py`**: Runs isolated GPU kernel sweeps across batch sizes `1..max_batch`, fits linear latency models (`gpu_ms(b) ≈ a + c·b`), and writes `configs/profiles/<model>.json` for the `slo_aware` policy.
- **`loadgen.py`**: Multi-worker HTTP load generator (`ThreadPoolExecutor` + persistent thread-local `httpx.Client` sessions) supporting **closed-loop**, **open-loop Poisson**, and **bursty two-state MMPP** arrival processes.
- **`monitor_gpu.py`**: In-process `pynvml` GPU telemetry sampler recording SM utilization, VRAM usage, temperature, power draw, and SM clocks without WDDM `nvidia-smi.exe` subprocess stalls.
- **`run_suite.py`**: Automated experiment runner with `/health` and `/config` pre-flight validation across policies (`none`, `fixed`, `adaptive`, `slo_aware`) and workloads (`--quick` or full matrix).
- **`analyze.py`**: Computes **pooled raw percentiles** (`p50`, `p95`, `p99`), 95% Student-$t$ confidence intervals across repeats, goodput at SLO, GPU telemetry joins, and 6 publication-style diagnostic figures.
- **`triton/`**: ONNX dynamic-batch exporter (`export_onnx.py`), NVIDIA Triton `config.pbtxt` model definitions, local ONNX Runtime GPU (`CUDAExecutionProvider`) baseline server (`ort_baseline_server.py`), and unified client driver (`triton_client_bench.py`).

## Measured Metrics

1. **Throughput (`rps`)**: Successful HTTP `200` responses divided by measurement duration (excluding warm-up).
2. **Goodput at SLO**: Successful responses completing within `latency_ms <= slo_ms` divided by duration.
3. **Shed Rate**: Fraction of requests proactively rejected with HTTP `503` by `slo_aware` or bounded queue backpressure.
4. **Client End-to-End Latency (`latency_ms`)**: Wall-clock round-trip duration per HTTP request.
5. **Stage Breakdown**: Server-reported `preprocess_ms`, `queue_ms`, `h2d_ms`, `gpu_batch_ms` (`torch.cuda.Event`), and `postprocess_ms`.
6. **Observed Batch Size (`batch_size`)**: Number of concurrent requests grouped into each dispatched GPU forward pass.

## Standard Execution Procedure

1. **Profile the models** (populates `configs/profiles/*.json`):
   ```powershell
   .\.venv\Scripts\python benchmarks/profile_model.py --models resnet18 resnet50 vit_b_16 --max-batch 32
   ```
2. **Run the quick or full benchmark sweep**:
   ```powershell
   .\scripts\bench_quick.ps1
   .\scripts\bench_full.ps1
   ```
3. **Run the ONNX Runtime GPU baseline** (or Triton via `docker compose --profile triton up`):
   ```powershell
   .\scripts\bench_triton_ort.ps1
   ```
4. **Re-analyze or regenerate plots for any run directory**:
   ```powershell
   .\.venv\Scripts\python benchmarks/analyze.py --results-dir results/<timestamp> --slo-ms 80
   ```
