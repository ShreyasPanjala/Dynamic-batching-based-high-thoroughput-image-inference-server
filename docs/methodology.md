# Experimental Methodology & Evaluation Protocol

This document defines the workloads, instrumentation boundaries, statistical methods, and external baseline setup for evaluating `dbserve` on a single NVIDIA RTX 4060 Laptop GPU (8 GB VRAM).

## 1. Workloads (`benchmarks/loadgen.py`)

1. **Closed-loop (`--workload closed`)**: $N \in \{1, 4, 16, 32\}$ concurrent client threads each issue a new request immediately after receiving the prior response. Retained for baseline comparability.
2. **Open-loop Poisson (`--workload poisson`)**: Independent exponential inter-arrival times at offered rate $\lambda$ req/s, decoupling arrival rate from server service latency so queue build-up and overload are measured realistically.
3. **Bursty Two-State MMPP (`--workload mmpp`)**: Markov-Modulated Poisson Process alternating between low-rate and high-rate burst states with exponential dwell times.

Warm-up requests are excluded from all timing and throughput calculations.

## 2. Measurement Boundaries

```text
[-------------------------- Client Latency (latency_ms) ---------------------------]
| HTTP / Multipart | [preprocess_ms] | [queue_wait_ms] | [---- server_batch_ms ----] |
                                                         | h2d_ms | gpu_ms | post_ms |
```

- **Throughput**: Successful HTTP `200` responses divided by total measurement duration (req/s).
- **Goodput at SLO**: Successful responses completing with client `latency_ms <= slo_ms` divided by duration.
- **Shed Rate**: Fraction of requests proactively rejected with HTTP `503` by `slo_aware`.
- **Pooled Percentiles (`benchmarks/analyze.py`)**: Raw per-request latencies from all trial `.csv` files in a condition are pooled before computing `p50`, `p95`, and `p99` (never averaging per-trial percentiles). Throughput confidence intervals use the Student-$t$ interval across trial repeats.
- **GPU Telemetry (`benchmarks/monitor_gpu.py`)**: Samples GPU compute utilization, memory used, temperature, power draw, and SM clocks in-process via `pynvml` at 0.5 s intervals (avoiding `nvidia-smi.exe` WDDM subprocess stalls).

## 3. External Baseline (`benchmarks/triton/`)

- `export_onnx.py` exports `resnet18`, `resnet50`, or `vit_b_16` to ONNX with dynamic batch axis (`config.pbtxt` configured with `max_batch_size: 16`, `preferred_batch_size: [4, 8, 16]`, `max_queue_delay_microseconds: 20000`).
- Because Docker and NVIDIA Triton Linux containers are unavailable on the local Windows host without Docker Desktop / WSL2 setup, `ort_baseline_server.py` provides an ONNX Runtime GPU (`CUDAExecutionProvider`) baseline wrapped in the identical dynamic-batching scheduler (`max_batch=16, max_wait_ms=20`) and driven with identical seeded Poisson traffic via `triton_client_bench.py`.
