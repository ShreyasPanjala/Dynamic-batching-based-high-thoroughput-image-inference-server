# Experiment Protocol

This protocol governs all controlled experiments, correctness evaluations, and performance benchmarks for `dbserve`.

## 1. Hardware & Environment Controls
- Target GPU machine: Windows, Python 3.11.9 (`.venv`), NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB VRAM).
- Capture system metadata (`system_info.json`: OS, CPU, RAM, GPU name, VRAM, driver, CUDA, PyTorch, torchvision, git commit) before every experiment suite.
- **Never** aggregate or average runs from different hardware signatures in the same summary table without explicit hardware grouping.
- Note laptop power/thermal state (AC power recommended, allow brief cooldown between heavy suites).

## 2. Fairness Across Scheduling Policies
When comparing `none`, `fixed`, `adaptive`, and `slo_aware`:
- Hold constant: model (`resnet18`, `resnet50`, `vit_b_16`), precision (FP32 / FP16), input dataset & manifest, random seed, concurrency or arrival rate schedule, warmup count/duration, measured duration, and SLO threshold.
- Warm up the server and CUDA allocator before starting the measurement window.
- Use identical client pacing and timeouts across policies.

## 3. Dataset Assignment
- **ImageNet-V2 Matched Frequency**: Top-1/Top-5 classification accuracy, FP32 vs. FP16 prediction agreement, sequential vs. batched parity, preprocessing equivalence.
- **COCO 2017 `val2017`**: End-to-end serving throughput, latency breakdown, CPU preprocessing load, HTTP transfer overhead, heterogeneous image dimensions. **Never** used for ImageNet classification accuracy.
- **Custom robustness corpus**: Valid edge cases, corrupted image rejection, oversized/decompression-bomb rejection.
- **Synthetic single-image baseline (`test_images/synthetic.jpg`)**: Backward-compatible microbenchmark and regression check only.

## 4. Open-Loop vs. Closed-Loop Workloads
- **Open-loop (Poisson / constant rate)**: Log both `scheduled_ts` and `actual_ts` (arrival lag) to detect coordinated omission or client saturation.
- **Closed-loop (fixed concurrency)**: Record active concurrency, completed/failed/rejected counts, and wall-clock duration.

## 5. Metrics & Statistical Reporting
- Primary serving metrics: throughput (req/s), p50/p95/p99/max latency (ms), SLO attainment / goodput (fraction meeting SLO), error rate, HTTP 429/503 rejection rate, batch size distribution, GPU utilization & VRAM peak.
- Prefer `>= 3` independent repeats for final comparative claims; label single-run smoke benchmarks explicitly.
- Report confidence intervals (e.g., 95% bootstrap or t-interval) and sample sizes (`n`).
- Never suppress outliers, dropped requests, or failed runs.

## 6. Experiment Tracking
- Track experiment parameters, git SHA, hardware signature, dataset manifest hash, and summary metrics locally with MLflow (configured in Phase 4) or versioned JSON/CSV outputs under `results/`.
