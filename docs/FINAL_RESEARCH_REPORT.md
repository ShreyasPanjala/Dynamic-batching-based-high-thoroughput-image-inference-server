# Final Research Report — `dbserve` Post-Audit Remediation & Held-Out Evaluation

> **Scientific Integrity Notice (2026-12-21)**: Earlier Phase 8 smoke numbers (`results/exp_smoke_20261220_194204/`) and the prior sequential ORT comparison (`results/runtime_parity_resnet50_fp32.json`) have been **withdrawn** from comparative claims and preserved with `INVALID_FOR_COMPARISON.md` notices.  
> Every figure below is measured directly on `Windows-10-10.0.26300-SP0`, Python `3.11.9`, **NVIDIA GeForce RTX 4060 Laptop GPU** (`8188 MiB`, driver `621.40`, `torch==2.11.0+cu128`) with **no forced GPU clock locking**.  
> **Experiment Status**: The held-out **36-run comparison (`seed_base=900`, `n=3` repeats × `10 s`/run)** is complete and reported below. The **full 75-run matrix (`results/exp_full_matrix_frozen/`) remains incomplete** (partial `none` `r=1` trials at 10/30/60/100 RPS only). **Triton benchmarking and remote CI remain unverified.**

---

## 1. Quality, Dataset, and Robustness Verification Scope
- **Automated Tests (before cleanup)**: **`78/78` passed** locally, **`84%` code coverage** (`pytest --cov=dbserve --cov-report=term-missing`, excluding `benchmarks/analyze.py` headless `Agg` backend fix applied during cleanup).
- **Robustness Corpus (`data/manifests/robustness.json`, `cpu`, `seed=2026`)**: **`15/15` passed** (`valid=10`, `corrupted=4`, `rejected=1`).
- **COCO 2017 `val2017` (`data/manifests/coco_val2017.json`)**: **`5,000` images** verified; used for realistic end-to-end serving benchmarks.
- **ImageNet-V2 Matched Frequency (`data/manifests/imagenetv2.json`)**: **`10,000` images** across `1,000` numeric classes verified; **accuracy evaluation currently covers only the `500`-image `resnet18` subset** (`seed=42`, `cuda:0`: FP32 Top-1 `0.5900`, Top-5 `0.8220`, FP16 Top-1 `0.5900`, FP32/FP16 agreement `1.0000`, sequential/batched agreement `1.0000`). Full `n=10,000` and `resnet50`/`vit_b_16` accuracy evaluations remain pending.

---

## 2. Engineering Fixes Completed in Post-Audit Remediation
See [POST_AUDIT_REMEDIATION.md](POST_AUDIT_REMEDIATION.md) for the complete finding-by-finding trace. Key fixes:
- **Decoupled open-loop load generator (`benchmarks/loadgen.py`)**: Single pacing thread + `http.client.HTTPConnection` keep-alive pool with pre-encoded raw multipart bytes and generous bounded worker headroom (`unaccounted_requests=0`, `unsent_requests=0`, `client_saturated_count=0` across all 36/36 held-out trials at 30–100 RPS; `33/36` trials achieved `p95_arrival_lag_ms <= 5.0 ms`).
- **Scheduler & API hardening (`src/dbserve/`)**: Added time-based residual decay and controlled single-request recovery probes (`probe_interval_ms=500 ms`) to `GoodputAwarePolicy`; added optional Earliest Deadline First (`use_edf=True`) ordering; validated `X-Deadline-Ms` (`HTTP 400` on invalid/non-finite); enforced `AdmissionController` on `/predict/batch`; added `strict_profile=True` compatibility checking.
- **Active-window GPU telemetry & provenance (`benchmarks/run_experiment.py`, `benchmarks/analyze.py`, `benchmarks/monitor_gpu.py`)**: Sliced GPU CSVs strictly to `[t_wall_start, t_wall_end]`, fixed dot-filename CSV lookup and `policy_label` grouping in `analyze.py`, hardened `monitor_gpu.py` against transient NVML errors, and logged complete configs to MLflow.

---

## 3. Held-Out 36-Run Comparison (`results/exp_compare_v2_fixed_heldout`, `seed_base=900`, `slo_ms = 80 ms`)
*`resnet50` FP16, COCO `val2017`, `n=3` repeats × `10 s`/run, `preprocess_workers=4`, `unaccounted=0`, `unsent=0`, `client_saturated=0` on all 36/36 trials.*

> **Metric Distinction:** **Throughput (RPS)** measures all successful HTTP `200` predictions per second. **Goodput (RPS)** and **Deadline Compliance (DC)** measure only predictions completing within `latency_ms <= 80.0 ms` out of all offered requests.

| Rate | Policy | Throughput (RPS ± 95% CI) | Goodput ≤80 ms (RPS ± 95% CI) | DC (All) | Shed (%) | Pooled p95 (ms) | Avg Batch | GPU Util (%) | SM MHz | Power (W) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | `fixed` | `29.52 ± 3.45` | **`24.80 ± 3.62`** | **0.8401** | 0.0% | 100.3 | 1.97 | 26.0 | 562 | 6.19 |
| 30 | `adaptive` | `28.27 ± 4.95` | `23.16 ± 8.76` | 0.8153 | 0.0% | 1559.8* | 3.39 | 26.0 | 525 | 5.70 |
| 30 | `goodput_v1` | `24.85 ± 2.09` | `22.59 ± 1.77` | 0.7658 | 15.8% | **84.8** | 1.02 | 31.7 | 660 | 5.49 |
| 30 | `goodput_v2` | `10.56 ± 19.14` | `9.13 ± 17.28` | 0.3097 | 64.2% | 97.2 | 1.02 | 21.8 | 332 | 3.31 |
| 60 | `adaptive` | `58.31 ± 4.58` | **`45.32 ± 7.45`** | **0.7773** | 0.0% | 103.8 | 3.32 | 29.9 | 900 | 7.40 |
| 60 | `fixed` | `58.36 ± 4.62` | `41.58 ± 2.96` | 0.7125 | 0.0% | 112.2 | 3.38 | 28.9 | 792 | 7.43 |
| 60 | `goodput_v1` | `28.19 ± 0.93` | `22.29 ± 3.69` | 0.3818 | 51.7% | **97.5** | 1.01 | 30.5 | 642 | 6.69 |
| 60 | `goodput_v2` | `13.89 ± 4.12` | `10.13 ± 3.22` | 0.1733 | 76.2% | 111.4 | 1.00 | 25.4 | 420 | 4.16 |
| 100 | `adaptive` | **`99.46 ± 1.43`** | **`38.19 ± 8.40`** | **0.3839** | 0.0% | 349.4 | 8.81 | 27.7 | 788 | 9.12 |
| 100 | `fixed` | `97.83 ± 7.55` | `33.12 ± 5.67` | 0.3353 | 0.9% | 463.9 | 5.95 | 25.2 | 898 | 9.26 |
| 100 | `goodput_v1` | `19.40 ± 2.92` | `9.90 ± 3.57` | 0.0996 | 80.5% | **129.1** | 1.00 | 30.1 | 460 | 5.18 |
| 100 | `goodput_v2` | `3.06 ± 2.35` | `1.32 ± 2.41` | 0.0133 | **96.9%** | 431.6 | 1.00 | 8.2 | **210** | **1.94** |

*\*`adaptive r=30` pooled p95 reflects one outlier repeat (`r2`, `480 MHz`, `p95 = 1872.7 ms`); `r1` was `176.3 ms` and `r3` was `83.7 ms`.*

### Key Scientific Findings (Honest Negative Result for `goodput_aware`)
1. **`adaptive` and `fixed` outperform `goodput_v1` and `goodput_v2` under medium-to-high workloads (`60–100 req/s`)**: At `60 req/s`, `adaptive` achieves `45.32 req/s` goodput (`77.7%` DC) vs. `22.29 req/s` (`goodput_v1`) and `10.13 req/s` (`goodput_v2`). At `100 req/s`, `adaptive` achieves `38.19 req/s` goodput (`38.4%` DC) vs. `9.90 req/s` (`goodput_v1`) and `1.32 req/s` (`goodput_v2`).
2. **Evidence-supported explanation — GPU clock starvation (not conclusively established causation)**: Raising `response_overhead_ms` from `2.0 ms` to the empirical median `6.7 ms` (`configs/response_overhead_calibration.json`) plus `uncertainty_z=0.5` pushed `goodput_v2`'s `bs=1` completion estimates near the `80 ms` SLO, shedding `64.2%–96.9%` of requests before batches could coalesce (`bs = 1.00–1.02`). In the observed telemetry, this coincided with SM clocks dropping to `210–420 MHz` (`1.94–4.16 W`) compared to `788–900 MHz` (`7.40–9.26 W`) under `adaptive`/`fixed`. Because GPU clocks were not locked in a controlled ablation, GPU clock starvation is an **evidence-supported explanation**, not conclusively established causation.
3. **Surviving-request latency vs. system goodput**: `goodput_v1` achieved the lowest **conditional p95 latency among non-shed requests** (`84.8 / 97.5 / 129.1 ms`), but at the cost of shedding `15.8%–80.5%` of offered traffic, lowering overall deadline compliance.

---

## 4. Interleaved Paired Runtime Parity: PyTorch FP32 vs ONNX Runtime CUDA EP FP32
*Source: `results/runtime_parity_resnet50_fp32_paired.{json,csv}`. Interleaved measurements inside a single loop (`IMAGENET1K_V2`, FP32 NCHW, all 8/8 rows at `2640.0 MHz`, `full > compute` on every row). Numerical parity at `bs=4`: `max_logit_abs_diff = 0.003372`, `mean_logit_abs_diff = 0.000489`, **`top1_agreement = 1.0000`**.*

| Backend | BS | Compute-Only (ms) | Compute (img/s) | Full Batch (ms) | Full (img/s) | SM MHz | Power (W) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytorch_fp32_nchw` | 1 | 14.36 | 69.6 | 15.10 | 66.2 | 2640 | — |
| `onnxruntime_cuda_fp32` | 1 | **5.34** | **187.3** | **6.33** | **158.0** | 2640 | — |
| `pytorch_fp32_nchw` | 4 | 14.37 | 278.4 | 15.67 | 255.3 | 2640 | — |
| `onnxruntime_cuda_fp32` | 4 | **6.66** | **600.6** | **8.63** | **463.5** | 2640 | — |
| `pytorch_fp32_nchw` | 8 | 12.76 | 627.0 | 15.82 | 505.7 | 2640 | — |
| `onnxruntime_cuda_fp32` | 8 | **11.55** | **692.6** | **15.15** | **528.1** | 2640 | — |
| `pytorch_fp32_nchw` | 16 | 26.98 | 593.0 | **32.11** | **498.3** | 2640 | — |
| `onnxruntime_cuda_fp32` | 16 | **26.17** | **611.4** | 34.14 | 468.7 | 2640 | — |

---

## 5. Pending Experiments & Unverified Baselines
- **Full 75-run matrix (`configs/FROZEN_EXPERIMENT_MANIFEST.json`, `results/exp_full_matrix_frozen/`)**: **Incomplete** (currently holds partial `none` `r=1` trials at `10/30/60/100 RPS`). Resumable without modifying frozen provenance via `python -m benchmarks.run_experiment --preset full --resume`.
- **NVIDIA Triton Inference Server**: **Unverified** (`docker` CLI not installed on host).
- **Remote GitHub Actions CI**: **Unverified** until branch push & GitHub Actions completion.
- **Full `n=10,000` ImageNet-V2 evaluation (`resnet18`, `resnet50`, `vit_b_16`)**: **Pending**.
