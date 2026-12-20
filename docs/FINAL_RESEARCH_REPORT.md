# Final Research Report — `dbserve` Post-Audit Remediation & Pilot Findings

> **Scientific Integrity Notice (2026-12-20)**: All previous Phase 8 smoke numbers (`results/exp_smoke_20261220_194204/`) and the prior Phase 9 ORT comparison table have been **withdrawn** from comparative claims after an independent senior audit found `210 MHz` idle GPU downclocking, `99.9%` CPU starvation from busy-spin pacing, `174–353 ms` arrival lag spikes, drain-diluted `actual_arrival_rps`, and an apples-to-oranges ORT table. All prior raw artifacts are preserved intact with `INVALID_FOR_COMPARISON.md` notices.  
> Every figure below is measured directly on `Windows-10-10.0.26300-SP0`, Python `3.11.9`, **NVIDIA GeForce RTX 4060 Laptop GPU** (`8188 MiB`, driver `621.40`, `torch==2.11.0+cu128`). Pilot runs are **`n=1` (`15 s`/run)** — NOT final multi-repeat statistical proof. The full 75-run matrix awaits user approval.

## 1. Engineering Fixes Completed in Post-Audit Remediation
See [POST_AUDIT_REMEDIATION.md](POST_AUDIT_REMEDIATION.md) for the complete finding-by-finding table. Key fixes:
- **Decoupled open-loop load generator (`benchmarks/loadgen.py`)**: Single pacing thread + `Barrier`-initialized `httpx.Client` worker pool (skipping Windows root CA reload on `http://`). Tracks `t_scheduled`, `t_dispatch`, `t_send`, `t_recv`, `pacing_lag_ms`, `client_pool_wait_ms`, `late_arrivals`, `past_window_requests`, `unaccounted_requests`, and computes `actual_arrival_rps` over the **arrival span** (not drain time).
- **Scheduler & API hardening**:
  - `GoodputAwarePolicy`: Added time-based residual decay during inactivity + controlled single-request recovery probes (`probe_interval_ms=500 ms`) to eliminate permanent load-shedding lockout without artificially lowering predicted latency.
  - Added optional Earliest Deadline First (`use_edf=True`) ordering with exact 1-to-1 request-to-prediction mapping via `DispatchDecision.selected_indices`.
  - Validated `X-Deadline-Ms` (`NaN`/`inf`/`<=0` rejected HTTP `400`); enforced `AdmissionController` and Prometheus metrics on `/predict/batch`; added strict profile compatibility verification (`strict_profile=True`).
- **Active-window GPU telemetry & MLflow provenance (`benchmarks/run_experiment.py`, `benchmarks/analyze.py`, `benchmarks/monitor_gpu.py`)**: Sliced GPU CSVs strictly to `[t_wall_start, t_wall_end]`, fixed `analyze.py` safe dot-filename mapping & `policy_label` ablation grouping & per-trial goodput & plot stratification, hardened `monitor_gpu.py` against transient `NVMLError_Unknown`, and logged complete configs (`preprocess_workers`, `profile_sha16`, `response_overhead_ms`, `strict_profile`, `goodput_use_edf`, unique `experiment_run_id`).

## 2. Verified Re-Profiles (`configs/profiles/*.json`, Driver `621.40`, No Forced Clocks)

| Model (Precision) | `bs=1` GPU / Srv (ms) | `bs=16` GPU / Srv (ms) | `bs=32` GPU / Srv (ms) | Median SM Clock | Mean Power / Temp |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `resnet18` (`fp32`) | 7.97 / 11.92 | 8.04 / 10.11 | 16.46 / 20.61 | `2640 MHz` | `35.16 W` / `43.9°C` |
| `resnet50` (`fp16`) | 24.34 / 26.27 | 23.38 / 55.11 | 24.78 / 29.47 | `1342.5 MHz` (ramped `630->2640`) | `21.47 W` / `42.4°C` |
| `vit_b_16` (`fp16`) | 24.78 / 29.67 | 36.89 / 83.56 | 72.54 / 129.33 | `2640 MHz` | `51.56 W` / `50.2°C` |

*Key hardware observation*: Under eager CPU-launched `resnet50` FP16 small batches (`bs=1–12`), the laptop GPU governor downclocks to `630–1200 MHz` (`7–12 W`), only holding `2640 MHz` at `bs=24–32`. This distorts linear fitting (`intercept=25.41, slope=0.01`).

## 3. Remediated Sustained Pilot (`results/exp_pilot_remediated`, `resnet50` FP16, COCO `val2017`, `slo=80 ms`, `preprocess_workers=4`, `n=1` rep × `15 s`)

*All 5 policies replayed identical Poisson arrival schedules and image index sequences. `unaccounted_requests = 0` on all 15/15 runs. Logged to MLflow experiment `dbserve-pilot` (`exp=3`).*

| Policy | Rate (req/s) | Actual Arr (req/s) | Tput (OK/s) | Goodput ≤80 ms (req/s) | DC (All) | Shed (503) | Timeout | p95 Lat (ms) | p95 Lag (ms) | Avg Batch | SM MHz | CPU (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `none` | 10 | 9.74 | 9.64 | **9.31** | **0.9655** | 0.0% | 0.0% | 78.84 | 0.37 | 1.00 | 390 | 48.8 |
| `fixed` | 10 | 9.74 | 9.62 | 7.23 | 0.7517 | 0.0% | 0.0% | 102.55 | 0.32 | 1.26 | 270 | 44.8 |
| `adaptive` | 10 | 9.74 | 9.62 | 8.16 | 0.8483 | 0.0% | 0.0% | 97.65 | 0.33 | 1.18 | 330 | 48.4 |
| `slo_aware` | 10 | 9.74 | 9.52 | 1.45 | 0.1517 | 0.7% | 0.0% | 157.69 | 0.53 | 1.53 | 240 | 58.6 |
| `goodput_aware` | 10 | 9.74 | 9.23 | 9.10 | 0.9448 | 4.1% | 0.0% | **75.61** | 0.63 | 1.00 | 293 | 68.0 |
| `none` | 30 | 29.57 | 29.32 | 20.65 | 0.7043 | 0.0% | 0.0% | 173.48 | 1.55 | 1.00 | 1020 | 63.0 |
| `fixed` | 30 | 29.57 | 29.45 | **28.38** | **0.9639** | 0.0% | 0.0% | **76.20** | 1.58 | 1.80 | 630 | 58.8 |
| `adaptive` | 30 | 29.57 | 29.48 | 28.08 | 0.9526 | 0.0% | 0.0% | 78.07 | 1.62 | 1.82 | 630 | 59.1 |
| `slo_aware` | 30 | 29.57 | 25.05 | 3.43 | 0.1174 | 14.2% | 0.0% | 163.71 | 2.62 | 2.67 | 390 | 99.95 |
| `goodput_aware` | 30 | 29.57 | 24.83 | 23.23 | 0.7901 | 15.6% | 0.0% | 82.64 | 1.60 | 1.04 | 720 | 69.8 |
| `none` | 60 | 50.97* | 44.23 | 1.19 | 0.0269 | 0.0% | 0.0% | 3,336.10 | 2,400.29* | 1.00 | 885 | 66.8 |
| `fixed` | 60 | 59.51 | **59.19** | 51.69 | 0.8732 | 0.0% | 0.0% | 93.85 | 2.66 | 3.05 | 968 | 63.1 |
| `adaptive` | 60 | 59.52 | 59.15 | **51.85** | **0.8765** | 0.0% | 0.0% | 100.93 | 2.64 | 3.14 | 915 | 63.5 |
| `slo_aware` | 60 | 59.52 | 39.70 | 3.31 | 0.0561 | 32.8% | 0.0% | 302.63 | 3.58 | 4.21 | 465 | 99.96 |
| `goodput_aware` | 60 | 59.52 | 31.32 | 25.21 | 0.4265 | **47.0%** | 0.0% | **90.70** | 2.56 | 1.00 | 915 | 71.2 |

*\*`none r=60` saturated the 150-worker HTTP client pool due to `3.34 s` server queueing, explicitly surfaced by `p95_arrival_lag_ms = 2,400.29 ms`.*

### Critical Scientific Finding (Reverses Prior Invalid Smoke Narrative)
Once CPU starvation, pacing lag, and `preprocess_workers=4` were fixed, **`fixed` and `adaptive` substantially outperformed `goodput_aware` at 30–60 req/s** (`51.69–51.85 req/s` goodput, `87.3–87.7%` compliance vs `25.21 req/s`, `42.7%` compliance). Root cause:
1. `configs/profiles/resnet50.json` recorded `bs=2` at **`57.37 ms`** (`630 MHz` low clock), causing `goodput_aware` to refuse batching (`bs_mean = 1.00–1.04`) and aggressively shed **`15.6%–47.0%`** of requests.
2. Meanwhile, `fixed`/`adaptive` coalesced to `bs=1.8–3.1`, naturally keeping SM clocks higher and doubling goodput with zero shedding.
3. Measured `client_server_gap_p50_ms` was **`5.40–9.91 ms`** across all 15 runs (vs hard-coded `response_overhead_ms = 2.0 ms`).

## 4. Matched Runtime Parity: PyTorch FP32 vs ONNX Runtime CUDA EP FP32 (`results/runtime_parity_resnet50_fp32.{json,csv}`)
*Strictly matched weights (`IMAGENET1K_V2`), precision (`fp32`, NCHW), tensor inputs, batch sizes, and timing boundaries. Numerical parity at `bs=4`: `max_logit_abs_diff = 0.003372`, `mean_logit_abs_diff = 0.000489`, **`top1_agreement = 1.0000`**.*

| Backend | BS | Compute-Only (ms) | Compute (img/s) | Full Batch (ms) | Full (img/s) | SM MHz | Power (W) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pytorch_fp32_nchw` | 1 | 30.70 | 32.6 | 28.65 | 34.9 | 2640 | 19.9 |
| `onnxruntime_cuda_fp32` | 1 | **10.07** | **99.3** | **10.66** | **93.8** | 1395 | 14.3 |
| `pytorch_fp32_nchw` | 4 | 27.39 | 146.0 | 40.99 | 97.6 | 1200 | 14.1 |
| `onnxruntime_cuda_fp32` | 4 | **11.35** | **352.6** | **11.38** | **351.5** | 2640 | 19.8 |
| `pytorch_fp32_nchw` | 8 | 35.81 | 223.4 | 45.53 | 175.7 | 2055 | 25.5 |
| `onnxruntime_cuda_fp32` | 8 | **12.25** | **653.2** | **14.71** | **544.0** | 2640 | 38.7 |
| `pytorch_fp32_nchw` | 16 | 27.82 | 575.2 | 42.87 | 373.2 | 2640 | 49.5 |
| `onnxruntime_cuda_fp32` | 16 | **26.10** | **613.1** | **31.60** | **506.4** | 2640 | 68.6 |

- **NVIDIA Triton Inference Server**: **BLOCKED** (`docker` CLI not installed on host).

## 5. Accuracy & Robustness Verification (Unchanged, Verified)
- **ImageNet-V2 (`resnet18`, `cuda:0`, `n=500`, `seed=42`)**: FP32 Top-1 `0.5900`, Top-5 `0.8220`, FP16 Top-1 `0.5900`, FP32/FP16 agree `1.0000`, seq/batch agree `1.0000` (`n=32`). Preprocessing `max_abs_diff = 0.000000` vs `torchvision` transforms across all 3 models.
- **Robustness corpus (`cpu`, `seed=2026`)**: `15/15` passed.

## 6. Next Steps Pending User Approval
1. Approve committing remediated code (eliminates `git_dirty=True`).
2. Address `goodput_aware`'s low-clock batch-shrinking feedback loop & update `response_overhead_ms` from `2.0 ms` to measured `~6–7 ms`.
3. Approve running the **full 75-run matrix**, **ablation preset**, `resnet18`/`vit_b_16` serving validation, and full **`n=10,000` ImageNet-V2** evaluation.
