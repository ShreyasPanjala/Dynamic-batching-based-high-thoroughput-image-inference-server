# `goodput_aware_v2` Optimization, Calibration & Held-Out Evaluation Report

> **Date**: 2026-12-21  
> **Baseline Checkpoint**: `ddc0fa1` (`research/robust-inference`, local commit; **not pushed**)  
> **Full 75-run Matrix**: **NOT executed** (awaiting user approval)  
> **Key Result (Honest Negative Finding)**: On held-out independent-seed `n=3` repeats (`seed_base=900`, `resnet50` FP16, COCO `val2017`, `slo_ms=80 ms`), **`goodput_aware_v2` did NOT outperform `adaptive`, `fixed`, or even baseline `goodput_v1`** — raising `response_overhead_ms` to its true empirical median (`6.7 ms`) plus uncertainty margins (`z=0.5`) triggered a **self-fulfilling clock-starvation feedback loop** (`rej=64.2%–96.9%`, `bs=1.00–1.02`, `SM=210–420 MHz`). **`adaptive` (`45.32 req/s` goodput @ `60 rps`, `38.19 req/s` @ `100 rps`, `0%` rejection) and `fixed` clearly dominated.**

---

## 1. Preserved Baseline & Experiment Separation (Tasks 1 & 5)
- Local checkpoint `ddc0fa1` preserves the post-audit remediated codebase and `goodput_aware` baseline (`configs/goodput_aware.yaml`, `response_overhead_ms=2.0`, offline profile only).
- All prior artifacts remain intact (`results/exp_pilot_remediated/`, `results/exp_smoke_v2_remediated/`, `results/runtime_parity_resnet50_fp32.*`, `results/exp_compare_v2_heldout/` marked `INVALID_FOR_COMPARISON.md`).
- **Strict train/eval seed separation**:
  - Overhead calibration & clock investigation: `seed_base=100` (`results/exp_pilot_remediated`)
  - First held-out run (exposed v2 cold-`bs=1` lockout bug): `seed_base=700` (`results/exp_compare_v2_heldout`, preserved as invalid for v2 performance)
  - Final held-out repeated evaluation (after fixing v2 probe bug ONLY — zero parameter tuning against results): `seed_base=900` (`results/exp_compare_v2_fixed_heldout`, `n=3` repeats × `10 s`/run, `36` total runs)

## 2. Clock Feedback & Response Overhead Calibration (Tasks 2 & 3)
### Empirical Batch Latency (Pilot `seed_base=100`, `n=6,545` OK requests)
| Batch Size | Pilot `srv_batch` p50 (ms) | Pilot `srv_batch` p95 (ms) | Per-Item (ms) | Offline `resnet50.json` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `22.25` | `36.30` | `22.25` | `26.27` |
| `2` | **`24.02`** | `59.38` | `12.01` | **`57.37`** (`2.39×` too high!) |
| `3` | **`25.68`** | `79.21` | `8.56` | *(interpolated ~`53.4`)* |
| `4` | `34.90` | `124.09` | `8.73` | `49.50` |

### Response Overhead Calibration (`configs/response_overhead_calibration.json`)
- Defined as `gap_ms = client_latency_ms - server_total_ms` across all `6,545` HTTP 200 responses in `results/exp_pilot_remediated`:
  - **Pilot (`seed_base=100`)**: `p50=6.68 ms`, `p75=9.10 ms`, `p90=13.65 ms`, `p95=21.59 ms`, `p99=32.21 ms` (`corr(file_size)=0.028`, `corr(batch_size)=0.349`).
  - **Held-out Validation (`seed_base=900`, `36` runs)**: median run `p50 = 7.26 ms` (`4.98–18.57 ms`), median run `p95 = 27.35 ms` (`22.66–178.06 ms`).
  - Replacing hardcoded `2.0 ms` with `6.7 ms` reduced median bias from **`5.26 ms` to `0.58 ms`**, while confirming that a single median constant does not capture upper-tail (`p95 = 23–27+ ms`) response jitter.

## 3. Load-Generator Saturation Fix & Validation (Task 4)
- **Root Cause of `none r=60` `2,400 ms` lag**: Single-thread `pacing_lag` was **`0.00 ms` p95** (`0.51 ms` max), while `worker_count=150` synchronous threads filled up under `3.34 s` server queueing (`pool_wait` hit **`2,512.74 ms`** starting at `id=442`).
- **Fix (`benchmarks/loadgen.py`)**: Replaced `httpx` multipart encoding per request (and tested `httpx.AsyncClient` — GIL-limited to ~120 RPS on Windows) with **stdlib `http.client.HTTPConnection` keep-alive + pre-encoded raw multipart bytes** and generous bounded worker headroom (`min(max_open_loop_workers, max(concurrency, min(planned, 128), int(peak_rate * 3.5)))`). Added explicit `max_client_inflight`, `client_saturated_count`, `unsent_requests`, `client_saturated_flag`, and `server_saturated_flag`.
- **100 & 140 RPS Validation**:
  - Loopback calibration (`results/exp_loadgen_calib_20261220_204704`): `unaccounted=0`, `client_saturated_count=0`, `pool_wait p50 = 0.47–0.60 ms`, `arr` vs `sched`: `55.42/55.40` (`60`), `88.36/88.40` (`100`), `134.02/133.80` (`140`).
  - Held-out GPU run (`36` trials, `30–100 RPS`): **`unaccounted=0`, `unsent=0`, `client_saturated_count=0`** across ALL `36/36` trials! **`33/36` runs achieved `p95_arrival_lag_ms <= 5.0 ms`** (`min=0.78`, `med=2.69`, `p90=4.15 ms`; 3 server-CPU-starvation outliers).

## 4. Interleaved Paired ORT vs PyTorch Parity (Task 6)
- **Root Cause of `bs=1` `full < compute` anomaly**: `results/runtime_parity_resnet50_fp32.json` measured compute-only and full-batch in two separate sequential windows on a ramping laptop GPU (`30.70 ± 3.12 ms` vs `28.65 ± 5.41 ms`).
- **Fix (`benchmarks/bench_runtime_parity.py`)**: Interleaved both timings inside the same loop (`results/runtime_parity_resnet50_fp32_paired.{json,csv}`). **All 8/8 rows ran at `2640.0 MHz` and satisfied `full > compute` (`+0.74` to `+7.97 ms`)**:
  - `bs=1`: PyTorch `14.36 / 15.10 ms` vs ORT CUDA **`5.34 / 6.33 ms`** (`2.7×` faster compute)
  - `bs=4`: PyTorch `14.37 / 15.67 ms` vs ORT CUDA **`6.66 / 8.63 ms`** (`2.2×` faster compute)
  - `bs=8`: PyTorch `12.76 / 15.82 ms` vs ORT CUDA **`11.55 / 15.15 ms`**
  - `bs=16`: PyTorch `26.98` / **`32.11 ms`** vs ORT CUDA **`26.17`** / `34.14 ms` (PyTorch pinned H2D full-batch slightly faster at `bs=16`)
  - Numerical parity (`bs=4`): `max_logit_abs_diff = 0.003372`, `mean_logit_abs_diff = 0.000489`, `top1_agreement = 1.0000`.

## 5. Held-Out `n=3` Comparison (`results/exp_compare_v2_fixed_heldout`, `seed_base=900`, `slo=80 ms`)

| Rate | Policy | Throughput (RPS ± 95% CI) | Goodput (RPS ± 95% CI) | DC (All) | Shed (%) | Pooled p95 (ms) | Avg Batch | GPU Util (%) | SM MHz | Power (W) |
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

*\*`adaptive r=30` pooled p95 reflects 1 outlier run (`r2`, `480 MHz`, `p95=1872.7 ms`); `r1` was `176.3 ms` and `r3` was `83.7 ms`.*

### Why `goodput_v2` Lost (Honest Root-Cause Analysis)
1. **Tight `80 ms` SLO + realistic overhead = over-conservative shedding**: Updating `response_overhead_ms` from `2.0 ms` → `6.7 ms` and adding `uncertainty_z * std_ms` pushed `predict_finish_ms(1)` closer to `80 ms - preprocess_ms`, shedding requests *before* batches of size 2–4 could form.
2. **Self-fulfilling GPU clock collapse**: Heavy shedding starved the queue (`len <= 1`, so exploration rarely saw `>= 2` viable requests!) and starved the GPU (`SM` dropped to **`210 MHz` / `1.94 W`** at `100 rps` vs **`788–898 MHz` / `9.1–9.3 W`** under `adaptive`/`fixed`!).
3. **Key systems takeaway**: On a dynamically clocked laptop GPU under tight SLOs, **proactive per-request admission shedding based on `bs=1` latency can *reduce* both goodput and clock frequency**, whereas batch-coalescing policies (`adaptive`, `fixed`) sustain higher clocks and amortize kernel overhead across `3–9` requests — achieving **`3.8×–4.5×` higher goodput** than shedding policies at `60–100 req/s`! The *only* metric where `goodput_v1` won was **conditional p95 latency among surviving (non-shed) requests** (`84.8 / 97.5 / 129.1 ms`).

## 6. Frozen Status & Final Approval Gate (Task 8)
- Critical correctness tests pass (see final `pytest` output).
- `loadgen.py` sustains `30, 60, 100, and 140 RPS` with `0` unaccounted, `0` unsent, `0` client-saturated calls.
- All configurations are frozen (`configs/goodput_aware.yaml`, `configs/goodput_aware_v2.yaml`, `configs/response_overhead_calibration.json`, `configs/profiles/*.json`).
- **Remaining Limitations**: Single-host laptop CPU/desktop background contention (`chrome`/`Antigravity IDE` spikes), laptop dynamic clock governor (`210–2640 MHz`), Docker CLI absent (Triton **BLOCKED**), remote GitHub Actions CI `48019486836` **BLOCKED** (requires push approval / `gh` auth), full `n=10,000` ImageNet-V2 evaluation pending.
- **Recommendation**: Before launching the 75-run matrix, **freeze `goodput_v1` and `goodput_v2` as evaluated (negative result documented)** rather than manipulating thresholds, and confirm whether you want to proceed with the full matrix (e.g., `5 policies × [10, 30, 60, 100, 140] × 3 repeats` on AC power with background browser apps closed).
