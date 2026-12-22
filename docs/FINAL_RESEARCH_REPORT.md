# Final Research Report — `dbserve` Complete Experimental Campaign

> **Date:** 2026-12-22  
> **Hardware & Software:** `Windows-10-10.0.26300-SP0`, Python `3.11.9`, **NVIDIA GeForce RTX 4060 Laptop GPU** (`8,188 MiB`, driver `621.40`), `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, AC power (`BatteryStatus = 2`, **no forced GPU clock locking**).  
> **Clean Repository Provenance (`git_dirty=False` on all 169 trials):**  
> - `1ae1dc7`: `loadgen.py` open-loop worker headroom fix (`3.5× → 5.5×`) — used for trials `1–35` of `exp_full_matrix_campaign`.  
> - `72c80fc`: `_kill_process_tree()` Windows child-worker teardown fix, `BrokenProcessPool → HTTP 500`, and fail-fast abort guard — used for trials `36–75` of `exp_full_matrix_campaign` and all `94` ablation, cross-model, and MMPP trials.  
> **Archived Invalid Runs:** All 40 trials invalidated by Windows `WinError 1455` (child-worker leak prior to `72c80fc`) are preserved with `INVALID_FOR_COMPARISON.md` under `results/exp_full_matrix_campaign_invalid_backup/` and excluded from every table and plot below. Earlier Phase 8 smoke runs (`results/exp_smoke_20261220_194204/`) and held-out lockout runs (`results/exp_compare_v2_heldout/`) remain similarly preserved.

---

## 1. Campaign Scope & Integrity Audit (`181` Serving Trials + `30,000` Accuracy Evaluations)

| Campaign Study | Directory | Trials | `oth>0` | `unacc>0` | `unsent>0` | `client_sat>0` | Med / Max `lag95` (ms) | SM Med Range (MHz) | `git_dirty` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Full 75-run matrix (`resnet50` FP16, Poisson `60 s × 3`) | `results/exp_full_matrix_campaign` | `75/75` | `0` | `0` | `0` | `0` | `2.62 / 4.66` | `255–1005` | `False` |
| `goodput_aware` ablation (`resnet50` FP16, `8 s × 2`) | `results/exp_ablation_campaign` | `24/24` | `0` | `0` | `0` | `0` | `3.10 / 12.26` | `540–1035` | `False` |
| Cross-model (`resnet18` FP32, `10 s × 2`) | `results/exp_cross_resnet18` | `20/20` | `0` | `0` | `0` | `0` | `2.30 / 3.59` | `255–1230` | `False` |
| Cross-model (`vit_b_16` FP16, `10 s × 2`) | `results/exp_cross_vit_b_16` | `20/20` | `0` | `0` | `0` | `0` | `2.00 / 2.66` | `968–2640` | `False` |
| Bursty MMPP (`resnet50` FP16, `15 s × 3`) | `results/exp_mmpp_campaign` | `30/30` | `0` | `0` | `0` | `0` | `2.98 / 5.27` | `465–1035` | `False` |
| NVIDIA Triton `24.08-py3` (`resnet50` FP32, `15 s × 3`) | `results/exp_triton_campaign` | `12/12` | `0` | `0` | `0` | `0` | `— / 2.75` | `765–2640` | N/A (container) |

**Total:** **`181` serving trials** (`169` clean `dbserve` + `12` Triton `24.08-py3` container reference) and **`30,000` ImageNet-V2 image-model evaluations** (`10,000` images × `3` models).

- **Automated Tests & Code Quality:** `ruff check`, `ruff format --check`, and `mypy --strict src/dbserve` clean on both `torch==2.11.0+cu128` (Windows CUDA) and `torch==2.16.0+cpu` (Ubuntu CPU CI); `pytest --cov=dbserve`: **`78/78` passed** (`82%` combined line+branch coverage; `15/15` robustness corpus checks passed).
- **MLflow Tracking (`mlflow.db`, `12.8 MB`, `326` total runs):** `dbserve-full-matrix` (`119`), `dbserve-ablation` (`24`), `dbserve-smoke-v2` (`80`), `dbserve-compare-v2` (`72`), `dbserve-pilot` (`15`), `dbserve-smoke` (`16`).
- **Datasets:** COCO 2017 `val2017` (`5,000` images, serving workloads only), ImageNet-V2 Matched Frequency (`10,000` images across `1,000` numeric classes, full evaluation below), Custom Robustness Corpus (`15` files, `seed=2026`).

---

## 2. Full 75-Run Frozen Matrix (`resnet50` FP16, COCO `val2017`, `seed_base=2027`, Latin-Square Order, `slo_ms = 80 ms`)

> **Metric Distinction:** **Throughput (RPS)** counts all successful HTTP `200` predictions/s. **Goodput (RPS)** and **Deadline Compliance (`DC_all`)** count only successful predictions completing within `latency_ms <= 80.0 ms` (all offered requests in denominator). Confidence intervals are two-sided **95% Student-$t$ CIs** across `n=3` independent repeats (`t_crit = 4.303`); `p95_lat` is pooled across raw per-request latencies.

| Rate | Policy | Throughput (RPS ± 95% CI) | Goodput ≤80 ms (RPS ± 95% CI) | `DC_all` | Shed % | TO % | Pooled p95 (ms) | Avg Batch | SM MHz | Power (W) | Goodput SD [min, max] |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 10 | `none` | `9.76 ± 0.80` | **`9.00 ± 0.69`** | **`0.9227`** | `0.0%` | `0.0%` | `86.7` | `1.00` | `365` | `3.53` | `0.28 [8.73, 9.28]` |
| 10 | `goodput_aware` | `9.46 ± 0.97` | `8.83 ± 1.07` | `0.9047` | `3.1%` | `0.0%` | **`83.5`** | `1.01` | `330` | `3.10` | `0.43 [8.43, 9.28]` |
| 10 | `adaptive` | `9.76 ± 0.80` | `7.36 ± 1.80` | `0.7540` | `0.0%` | `0.0%` | `99.7` | `1.18` | `328` | `3.00` | `0.72 [6.56, 7.98]` |
| 10 | `fixed` | `9.75 ± 0.80` | `6.39 ± 0.75` | `0.6556` | `0.0%` | `0.0%` | `104.3` | `1.25` | `300` | `2.91` | `0.30 [6.08, 6.68]` |
| 10 | `slo_aware` | `9.67 ± 0.75` | `1.07 ± 0.06` | `0.1100` | `0.8%` | `0.0%` | `132.2` | `1.59` | `260` | `2.28` | `0.02 [1.05, 1.10]` |
| 30 | `fixed` | `29.94 ± 1.51` | **`27.82 ± 1.16`** | **`0.9292`** | `0.0%` | `0.0%` | **`84.0`** | `1.78` | `615` | `5.41` | `0.47 [27.31, 28.23]` |
| 30 | `adaptive` | `29.94 ± 1.50` | `27.02 ± 2.46` | `0.9024` | `0.0%` | `0.0%` | `87.2` | `1.87` | `585` | `5.57` | `0.99 [26.26, 28.14]` |
| 30 | `goodput_aware` | `26.91 ± 0.52` | `24.60 ± 1.23` | `0.8218` | `10.1%` | `0.0%` | `85.7` | `1.14` | `800` | `5.69` | `0.50 [24.05, 25.01]` |
| 30 | `none` | `29.93 ± 1.47` | `21.56 ± 4.05` | `0.7207` | `0.0%` | `0.0%` | `157.4` | `1.00` | `918` | `7.37` | `1.63 [19.71, 22.77]` |
| 30 | `slo_aware` | `29.86 ± 1.53` | `11.72 ± 0.71` | `0.3921` | `0.2%` | `0.0%` | `118.6` | `2.77` | `445` | `4.42` | `0.28 [11.40, 11.90]` |
| 60 | `fixed` | `58.96 ± 0.87` | **`49.90 ± 5.39`** | **`0.8464`** | `0.0%` | `0.0%` | **`98.4`** | `2.99` | `942` | `7.76` | `2.17 [47.67, 52.00]` |
| 60 | `adaptive` | `58.96 ± 0.87` | `47.82 ± 4.17` | `0.8111` | `0.0%` | `0.0%` | `102.5` | `3.22` | `925` | `7.57` | `1.68 [45.92, 49.11]` |
| 60 | `slo_aware` | `58.32 ± 1.15` | `27.02 ± 0.20` | `0.4585` | `1.0%` | `0.0%` | `117.6` | `4.17` | `595` | `5.80` | `0.08 [26.92, 27.07]` |
| 60 | `goodput_aware` | `34.61 ± 1.93` | `25.74 ± 1.95` | `0.4367` | `41.3%` | `0.0%` | `99.0` | `1.05` | `955` | `7.08` | `0.79 [25.08, 26.61]` |
| 60 | `none` | `30.46 ± 18.94` | `0.10 ± 0.34` | `0.0019` | `4.7%` | `39.7%` | `5006.5` | `1.00` | `975` | `8.65` | `0.14 [0.01, 0.26]` |
| 100 | `fixed` | `100.14 ± 4.72` | **`56.13 ± 20.00`** | **`0.5613`** | `0.0%` | `0.0%` | `166.3` | `5.07` | `880` | `9.27` | `8.05 [49.01, 64.87]` |
| 100 | `adaptive` | `100.05 ± 4.11` | `49.35 ± 13.93` | `0.4934` | `0.1%` | `0.0%` | `310.8` | `7.39` | `835` | `9.24` | `5.61 [43.13, 54.02]` |
| 100 | `slo_aware` | `93.62 ± 5.11` | `36.16 ± 3.47` | `0.3612` | `6.5%` | `0.0%` | `144.6` | `6.16` | `892` | `8.41` | `1.40 [34.72, 37.52]` |
| 100 | `goodput_aware` | `26.63 ± 0.71` | `14.20 ± 1.28` | `0.1420` | `73.4%` | `0.0%` | **`121.3`** | `1.00` | `688` | `5.97` | `0.52 [13.62, 14.61]` |
| 100 | `none` | `19.40 ± 2.93` | `0.03 ± 0.06` | `0.0003` | `40.6%` | `38.5%` | `5016.3` | `1.00` | `875` | `7.14` | `0.02 [0.00, 0.05]` |
| 140 | `adaptive` | **`140.14 ± 1.82`** | **`18.32 ± 11.01`** | **`0.1306`** | `0.2%` | `0.0%` | `545.2` | `15.39` | `812` | `9.56` | `4.43 [14.35, 23.10]` |
| 140 | `slo_aware` | `99.76 ± 2.79` | `17.48 ± 2.36` | `0.1245` | `28.9%` | `0.0%` | `257.0` | `8.35` | `698` | `8.43` | `0.95 [16.82, 18.57]` |
| 140 | `fixed` | `138.65 ± 5.93` | `6.04 ± 13.00` | `0.0431` | `1.2%` | `0.0%` | `1995.3` | `7.79` | `928` | `9.48` | `5.23 [0.00, 9.18]` |
| 140 | `goodput_aware` | `15.07 ± 1.69` | `5.01 ± 0.76` | `0.0357` | `89.3%` | `0.0%` | **`191.8`** | `1.00` | `430` | `4.45` | `0.31 [4.67, 5.27]` |
| 140 | `none` | `16.93 ± 3.49` | `0.01 ± 0.02` | `0.0001` | `57.6%` | `29.4%` | `5037.1` | `1.00` | `640` | `6.60` | `0.01 [0.00, 0.01]` |

### Paired Effect Sizes (Goodput RPS, Identical Poisson Schedules, `n=3`)
- **`10 rps`**: `none` beats `adaptive` (`-1.64`, `dz=-3.57`) and `fixed` (`-2.61`, `dz=-8.46`); `goodput_aware` beats `adaptive` (`-1.47`, `dz=-4.25`) and `fixed` (`-2.43`, `dz=-6.45`).
- **`30 rps`**: `fixed - none = +6.26` (`dz=+3.68`), `adaptive - none = +5.46` (`dz=+3.77`), `fixed - goodput_aware = +3.22` (`dz=+3.92`), `adaptive - goodput_aware = +2.42` (`dz=+2.22`).
- **`60 rps`**: `fixed - none = +49.80` (`dz=+21.69`), `adaptive - none = +47.71` (`dz=+26.28`), `fixed - goodput_aware = +24.16` (`dz=+8.20`), `adaptive - goodput_aware = +22.08` (`dz=+8.97`), `adaptive - fixed = -2.08` (`dz=-2.97`).
- **`100 rps`**: `fixed - none = +56.10` (`dz=+6.98`), `adaptive - none = +49.33` (`dz=+8.80`), `fixed - goodput_aware = +41.93` (`dz=+5.40`), `adaptive - goodput_aware = +35.16` (`dz=+6.80`), `adaptive - fixed = -6.77` (`dz=-1.83`).
- **`140 rps` (saturation)**: `adaptive - none = +18.31` (`dz=+4.14`), `adaptive - goodput_aware = +13.31` (`dz=+3.09`), `adaptive - fixed = +12.28` (`dz=+3.81`), `adaptive - slo_aware = +0.84` (`dz=+0.24`, statistically indistinguishable!).

---

## 3. Ablation Study (`results/exp_ablation_campaign`, `resnet50` FP16, `8 s × 2`, `seed_base=3000`)

| Rate | Variant | Tput (RPS ± SD) | Goodput (RPS ± SD) | `DC_all` | Shed % | Avg Batch | SM MHz | Finding |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 60 | `gp_full` | `37.70 ± 1.21` | `30.89 ± 2.07` | `0.524` | `36.0%` | `1.18` | `892` | Baseline `goodput_v1` |
| 60 | **`gp_no_adapt`** | **`53.95 ± 1.06`** | **`45.73 ± 1.54`** | **`0.777`** | **`8.3%`** | **`2.80`** | `885` | **+48% goodput!** |
| 60 | **`gp_gpu_only`** | `51.42 ± 3.77` | `36.50 ± 5.19` | `0.621` | `12.4%` | `3.05` | `682` | **+18% goodput!** |
| 60 | `gp_no_adm` | `37.53 ± 2.25` | `30.60 ± 1.37` | `0.520` | `36.2%` | `1.12` | `960` | Negligible diff |
| 60 | `gp_no_edf` | `37.35 ± 1.54` | `29.17 ± 2.09` | `0.495` | `36.7%` | `1.11` | `938` | Mild loss (`-5.6%`) |
| 60 | `gp_no_corr` | `33.44 ± 0.42` | `26.58 ± 0.53` | `0.452` | `43.2%` | `1.01` | `848` | Hurts (`-14.0%`) |
| 100 | `gp_full` | `31.97 ± 2.42` | `19.68 ± 3.63` | `0.203` | `67.1%` | `1.03` | `844` | Baseline `goodput_v1` |
| 100 | **`gp_gpu_only`** | `74.40 ± 7.53` | **`47.43 ± 9.44`** | **`0.491`** | `23.1%` | **`4.15`** | `885` | **2.41× goodput!** |
| 100 | **`gp_no_adapt`** | **`80.45 ± 5.74`** | `43.66 ± 8.60` | `0.451` | **`17.1%`** | **`4.60`** | `990` | **2.22× goodput!** |
| 100 | `gp_no_adm` | `29.31 ± 1.78` | `16.44 ± 2.72` | `0.169` | `69.8%` | `1.02` | `750` | Hurts (`-16.5%`) |
| 100 | `gp_no_edf` | `28.04 ± 0.19` | `16.30 ± 0.69` | `0.168` | `71.1%` | `1.02` | `622` | Hurts (`-17.2%`) |
| 100 | `gp_no_corr` | `27.74 ± 0.98` | `12.05 ± 0.60` | `0.124` | `71.4%` | `1.00` | `652` | Hurts (`-38.8%`) |

**Key Causal Insight (Ablation):** Online residual correction (`gp_no_corr`), EDF ordering (`gp_no_edf`), and admission control (`gp_no_adm`) each **improved** `goodput_aware` at 100 RPS (`+20%` to `+63%`). The catastrophic loss vs. `fixed`/`adaptive` came specifically from **the conservative e2e `bs=1` shedding + adaptive-batch interaction**, which prevented batch coalescing (`bs=1.03` vs `4.15–4.60`).

---

## 4. Cross-Model Validation (`10 s × 2`) & MMPP Bursty Workload (`15 s × 3`)

### Cross-Model (`resnet18` FP32 & `vit_b_16` FP16, Poisson `slo_ms = 80 ms`)
- **`resnet18` FP32 (`seed_base=4000`, `results/exp_cross_resnet18`):**
  - `30 rps`: `none` `30.91 ± 1.08` (`99.0%` DC), `fixed` `30.65 ± 1.74` (`98.2%`), `adaptive` `29.99 ± 1.97` (`96.0%`), `goodput_aware` `26.91 ± 1.67` (`86.4%`, `0%` shed), `slo_aware` `8.56 ± 0.94` (`27.7%`).
  - `60 rps`: `fixed` **`59.36 ± 2.04`** (`94.5%` DC), `adaptive` `58.20 ± 3.20` (`92.5%`), `goodput_aware` `53.69 ± 0.78` (`85.4%`, `1.3%` shed), `none` `41.58 ± 5.01` (`66.5%`), `slo_aware` `25.63 ± 0.81` (`40.9%`).
- **`vit_b_16` FP16 (`seed_base=4500`, `results/exp_cross_vit_b_16`, holds `2445–2640 MHz` boost at `60 rps`!):**
  - `30 rps`: `fixed` **`26.79 ± 0.31`** (`92.4%` DC), `adaptive` `25.20 ± 0.26` (`86.8%`), `none` `20.78 ± 2.33` (`72.1%`), `goodput_aware` `19.85 ± 1.83` (`68.2%`, `4.3%` shed), `slo_aware` `11.61 ± 0.70` (`39.9%`).
  - `60 rps`: `fixed` **`47.11 ± 3.38`** (`80.3%` DC), `adaptive` **`46.62 ± 5.59`** (`79.5%`), **`goodput_aware` `44.02 ± 0.71` (`75.2%` DC, only `6.4%` shed!)**, `slo_aware` `29.57 ± 4.12` (`50.6%`), `none` `0.18 ± 0.26` (`0.4%`, `p95 = 4,074 ms`).

### Bursty Two-State MMPP (`resnet50` FP16, `seed_base=5000`, `results/exp_mmpp_campaign`)
- **`low=30 / high=75 rps` (`arr≈41.5 rps`):** `adaptive` **`31.41 ± 3.35`** (`76.4%` DC, `bs=3.36`), `fixed` `31.20 ± 3.18` (`75.9%`, `bs=3.02`), `goodput_aware` `25.49 ± 0.78` (`62.4%`, `26.7%` shed), `slo_aware` `14.00 ± 2.39` (`34.0%`), `none` `7.48 ± 3.62` (`19.8%`).
- **`low=60 / high=150 rps` (`arr≈93.1 rps`):** `adaptive` **`41.64 ± 6.90`** (`45.3%` DC, `bs=10.74`), `fixed` `34.62 ± 5.62` (`38.5%`, `bs=5.68`), `slo_aware` `26.03 ± 5.36` (`28.2%`, `17.2%` shed), `goodput_aware` `19.58 ± 2.94` (`21.8%`, `66.6%` shed), `none` `0.53 ± 0.63` (`0.8%`, `29.7%` shed, `24.8%` TO).

---

## 5. Full `10,000`-Image ImageNet-V2 Evaluation (`cuda:0`, `batch_size=32`, `seed=42`)

| Model | Samples | FP32 Top-1 | FP32 Top-5 | FP16 Top-1 | FP32 vs. FP16 Agree | Seq vs. Batch Agree (`n=32`) | Artifact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `resnet18` | `10,000` | `0.5724` | `0.8002` | `0.5720` | `0.9989` | `1.0000` | `results/imagenetv2_resnet18_10000.json` |
| `resnet50` | `10,000` | **`0.6994`** | `0.8881` | **`0.6996`** | **`0.9994`** | `1.0000` | `results/imagenetv2_resnet50_10000.json` |
| `vit_b_16` | `10,000` | `0.6952` | **`0.8924`** | `0.6956` | `0.9991` | `1.0000` | `results/imagenetv2_vit_b_16_10000.json` |

*(Compare to prior `n=500` `resnet18` smoke estimate `0.5900`: full `n=10,000` eliminated a `+1.76 pp` sampling bias.)*

---

## 6. Interleaved Paired Runtime Parity: PyTorch FP32 vs ONNX Runtime CUDA EP FP32
*`results/runtime_parity_resnet50_fp32_paired.{json,csv}` (`IMAGENET1K_V2`, FP32 NCHW, all 8/8 rows at `2640.0 MHz`, `top1_agreement = 1.0000`, `max_logit_abs_diff = 0.003372`).*

| Batch Size | PyTorch Compute / Full (ms) | ORT CUDA Compute / Full (ms) |
| ---: | ---: | ---: |
| `1` | `14.36 / 15.10` | **`5.34 / 6.33`** |
| `4` | `14.37 / 15.67` | **`6.66 / 8.63`** |
| `8` | `12.76 / 15.82` | **`11.55 / 15.15`** |
| `16` | `26.98` / **`32.11`** | **`26.17`** / `34.14` |

---

## 7. NVIDIA Triton Inference Server 24.08-py3 Benchmark (GPU Container Verified)
*Source: `results/exp_triton_campaign/` (`nvcr.io/nvidia/tritonserver:24.08-py3`, Docker Desktop `29.10.2` Linux/WSL2 with `nvidia` runtime, `onnxruntime_onnx` EP FP32, `max_batch_size=16`, `preferred_batch_size=[4,8,16]`, `max_queue_delay=20 ms`, `seed_base=2027`, `15 s × 3 repeats`, `slo_ms = 80 ms`).*  
*Integrity: `12/12` trials, `failures=0`, `unaccounted=0`, `client_saturated=0`, `max p95_arrival_lag_ms = 2.750 ms`. Numerical parity vs. PyTorch `IMAGENET1K_V2` FP32: `top1_agreement = 1.0`, `max_logit_abs_diff = 0.001351`, `mean_logit_abs_diff = 0.000196`.*

> **Strict Protocol Fairness Disclosure (Not a Matched Comparison):** Triton and `dbserve` differed across input representation, preprocessing placement, runtime/precision, OS/container, trial duration, and GPU clock regimes:
>
> | Dimension | `dbserve` (`exp_full_matrix_campaign`) | NVIDIA Triton `24.08-py3` (`exp_triton_campaign`) |
> | :--- | :--- | :--- |
> | Input payload | Raw JPEG multipart upload (`POST /predict`) | Pre-decoded FP32 NCHW binary tensor (KServe v2 HTTP) |
> | Preprocessing | Server-side Pillow decode/resize/crop + GPU norm | Client-side decode/resize/crop/normalize prior to send |
> | Runtime & precision | PyTorch `2.11.0+cu128`, `channels_last`, **FP16** | `onnxruntime_onnx` EP, **FP32** ONNX |
> | Batching config | `max_batch_size=16`, `max_wait_ms=20` (5 policies) | `max_batch_size=16`, `preferred=[4,8,16]`, `max_queue_delay=20 ms` |
> | OS / duration | Native Windows 11 (`60 s × 3` repeats) | Docker Desktop Linux/WSL2 NVIDIA runtime (`15 s × 3` repeats) |
> | SM clock medians | `255–1005 MHz` per trial | `1130–2325 MHz` mean per-rate median (`765–2640 MHz` per trial) |
>
> These numbers are contextualized system references — **not** apples-to-apples kernel-only comparisons. `SM MHz` in the table below reports the mean of the 3 per-repeat median SM clocks.

| Rate (rps) | All 3 Repeats: Tput / Goodput ± 95% CI | All 3 `DC_all` | All 3 Pooled p95 (ms) | Avg Batch | SM MHz / Power | Warm `r=2,3`: Goodput / `DC_all` / p50 / p95 (ms) |
| ---: | :--- | ---: | ---: | ---: | :--- | :--- |
| 30 | `30.36` / `21.07 ± 30.45` (`SD=12.26`) | `0.708` | `3581.1` | `2.91` | `1430 / 15.06 W` | **`28.14`** / `0.954` / `50.0` / **`78.8`** |
| 60 | `57.40` / `51.62 ± 8.60` (`SD=3.46`) | `0.900` | **`103.7`** | `2.19` | `1130 / 12.59 W` | **`52.28`** / `0.891` / `46.1` / `112.3` |
| 100 | `100.46` / `64.95 ± 81.50` (`SD=32.80`) | `0.648` | `3239.1` | `4.27` | `1945 / 24.89 W` | **`82.95`** / `0.830` / `44.8` / `1481.2` |
| 140 | `139.96` / `62.63 ± 151.04` (`SD=60.80`) | `0.447` | `3386.6` | `7.54` | `2325 / 30.60 W` | **`93.91`** / `0.670` / `55.1` / `418.2` |

*Honest warmup observation:* Repeat `1` exhibited multi-second (`4.2–4.4 s`) dynamic-shape ONNX Runtime/cuDNN warmup stalls at `30`, `100`, and `140 rps` (`gpu = 1153–1256 ms` at `2640 MHz`). Once cached in warm repeats `2–3`, Triton reached `82.95–93.91 req/s` goodput at `100–140 rps` (`p50 = 44.8–55.1 ms`).

---

## 8. Honest Negative Results, Limitations & Unverified Items
1. **`goodput_aware` loses to `fixed`/`adaptive` under tight `80 ms` SLOs on `resnet50` FP16:** Over-conservative e2e `bs=1` shedding starved batching (`bs=1.00–1.05` vs `3–15`) and reduced goodput by `38%–75%` at `60–140 rps` (winning only on `bs=1` conditional surviving-request p95 and at `10 rps`). Ablation proved `gp_no_adapt` and `gp_gpu_only` recover **`2.2×–2.4×`** goodput at `100 rps`.
2. **GPU clock starvation is evidence-supported, not conclusively proven causation:** No forced clock locking was performed on the laptop GPU. The hypothesis is corroborated by `vit_b_16` (`2558–2640 MHz`, where `goodput_aware` shed only `6.4%` and reached `44.02 req/s` vs `adaptive` `46.62`) and `resnet50` telemetry (`430 MHz` under `goodput_aware` @ 140 rps vs `812–928 MHz` under `adaptive`/`fixed`).
3. **Commit split disclosure (`1ae1dc7` vs. `72c80fc` diff audit):** Trials `1–35` of `exp_full_matrix_campaign` ran on `1ae1dc7` (`lag95` median `2.53 ms`, max `4.58 ms`, `oth=0`, `sm_med=810 MHz` `[270, 1005]`) and trials `36–75` (+ all 94 secondary trials) ran on `72c80fc` (`lag95` median `2.63 ms`, max `4.66 ms`, `oth=0`, `sm_med=716 MHz` `[255, 975]`). Inspecting `git diff 1ae1dc7..72c80fc` confirms only two files changed: `benchmarks/run_experiment.py` (recursive `_kill_process_tree()` during inter-server teardown and a fail-fast abort guard when `other_failures / planned_requests > 0.5`) and `src/dbserve/app.py` (catching `BrokenProcessPool` to return HTTP `500` instead of `400`). Neither change touches normal-path scheduling, preprocessing, model execution, GPU timing, or loadgen pacing, and zero crashes or non-SLO failures occurred across all 169 clean `dbserve` trials. Therefore, **rerunning trials `1–35` is unnecessary**.
4. **Unverified / Pending:** **Clock-locked controlled ablation** (unsupported on laptop governor). *(NVIDIA Triton `24.08-py3` container reference benchmark is verified and complete above; CI verification status is reported in the release-readiness summary.)*
