# Final Quality & Integrity Audit (`docs/FINAL_AUDIT.md`)

> Updated **2026-12-22** upon completion of the full research campaign (`169` clean controlled trials + `30,000` ImageNet-V2 evaluations). See [FINAL_RESEARCH_REPORT.md](FINAL_RESEARCH_REPORT.md) for all verified tables, CIs, effect sizes, and disclosures.

| Audit Criterion | Status | Evidence / Notes |
| :--- | :--- | :--- |
| Meaningful automated tests pass | **PASS** | `pytest --cov=dbserve`: `78/78` passed (`83%` coverage after dark-lab UI routes merge). |
| Ruff lint, format & strict mypy | **PASS (local)** / **UNVERIFIED (remote CI)** | Local `ruff check`, `ruff format --check`, and `mypy --strict src/dbserve` (`20` files) all pass. Remote CI status unverified via API due to unauthenticated rate limiting. |
| Dataset & robustness integrity | **PASS** | `imagenetv2.json` (`10,000/10,000`), `coco_val2017.json` (`5,000/5,000`), `robustness.json` (`15/15` passed). |
| Full ImageNet-V2 accuracy (3 models) | **PASS** | `n=10,000` each (`cuda:0`, `seed=42`): `resnet18` (`0.5724` Top-1, `0.9989` FP32/FP16 agree), `resnet50` (`0.6994`, `0.9994`), `vit_b_16` (`0.6952`, `0.9991`); `1.0000` seq/batch agree (`n=32`). |
| Full 75-run frozen matrix | **PASS** | `results/exp_full_matrix_campaign`: **`75/75` clean trials**, `oth=0`, `unacc=0`, `unsent=0`, `csat=0`, max `lag95 = 4.66 ms`, `git_dirty=False` (`1ae1dc7` trials `1–35`, `72c80fc` trials `36–75`). All 40 WinError 1455 trials archived in `results/exp_full_matrix_campaign_invalid_backup/`. |
| Ablation, cross-model & MMPP studies | **PASS** | `ablation` (`24/24`), `resnet18` (`20/20`), `vit_b_16` (`20/20`), `mmpp` (`30/30`): all `oth=0`, `unacc=0`, `unsent=0`, `csat=0`, `git_dirty=False` (`72c80fc`). |
| Windows process-leak & `BrokenProcessPool` fix | **PASS** | Committed `72c80fc` (`_kill_process_tree()` via `psutil`, `BrokenProcessPool → HTTP 500`, fail-fast abort guard). Verified `0` leaks across 94+25 subsequent trials. |
| Matched ORT GPU parity | **PASS** | `results/runtime_parity_resnet50_fp32_paired.{json,csv}` (interleaved paired window, `2640 MHz`, `top1_agreement=1.0`, `max_logit_diff=0.003372`). |
| MLflow & raw artifact provenance | **PASS** | `mlflow.db` (`12.8 MB`, `326` total runs across 6 experiments). All raw CSV/JSON/GPU traces preserved. |
| NVIDIA Triton container baseline | **PASS (with protocol disclosure)** | `results/exp_triton_campaign/` (`nvcr.io/nvidia/tritonserver:24.08-py3`, Docker `29.10.2` NVIDIA runtime, `12/12` trials, `0` failures/unacc/csat, `top1_agree=1.0`, `max_logit_diff=0.001351`; pre-decoded FP32 binary HTTP v2 vs `dbserve` raw JPEG + FP16). |
| Clock-locked causal ablation | **UNSUPPORTED / PENDING** | Laptop GPU driver/governor disallows clock locking without unsupported overrides. GPU clock starvation reported as evidence-supported explanation, not proven causation. |
