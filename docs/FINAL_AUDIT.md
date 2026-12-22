# Final Quality & Integrity Audit (`docs/FINAL_AUDIT.md`)

> Updated **2026-12-22** upon completion of the full research campaign (**`181` total serving trials**: `169` clean `dbserve` controlled trials + `12` Triton `24.08-py3` reference trials, plus **`30,000` ImageNet-V2 evaluations**). See [FINAL_RESEARCH_REPORT.md](FINAL_RESEARCH_REPORT.md) for all verified tables, CIs, effect sizes, commit-diff audit, and protocol disclosures.

| Audit Criterion | Status | Evidence / Notes |
| :--- | :--- | :--- |
| Meaningful automated tests pass | **PASS** | `pytest --cov=dbserve`: `78/78` passed (`82%` combined line+branch coverage). |
| Ruff lint, format & strict mypy | **PASS (local dual-torch)** | `ruff check`, `ruff format --check`, and `mypy --strict src/dbserve` pass on both `torch==2.11.0+cu128` (`20/20` files) and `torch==2.16.0+cpu` (`runner.py`); live GitHub Actions status recorded in the release-readiness report. |
| Dataset & robustness integrity | **PASS** | `imagenetv2.json` (`10,000/10,000`), `coco_val2017.json` (`5,000/5,000`), `robustness.json` (`15/15` passed). |
| Full ImageNet-V2 accuracy (3 models) | **PASS** | `n=10,000` each (`cuda:0`, `seed=42`): `resnet18` (`0.5724` Top-1, `0.9989` FP32/FP16 agree), `resnet50` (`0.6994`, `0.9994`), `vit_b_16` (`0.6952`, `0.9991`); `1.0000` seq/batch agree (`n=32`). |
| Full 75-run frozen matrix | **PASS** | `results/exp_full_matrix_campaign`: **`75/75` clean trials**, `oth=0`, `unacc=0`, `unsent=0`, `csat=0`, max `lag95 = 4.66 ms`, `git_dirty=False` (`1ae1dc7` trials `1–35`, `72c80fc` trials `36–75`). All 40 WinError 1455 trials archived in `results/exp_full_matrix_campaign_invalid_backup/`. |
| Ablation, cross-model & MMPP studies | **PASS** | `ablation` (`24/24`), `resnet18` (`20/20`), `vit_b_16` (`20/20`), `mmpp` (`30/30`): all `oth=0`, `unacc=0`, `unsent=0`, `csat=0`, `git_dirty=False` (`72c80fc`). |
| Windows process-leak & `BrokenProcessPool` fix | **PASS** | Committed `72c80fc` (`_kill_process_tree()` via `psutil`, `BrokenProcessPool → HTTP 500`, fail-fast abort guard). Verified `0` leaks across 94+25 subsequent trials. |
| Matched ORT GPU parity | **PASS** | `results/runtime_parity_resnet50_fp32_paired.{json,csv}` (interleaved paired window, `2640 MHz`, `top1_agreement=1.0`, `max_logit_diff=0.003372`). |
| MLflow & raw artifact provenance | **PASS** | `mlflow.db` (`12.8 MB`, `326` total runs across 6 experiments). All raw CSV/JSON/GPU traces preserved. |
| Commit diff audit (`1ae1dc7..72c80fc`) | **PASS** | Only inter-run `_kill_process_tree()`, fail-fast abort guard (`>50%` non-SLO failures), and `BrokenProcessPool -> HTTP 500`. Zero normal-path scheduler/runner/preprocess/loadgen impact; `0` failures across all `169` `dbserve` trials, so rerunning trials `1–35` is unnecessary. |
| NVIDIA Triton container baseline | **PASS (with protocol disclosure)** | `results/exp_triton_campaign/` (`nvcr.io/nvidia/tritonserver:24.08-py3`, Docker `29.10.2` NVIDIA runtime, `12/12` trials, `0` failures/unacc/csat, `top1_agree=1.0`, `max_logit_diff=0.001351`; pre-decoded FP32 binary HTTP v2 in WSL2 vs `dbserve` raw JPEG + FP16 on Windows — not a matched comparison). |
| Clock-locked causal ablation | **UNSUPPORTED / PENDING** | Laptop GPU driver/governor disallows clock locking without unsupported overrides. GPU clock starvation reported as evidence-supported explanation, not proven causation. |
