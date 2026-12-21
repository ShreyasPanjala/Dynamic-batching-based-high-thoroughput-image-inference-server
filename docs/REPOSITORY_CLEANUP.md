# Repository Cleanup & Audit Record (`dbserve`)

> **Date:** 2026-12-21  
> **Branch:** `research/robust-inference` (pre-merge into `main`)  
> **Scope:** Repository hygiene, removal of superseded scripts/figures, and preservation of all valid and invalid experimental evidence.

---

## 1. Removed Files

| File | Reason for Removal | Replacement / Verification |
| :--- | :--- | :--- |
| `benchmarks/run_suite.py` | Obsolete Dec 3 benchmark orchestrator (`PREPROCESS_WORKERS=0`, only 4 policies, lacked Latin-square rotation, MLflow provenance, active-window GPU slicing, and calibrated open-loop `loadgen.py`). | Replaced by `benchmarks/run_experiment.py`. Updated `Makefile` (`bench-quick`, `bench-full`), `scripts/bench_quick.ps1`, and `scripts/bench_full.ps1` to invoke `python -m benchmarks.run_experiment`. Verified no imports in `src/` or `tests/`. |

---

## 2. Replaced / Updated Files

| File(s) | Reason for Replacement / Update | Source / Details |
| :--- | :--- | :--- |
| `docs/assets/throughput_vs_p95.png`<br>`docs/assets/goodput_vs_load.png`<br>`docs/assets/latency_cdf.png`<br>`docs/assets/batch_size_distribution.png`<br>`docs/assets/gpu_utilization.png`<br>`docs/assets/latency_breakdown.png` | Replaced outdated 2026-12-03 quick-sweep figures (4 policies, low-power 5 s runs) that misrepresented the latest held-out findings. | Replaced with validated held-out `n=3` comparison figures (`seed_base=900`, `resnet50` FP16, COCO `val2017`, `slo_ms=80 ms`) from `results/exp_compare_v2_fixed_heldout/figures/`. |
| `benchmarks/analyze.py` | Added `matplotlib.use("Agg")` before `import matplotlib.pyplot as plt` to prevent Windows Tcl/Tk GUI backend crashes (`TclError`) during headless/pytest runs. | Verified via `pytest tests/test_reliability.py::test_analyze_does_not_mix_different_hardware_systems`. |
| `Makefile`, `scripts/bench_quick.ps1`, `scripts/bench_full.ps1` | Updated `bench-quick` and `bench-full` targets to point to `benchmarks.run_experiment`. | Verified CLI arguments match `benchmarks/run_experiment.py`. |
| `README.md`, `docs/FINAL_RESEARCH_REPORT.md` | Updated to reflect the latest held-out 36-run comparison (`seed_base=900`), exact test/coverage/dataset counts, and corrected scientific claims. | See Task 3 scientific consistency updates. |

---

## 3. Retained Files & Artifacts (Explicitly Preserved)

- **Valid Benchmark Evidence (`results/`, git-ignored):**
  - `results/exp_pilot_remediated/` (`seed_base=100`, 15 runs, overhead calibration)
  - `results/exp_compare_v2_fixed_heldout/` (`seed_base=900`, 36 runs, valid held-out comparison of `fixed`, `adaptive`, `goodput_v1`, `goodput_v2`)
  - `results/exp_loadgen_calib_20261220_204704/` (loopback loadgen calibration at 60/100/140 RPS)
  - `results/runtime_parity_resnet50_fp32_paired.{json,csv}` (interleaved paired PyTorch vs ORT CUDA EP parity)
  - `results/imagenetv2_resnet18_500.json`, `results/robustness_report.json`, `results/system_info.json`
- **Invalid / Superseded Artifacts with Integrity Notices (preserved for provenance):**
  - `results/exp_smoke_20261220_194204/INVALID_FOR_COMPARISON.md` (and raw files)
  - `results/exp_compare_v2_heldout/INVALID_FOR_COMPARISON.md` (and raw files; exposed `goodput_v2` cold `bs=1` lockout bug)
  - `results/runtime_parity_resnet50_fp32.{json,csv}` (sequential-window parity; superseded by `_paired`)
  - `results/20261203_*/` (legacy Dec 3 runs)
- **Frozen Experiment Manifest & Partial Matrix:**
  - `configs/FROZEN_EXPERIMENT_MANIFEST.json`
  - `configs/goodput_aware.yaml`, `configs/goodput_aware_v2.yaml`, `configs/response_overhead_calibration.json`, `configs/profiles/*.json`
  - `results/exp_full_matrix_frozen/` (completed partial `none` `r=1` trials at 10/30/60/100 RPS; resumable via `--resume`)
- **Datasets, Weights & MLflow Database (git-ignored):**
  - `data/coco/val2017/` (5,000 images), `data/imagenetv2/` (10,000 images), `data/robustness/` (15 images)
  - `data/manifests/{coco_val2017,imagenetv2,robustness}.json` (tracked in Git)
  - `mlflow.db` (local MLflow tracking database)
- **Historical & Supporting Documentation:**
  - `docs/REPORT.md` (Dec 3 phase report), `docs/PHASE_1_TO_6_AUDIT.md`, `docs/POST_AUDIT_REMEDIATION.md`, `docs/GOODPUT_V2_EVALUATION.md`, `docs/FINAL_AUDIT.md`, `docs/VALIDATION_REPORT.md`, `docs/CHANGELOG.md`, `docs/INTERVIEW_NOTES.md`, `docs/architecture.md`, `docs/methodology.md`, `docs/limitations.md`, `docs/REPRODUCIBILITY.md`, `docs/DATASET_CARD.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/ROADMAP.md`, `docs/SKILLS_INVENTORY.md`.
- **Dependencies (`pyproject.toml`, `requirements.txt`, `requirements-dev.txt`):**
  - Audited all declared dependencies; all runtime, dev, benchmark, and ONNX packages are actively used. No unused dependencies found.
