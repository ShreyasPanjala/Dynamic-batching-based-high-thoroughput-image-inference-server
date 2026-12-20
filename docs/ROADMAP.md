# `dbserve` Development Roadmap

## Current Branch
- `research/robust-inference` (do not push/merge without approval)

## Phase Status

| Phase | Scope | Status | Notes |
|---|---|---|---|
| Phase 0 | Independent audit of Phases 1–6 | **Completed** | See `docs/PHASE_1_TO_6_AUDIT.md`. Fixed open-loop client lag (`2,131 ms` → `0.002 ms`), `deadline_compliance_all`, decompression bomb HTTP 413, refreshed `system_info.json`. |
| Phase 1 | Initial baseline setup | Completed (prior) | Existing `none`, `fixed`, `adaptive`, `slo_aware` policies. |
| Phase 2 | Research skill selection & installation | **Completed** | 6 vetted external skills installed; `docs/SKILLS_INVENTORY.md`. |
| Phase 3 | Project supervision & configuration | **Completed** | `AGENTS.md`, 3 custom skills, core `docs/*.md`. |
| Phase 4 | ML engineering tools verification | **Completed** | `hypothesis==6.177.1`, `mlflow==3.18.2`, CUDA `torch==2.11.0+cu128`, `onnxruntime-gpu==1.21.1`, `pip check` clean. |
| Phase 5 | Repository audit & reliability fixes | **Completed** | Hardware stratification, preprocessing bounds, bounded upload reads, shutdown deque drain. |
| Phase 6 | Dataset download & integration | **Completed** | ImageNet-V2 (10k/1k), COCO `val2017` (5k), robustness corpus (15/15), `loadgen.py --image-dir`. |
| Phase 7 | End-to-end `goodput_aware` dynamic batching | **Completed** | `goodput_aware.py`, `admission.py`, `configs/goodput_aware.yaml`, ablation flags, 11 new tests + Hypothesis invariants (`60/60` suite passing). |
| Phase 8 | MLflow experimentation | **Smoke completed — Full matrix awaiting approval** | `run_experiment.py` integrated with MLflow (`16` runs preserved in `mlflow.db`). Full 75-run matrix estimated at **~110 min**; awaiting user approval. |
| Phase 9 | Industry baselines & observability | **Partial (Triton BLOCKED)** | ONNX Runtime `CUDAExecutionProvider` verified active & measured (tensor-only). Prometheus/Grafana dashboard & local-only secure `docker-compose.yml` complete. Triton blocked (Docker CLI missing; WSL2 Ubuntu v2 available). |
| Phase 10 | Visualizations, reports & final audit | **Completed** | 10 figures generated from real smoke/accuracy data; `FINAL_RESEARCH_REPORT.md` and `FINAL_AUDIT.md` complete. |

## Approval Gates Pending
1. Launch **Phase 8 full 75-run matrix** (~110 min) + ablation study + `resnet18`/`vit_b_16` validation.
2. Install **Docker Desktop** if NVIDIA Triton container benchmarks are desired.
3. Push `research/robust-inference` branch to verify remote GitHub Actions CI.
