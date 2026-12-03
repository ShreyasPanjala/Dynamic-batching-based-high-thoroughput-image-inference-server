# Completion Report

**Project:** Dynamic Batching-Based High-Throughput Image Inference Server (`dbserve`)  
**Repository:** https://github.com/SujitVakkalanka1/DLAC-Project- (`main`)

---

## 1. Phases Completed

| Phase | Status | Key Deliverables |
| :--- | :--- | :--- |
| **Phase 1: Foundations & CI** | Completed | `src/dbserve/` package, `pydantic-settings` (`GET /config`), `pyproject.toml`, `ruff`, `mypy --strict`, `pytest`, `.pre-commit-config.yaml`, GitHub Actions CPU CI (`.github/workflows/ci.yml`), PowerShell scripts (`scripts/*.ps1`). |
| **Phase 2: Bottleneck & GPU Path** | Completed | Off-loop `Preprocessor` (`uint8` CHW + GPU normalization), pinned staging + `non_blocking=True` H2D, `channels_last`, `fp16`/`bf16` autocast, `resnet18`/`resnet50`/`vit_b_16` registry, `503 Retry-After`, `504` timeouts, `/predict/batch`. |
| **Phase 3: Scheduling Policies** | Completed | `BatchPolicy` protocol, `none`, `fixed`, `adaptive` (EWMA staggered-arrival fix), `slo_aware` (fitted `a + c·b` model, online bounded EWMA residual, proactive `503` shedding), property & regression tests. |
| **Phase 4: Observability** | Completed | Prometheus `GET /metrics` (`pynvml` GPU gauges), structured JSON logging (`X-Request-ID`), `deploy/prometheus.yml`, pre-provisioned Grafana dashboard + provisioning YAMLs. |
| **Phase 5: Benchmark Harness v2** | Completed | `profile_model.py`, `loadgen.py` (closed, Poisson, MMPP), `monitor_gpu.py` (`pynvml`), `run_suite.py`, `analyze.py` (pooled percentiles, 95% CIs, goodput, 6 figures in `docs/assets/`). |
| **Phase 6: External Baseline** | Completed (ORT Fallback) | `export_onnx.py` (`resnet50.onnx` dynamic batch), Triton `config.pbtxt` for all 3 models, ONNX Runtime GPU (`CUDAExecutionProvider`) fallback server + identical Poisson benchmark run. |
| **Phase 7: Packaging & Release** | Completed | Multi-stage CUDA `Dockerfile`, `docker-compose.yml` (`default`, `observability`, `triton` profiles), `Makefile`, PowerShell scripts, `LICENSE`, `CITATION.cff`, `CONTRIBUTING.md`, GitHub issue templates. |
| **Phase 8: Documentation & Report** | Completed | `README.md`, `docs/REPORT.md`, `docs/architecture.md`, `docs/methodology.md`, `docs/limitations.md`, `docs/INTERVIEW_NOTES.md`, `docs/CHANGELOG.md`, `docs/COMPLETION_REPORT.md`. |

---

## 2. Skipped / Environment-Blocked Items

1. **Live Docker & NVIDIA Triton Container Execution (Phases 6 & 7):**
   - **Reason:** `docker` is not installed on this Windows machine (`docker` command not recognized).
   - **Mitigation:** Implemented and ran the documented fallback baseline (`benchmarks/triton/ort_baseline_server.py` using `onnxruntime-gpu` `CUDAExecutionProvider` on `cuda:0`) under identical seeded Poisson workloads (`60` and `140 req/s`). `Dockerfile`, `docker-compose.yml`, and `benchmarks/triton/model_repository/*/config.pbtxt` are ready for Docker/WSL2 execution.
2. **Live Grafana Dashboard Screenshot (`docs/assets/`):**
   - **Reason:** Dependent on `docker compose --profile observability up`. Left uncaptured rather than fabricating an image.
3. **Full Multi-Repeat Benchmark Matrix (`run_suite.py` without `--quick`):**
   - **Reason:** Executed `--quick` (`resnet50` across all 4 policies + ORT GPU baseline) to verify end-to-end plots and pooled analysis; the full `3 models x 4 policies x 9 workloads x 3 repeats` sweep (~20–30 min) is left for the author on AC power.

---

## 3. Exact Commands to Reproduce Each Figure & Baseline

```powershell
# 1. Profile GPU latency vs batch size (populates configs/profiles/*.json)
.\.venv\Scripts\python benchmarks/profile_model.py --models resnet18 resnet50 vit_b_16 --max-batch 32

# 2. Run quick end-to-end suite (produces all 6 figures under results/<timestamp>/figures/)
.\scripts\bench_quick.ps1

# 3. Export ONNX and run ONNX Runtime GPU baseline on the latest run folder
.\.venv\Scripts\python benchmarks/triton/export_onnx.py --models resnet50
.\.venv\Scripts\python benchmarks/triton/triton_client_bench.py --backend ort --model resnet50 --rate 60 --duration 5 --seed 43 --out results/<timestamp>/4060_resnet50_ort_poisson_60
.\.venv\Scripts\python benchmarks/triton/triton_client_bench.py --backend ort --model resnet50 --rate 140 --duration 5 --seed 43 --out results/<timestamp>/4060_resnet50_ort_poisson_140

# 4. Regenerate pooled summary + all 6 figures:
#    throughput_vs_p95.png, goodput_vs_load.png, latency_cdf.png,
#    batch_size_distribution.png, gpu_utilization.png, latency_breakdown.png
.\.venv\Scripts\python benchmarks/analyze.py --results-dir results/<timestamp> --slo-ms 80
```

---

## 4. Recommended GPU Runs for Author (AC Power, "Best Performance" Mode)

Plug the laptop into AC power, set Windows Power Mode to **Best Performance**, and run:

```powershell
.\scripts\bench_full.ps1
```

And (optional, on WSL2 / Linux with Docker + NVIDIA Container Toolkit):

```bash
docker compose --profile observability --profile triton up --build
python benchmarks/triton/triton_client_bench.py --backend triton --url http://127.0.0.1:8001 --model resnet50 --rate 140 --duration 10
```
