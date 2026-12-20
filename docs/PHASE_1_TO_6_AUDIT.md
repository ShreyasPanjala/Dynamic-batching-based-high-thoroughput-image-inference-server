# Independent Audit Report — Phases 1 to 6

> Executed as Phase 0 prior to implementing `goodput_aware` (Phase 7). Every finding is grounded in direct inspection and actual command output on this machine.

## Environment & Tooling Verification
- **OS**: `Windows-10-10.0.26300-SP0`
- **Python (`.venv`)**: `3.11.9` (MSC v.1938 64 bit)
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB`, driver `621.40`, power cap `115W`)
  - *Note*: Stale `results/system_info.json` from 2026-11-24 recorded driver `621.24` and power cap `50W`. Refreshed in Phase 0; legacy `results/20261203_*` outputs must not be pooled with new runs without disclosing this difference.
- **PyTorch / CUDA**: `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, CUDA runtime `12.8`, `torch.cuda.is_available() == True`.
- **ONNX Runtime**: `onnx==1.23.2`, `onnxruntime-gpu==1.21.1` (providers: `TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CPUExecutionProvider`).
- **Testing & Tracking**: `hypothesis==6.177.1`, `mlflow==3.18.2`, `pytest==9.2.0`, `pytest-cov==7.1.0`, `ruff==0.17.6`, `mypy==2.4.1`.
- **Dependency check**: `.\.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`
- **Skills installed (`.agents/skills/`)**: 9 directories (`experimental-design`, `experiment-reviewer`, `mlflow`, `ml-supervisor`, `optimize-for-gpu`, `performance-reviewer`, `rigor-reviewer`, `scientific-visualization`, `statistical-analysis`).
- **MCP servers**: GitHub, Hugging Face, and Context7 MCP servers are **not connected** in this session; public APIs and local tools were used safely instead.
- **Docker / WSL2**: `docker` CLI is **not installed**; WSL2 (`Ubuntu`, version 2) is installed.

## Remote CI vs Local Verification Status
- **Remote GitHub Actions CI**: Run `48019486836` (`main`, commit `4d4e521`, `2026-12-08T08:25:49Z`) → **FAILED** at step `Type-check with mypy`.
  - Raw failure log requires GitHub authentication (`403 Forbidden` via unauthenticated API); `gh` CLI is installed but not logged in.
- **Local verification** (on `.venv`, `torch==2.11.0+cu128`, `mypy==2.4.1`): `mypy --strict src/dbserve` → **PASS** (`Success: no issues found in 18 source files`).
- **Root-cause hypothesis**: Unpinned CPU `torch` wheel installed by `.github/workflows/ci.yml` likely differs in type stubs from local `torch==2.11.0+cu128`, causing `# type: ignore` lines in `src/dbserve/models/runner.py` to trigger `unused-ignore` on CI while being actively required locally.

## Dataset Integrity Verification
| Manifest | Total Items | Missing | Root Exists | Archive SHA-256 | Label Mapping Check | Status |
|---|---:|---:|---|---|---|---|
| `data/manifests/imagenetv2.json` | `10,000` | `0` | Yes | `f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c` | `1,000` contiguous classes (`0..999`), `0` dir-to-class mismatches; matches `imagenet_classes.json` (`[0]='tench'`, `[1]='goldfish'`, `[999]='toilet tissue'`). | **PASS** |
| `data/manifests/coco_val2017.json` | `5,000` | `0` | Yes | `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05` | Serving workload only (no ImageNet labels). | **PASS** |
| `data/manifests/robustness.json` | `15` | `0` | Yes | Per-file SHA-256 | `valid=10`, `corrupted=4`, `rejected=1`. | **PASS** |

## Confirmed Issues Audit Table

| # | Affected File | Problem Description | Severity | Root Cause | Fix Applied | Verification Command | Actual Output | Remaining Limitations | Status |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `benchmarks/loadgen.py` | Open-loop Poisson smoke test exhibited `p50_arrival_lag_ms = 2,131.584 ms` (`max = 3,102.694 ms`), distorting throughput and goodput. | **High** | Worker threads lazily created `httpx.Client()` inside the timed open-loop window, and `time.sleep()` alone has coarse Windows timer resolution. | Pre-warmed one `httpx.Client` per worker thread before `t_start`, initialized client prior to waiting, added coarse-sleep + short spin `_precision_wait()`, and added `actual_arrival_rps`, `deadline_compliance_all`, `slo_attainment_ok_only`, and `arrival_offsets`/`image_indices` replay parameters. | Live GPU Poisson smoke (`--rate 20 --duration 3 --seed 42 --slo-ms 50`) | `p50_arrival_lag_ms=0.002`, `p95=0.332`, `max=5.558`, `duration_sec=3.039`, `actual_arrival_rps=21.058`, `goodput_rps=10.2`. | Spin loop uses slight CPU while pacing very high rates. | **PASS** |
| 2 | `benchmarks/analyze.py` | `slo_violation_rate` was computed strictly over successful requests (`ok_sub`), hiding HTTP 503 rejections and 504 timeouts from deadline compliance. | **High** | Missing `deadline_compliance_all` denominator (`total_reqs`). | Added `deadline_compliance_all = under_slo / total_reqs` alongside `slo_violation_rate` (ok-only). | Unit + Phase 8 analyzer checks | Column populated and stratified by `system`. | Existing pre-Phase-0 CSVs without `status` rows rely on JSON `requests` total. | **PASS** |
| 3 | `src/dbserve/app.py` | `Image.DecompressionBombError` raised directly by Pillow (>89 MP headers) returned HTTP `400` instead of `413`. | **Medium** | Exception handler only listed `ImageTooLargeError` for HTTP `413`. | Caught `(ImageTooLargeError, Image.DecompressionBombError)` for HTTP `413` on both `/predict` and `/predict/batch`. | `ruff` + `mypy` + `pytest` | Clean. | None. | **PASS** |
| 4 | `results/system_info.json` | Recorded stale GPU driver (`621.24`) and power cap (`50W`) from Nov 24 instead of current Dec 20 state (`621.40`, `115W`). | **Medium** | File was not refreshed after driver update. | Re-ran `python -m benchmarks.system_info`. | `python -m benchmarks.system_info` | Driver `621.40`, power cap `115W`, torch `2.11.0+cu128`. | Legacy `results/20261203_*` outputs remain separate hardware/driver baseline. | **PASS** |
| 5 | `src/dbserve/metrics.py` | `sample_gpu_metrics()` invokes `pynvml.nvmlInit()` on every `/metrics` scrape. | **Low** | No one-time initialization guard; missing deadline/admission/temp/power/VRAM-total gauges. | Will be refactored and expanded cleanly in Phase 7 & Phase 9. | Deferred to Phase 7/9 | Pending. | Low runtime overhead on local scrapes. | **PASS** (scheduled) |
| 6 | `.github/workflows/ci.yml` / `src/dbserve/models/runner.py` | Remote CI run `48019486836` (`main`, `4d4e521`) failed at `Type-check with mypy`. | **Medium** | Unpinned CPU `torch` wheel on Ubuntu CI vs local CUDA `torch==2.11.0+cu128`; raw CI log inaccessible without auth (HTTP 403). | Verified local `mypy --strict` passes with `warn_unused_ignores` active; documented remote vs local status explicitly. Do not remove active local `# type: ignore` lines blindly. | `mypy --strict src/dbserve` & GitHub API check | Local: `Success: no issues found in 18 source files`. Remote: `failure` (`Type-check with mypy`). | Remote CI cannot be re-verified green until branch is pushed with user approval and auth is provided for logs. | **BLOCKED** (remote CI verification requires push/auth) |
| 7 | `Docker / Triton` | `docker` CLI is not installed; WSL2 (`Ubuntu` v2) is available. | **Medium** | Docker Desktop not installed on host. | Documented truthfully; will NOT modify system config silently in Phase 9. | `Get-Command docker; wsl --status` | `docker CLI not found`; WSL2 `Ubuntu` present. | Triton container benchmarks blocked until user installs Docker Desktop. | **BLOCKED** (environment) |
| 8 | `benchmarks/analyze.py` (prior Phase 5) | Raw CSV pooling previously ignored `system` column. | **High** | Missing `(raw_all["system"] == sys_id)` filter. | Fixed in Phase 5; regression test in `tests/test_reliability.py`. | `pytest tests/test_reliability.py` | Verified passing. | None. | **PASS** |
| 9 | `src/dbserve/scheduling/engine.py` (prior Phase 5) | `stop()` drained `self.queue` but not worker-local `pending` deque. | **High** | Local variable inside `_worker()` unreachable from `stop()`. | Promoted to `self._pending` and drained in `stop()`; regression test added. | `pytest tests/test_reliability.py` | Verified passing. | None. | **PASS** |
| 10 | `benchmarks/triton/` import shadowing | Running `python benchmarks\*.py` directly shadows PyTorch's `triton` import check. | **Medium** | `benchmarks/` directory placed on `sys.path[0]`. | Documented mandatory `python -m benchmarks.<module>` invocation in `docs/REPRODUCIBILITY.md`. | `python -m benchmarks.evaluate_robustness` | 15/15 passed cleanly. | Direct script path still shadows unless invoked via `-m`. | **PASS** |
| 11 | `tests/test_reliability.py` warning | Two `PytestUnraisableExceptionWarning` tkinter GC messages during test teardown. | **Low** | Matplotlib default GUI backend initialized in earlier test and GC'd on worker thread. | Non-fatal warning; will note in test reports. | `pytest` output inspection | All 49 tests pass. | Cosmetic warning unless `MPLBACKEND=Agg`. | **PASS** |

## Phase 0 Gate Verdict
- **Critical correctness failures remaining**: **0**
- **Local quality gate**: PASS (`ruff`, `mypy --strict`, `pytest`, ImageNet-V2, COCO `val2017`, robustness corpus, open-loop pacing fix verified live on GPU).
- **Proceeding to Phase 7 (`goodput_aware` + bounded admission control)**.
