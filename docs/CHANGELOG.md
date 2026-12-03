# Changelog

All notable changes and phase completions for the **Dynamic Batching-Based High-Throughput Image Inference Server** are documented in this file.

## [Phase 5 - Part 1] - Benchmark Harness v2 & Hardware Profiling (2026-12-03)
- Added `benchmarks/profile_model.py` and generated real RTX 4060 Laptop GPU linear latency profiles in `configs/profiles/{resnet18,resnet50,vit_b_16}.json`:
  - `resnet18 (fp32)`: `gpu_ms(b) ≈ 4.306 + 0.3322*b` (`166.2 img/s` @ bs=1 -> `1999.7 img/s` @ bs=24).
  - `resnet50 (fp16)`: `gpu_ms(b) ≈ 13.1666 + 0.2645*b` (`65.5 img/s` @ bs=1 -> `1314.0 img/s` @ bs=24).
  - `vit_b_16 (fp16)`: `gpu_ms(b) ≈ 11.4349 + 1.8244*b` (`58.4 img/s` @ bs=1 -> `440.4 img/s` @ bs=32).
- Added `benchmarks/loadgen.py` supporting closed-loop, open-loop Poisson, and bursty MMPP arrivals with non-starving persistent client workers.
- Upgraded `benchmarks/analyze.py` to compute pooled raw percentiles, 95% confidence intervals, goodput at SLO, GPU telemetry joins, and 6 comparison plots.
- Added `benchmarks/run_suite.py` for automated multi-policy sweeps with `/health` + `/config` pre-flight verification.
- Added `tests/test_benchmarks.py` verifying pooled percentile math and Poisson/MMPP statistical arrival rates.
- *Pending:* Execute `make bench-quick` / `python benchmarks/run_suite.py --quick` end-to-end on RTX 4060, then Phases 6, 7, and 8.

## [Phase 4] - Observability, Prometheus Metrics & Structured Logging (2026-12-03)
- Added `src/dbserve/metrics.py` with Prometheus counters, gauges, and histograms (`dbserve_requests_total`, `dbserve_request_latency_ms`, `dbserve_queue_wait_ms`, `dbserve_gpu_batch_ms`, `dbserve_batch_size`, `dbserve_queue_depth`, `dbserve_shed_total`, `dbserve_timeout_total`, and optional `pynvml` GPU utilization/memory gauges).
- Exposed `GET /metrics` in Prometheus text format in `src/dbserve/app.py`.
- Added `src/dbserve/logging.py` with structured JSON logging and `X-Request-ID` propagation/echoing.
- Added `deploy/prometheus.yml` and pre-provisioned Grafana dashboard `deploy/grafana/dashboard.json`.
- Added `tests/test_observability.py`.

## [Phase 3] - Scheduling Policies & SLO-Aware Scheduler (2026-12-03)
- Defined `BatchPolicy` protocol, `QueueState`, and `DispatchDecision` in `src/dbserve/scheduling/base.py`.
- Refactored scheduling into pluggable policy modules: `none.py`, `fixed.py`, `adaptive.py`, and `slo_aware.py` wired through `engine.py`.
- Added arrival-rate EWMA tracking in `Scheduler` and `AdaptivePolicy` so staggered request streams coalesce cleanly without collapsing to batch size 1.
- Implemented `SLOAwarePolicy` (`slo_aware`): linear latency model `gpu_ms(b) ≈ a + c*b` with online EWMA residual correction, deadline slack checks, optional per-request `X-Deadline-Ms` headers, and proactive HTTP `503` load shedding when deadlines cannot be met.
- Added `configs/slo_aware.yaml`, updated `GET /stats` with `ewma_arrival_rps` and `ewma_gpu_ms`, updated `docs/architecture.md` with pseudocode and timing diagram, and added `tests/test_policies.py` covering property invariants and regressions.

## [Phase 2] - Preprocessing Offload, GPU Optimization & Lifecycle Hardening (2026-12-03)
- Added `src/dbserve/preprocess.py`: off-event-loop `ProcessPoolExecutor` / `ThreadPoolExecutor` image decode + resize + crop returning compact CHW `uint8` tensors; float conversion and ImageNet normalization moved onto the GPU.
- Added `src/dbserve/models/registry.py` and bundled `imagenet_classes.json`: supports `resnet18`, `resnet50`, and `vit_b_16` with `top_k` probabilities.
- Upgraded `src/dbserve/models/runner.py`: pre-allocated pinned CPU staging buffers, `non_blocking=True` H2D copies, `channels_last` memory format (where supported), optional `fp16`/`bf16` autocast, full batch-size warm-up (`1..max_batch`), optional `torch.compile`, and stage-level timings (`h2d_ms`, `gpu_ms`, `postprocess_ms`, `server_batch_ms`).
- Hardened `src/dbserve/app.py` and `src/dbserve/scheduling/engine.py`: added `503 Retry-After` queue backpressure, `504` per-request timeouts, client disconnect/cancellation tracking, graceful in-flight batch draining on shutdown, content-type validation, structured `ErrorResponse` JSON, and `POST /predict/batch`.
- **Measured Concurrency 4 vs 32 on RTX 4060 (`resnet18`, `mode=none`, 200 reqs after 30 warmup):**
  - Baseline (Phase 1 `httpx.AsyncClient` + `asyncio.to_thread`): `c=4` 120.09 RPS (p95 38.99 ms) -> `c=32` 47.82 RPS (p95 1683.75 ms) [60.2% collapse].
  - Phase 2 (`ProcessPoolExecutor(workers=4)` + uint8 GPU norm + thread-local persistent HTTP client): `c=4` 110.77 RPS (p95 41.57 ms) -> `c=32` 97.47 RPS (p95 348.02 ms) [2.04x higher c=32 throughput, 4.8x lower p95].
  - Phase 2 (`ThreadPoolExecutor` `workers=0` + uint8 GPU norm + thread-local persistent HTTP client): `c=4` 102.74 RPS -> `c=32` 111.19 RPS [zero collapse; +8.2% scaling].
- **Measured RTX 4060 Peak VRAM at `batch_size=32` (8,188 MiB available):**
  - `resnet18 (fp32)`: 269.1 MiB (`gpu_ms=20.436 ms`)
  - `resnet50 (fp16)`: 288.4 MiB (`gpu_ms~29.5 ms`)
  - `vit_b_16 (fp16)`: 524.8 MiB (`gpu_ms=93.024 ms`)

## [Phase 1] - Foundations and Hygiene (2026-12-03)
- Restructured codebase into `src/dbserve/` package with `pyproject.toml` entry points (`dbserve-server`, `dbserve-bench`) and backward-compatible import shims in `src/`.
- Replaced ad-hoc dictionary config loading with `pydantic-settings` (`src/dbserve/config.py`) supporting defaults -> YAML (`CONFIG_PATH`) -> environment variable precedence and range validation.
- Added `GET /config` endpoint and typed Pydantic response schemas (`src/dbserve/schemas.py`).
- Configured `ruff` (lint + format), `mypy --strict`, `pytest` + `pytest-cov`, `.pre-commit-config.yaml`, `Makefile`, Windows PowerShell helper scripts (`scripts/*.ps1`), and GitHub Actions CPU CI (`.github/workflows/ci.yml`).
- Added `tests/test_config.py`; verified existing 14 tests plus new config tests pass on CPU/GPU.
