# ANTIGRAVITY TASK SPEC: Make "Dynamic Batching Image Inference Server" Internship-Ready

> **Audience:** an autonomous coding agent (Antigravity) working inside the existing repository.
> **Repo:** https://github.com/SujitVakkalanka1/DLAC-Project- (branch `main`, last commit `48099fb`)
> **Goal:** turn this course project into a complete, polished, portfolio-grade ML-systems project that a recruiter or infra engineer can clone, run in one command, and be impressed by.

---

## 0. READ FIRST: Rules of Engagement

1. **Do not break what works.** The 14 existing tests must keep passing (`python -m unittest discover tests`). Migrate them to `pytest` if you like, but keep their coverage.
2. **Never fabricate results.** Any number, plot, or claim in docs must come from a real run. If a benchmark cannot be run in your environment, leave a clearly marked placeholder (`TODO: run on GPU`) and provide the command that generates it. Do not invent latency or throughput values.
3. **Scope exclusion:** Do **NOT** build a RTX 4060 vs RTX 5060 comparison. The project targets **one machine** (RTX 4060 Laptop, 8 GB VRAM, Windows 11, Python 3.11, PyTorch 2.11+cu128). Keep device-agnostic code, but do not add multi-laptop protocols.
4. **Windows-friendly.** The developer runs Windows 11. Every command in the docs must work in PowerShell; provide a Docker/WSL2 path where Linux is needed (Triton).
5. **Commit per phase** with conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`). Do not commit `results/*.csv|json|png` raw files except the small curated figures placed under `docs/assets/`.
6. **CPU-only CI must work.** Tests and linting must pass without a GPU (use the CPU fallback already in `model.py`).
7. After each phase, run tests and write a short note in `docs/CHANGELOG.md`.

---

## 1. Background (current state)

- FastAPI server (`src/app.py`) with `/health`, `/stats`, `/predict`.
- `src/model.py`: ResNet-18, PIL preprocessing, CUDA-event timing.
- `src/scheduler.py`: async queue with `none` / `fixed` / `adaptive` batching. Backlog draining bug already fixed.
- `benchmarks/`: closed-loop `httpx` benchmark, matrix runner, GPU monitor, analyzer.
- Known weaknesses to fix in this task:
  - Throughput **drops** from concurrency 4 to 32 in `none` mode, which points to a **CPU/HTTP bottleneck** (per-request PIL decode and resize on the event-loop path, single process).
  - ResNet-18 (about 2 ms on GPU) is too light, so GPU batching gains are hidden.
  - `adaptive` is only a 3-tier queue-length heuristic.
  - Closed-loop load only (couples arrival rate to latency).
  - `analyze.py` averages per-trial p95 instead of pooling raw latencies.
  - GPU utilization is logged by `monitor_gpu.py` but never analyzed.
  - The abstract says "batched images are preprocessed", but the code preprocesses per request.
  - No Docker, CI, linting, typing, metrics endpoint, or external baseline.

---

## 2. Target End State (Definition of Done)

A reviewer can:

1. `git clone` then `docker compose up` (or `make run`) and have a working server.
2. Open `http://localhost:8000/docs` and see a clean, typed OpenAPI.
3. Run `make bench` and get pooled-percentile results, plots, and a GPU utilization overlay.
4. See a **README with a headline plot**, architecture diagram, results table, and honest limitations.
5. See CI green on GitHub (lint, type-check, tests).
6. Compare **our dynamic batcher vs. a Triton Inference Server baseline** under the same workload.
7. Read a short technical report (`docs/REPORT.md`) that also works as the coursework report.

---

## 3. Target Repository Layout

```text
DLAC-Project-/
├── README.md                      # headline results, quickstart, architecture, limitations
├── Makefile                       # run, test, lint, bench, docker targets (+ PowerShell script equivalents)
├── scripts/                       # *.ps1 equivalents of Makefile targets for Windows
├── pyproject.toml                 # ruff, mypy, pytest config, extras: [dev], [bench], [onnx]
├── requirements.txt / requirements-dev.txt
├── Dockerfile                     # CUDA runtime image for the server
├── docker-compose.yml             # server (+ optional prometheus/grafana, triton profile)
├── .github/workflows/ci.yml       # lint + mypy + pytest on CPU
├── .pre-commit-config.yaml
├── configs/
│   ├── resnet18.yaml
│   ├── resnet50.yaml
│   ├── vit_b_16.yaml
│   └── slo_aware.yaml
├── src/dbserve/                   # rename package from flat `src/` (keep import shims if needed)
│   ├── __init__.py
│   ├── app.py                     # FastAPI factory + lifespan
│   ├── config.py                  # pydantic-settings config (YAML + env)
│   ├── schemas.py                 # pydantic request/response models
│   ├── models/
│   │   ├── registry.py            # name -> loader (resnet18/resnet50/vit_b_16)
│   │   └── runner.py              # ImageModel: warmup, infer, fp16, channels_last, CUDA events
│   ├── preprocess.py              # decode+resize+normalize, pooled workers
│   ├── scheduling/
│   │   ├── base.py                # BatchPolicy interface
│   │   ├── none.py  fixed.py  adaptive.py  slo_aware.py
│   │   └── engine.py              # queue, worker loop, backpressure, timeouts
│   ├── metrics.py                 # Prometheus counters/histograms
│   └── logging.py                 # structured JSON logging
├── tests/                         # unit + integration + property tests
├── benchmarks/
│   ├── loadgen.py                 # closed-loop AND open-loop (Poisson, bursty/MMPP)
│   ├── profile_model.py           # latency-vs-batch-size profiler -> JSON for SLO policy
│   ├── run_suite.py               # full sweep orchestrator
│   ├── monitor_gpu.py             # nvidia-smi / pynvml telemetry
│   ├── analyze.py                 # POOLED percentiles, goodput, plots
│   └── triton/
│       ├── export_onnx.py
│       ├── model_repository/<model>/config.pbtxt
│       └── triton_client_bench.py
├── docs/
│   ├── REPORT.md                  # coursework + portfolio report
│   ├── architecture.md  methodology.md  limitations.md  CHANGELOG.md
│   └── assets/                    # curated PNGs/SVGs used by README
└── results/                       # gitignored raw data + README
```

---

## 4. Work Packages (execute in order)

### PHASE 1: Foundations and Hygiene

**1.1 Package restructure.** Move to `src/dbserve/` with `pyproject.toml` entry points (`dbserve-server`, `dbserve-bench`). Keep tests green.

**1.2 Config.** Replace ad-hoc `load_config()` with `pydantic-settings`. Precedence: defaults, then YAML (`CONFIG_PATH`), then env vars. Validate ranges (for example `max_batch >= 1`, `max_wait_ms >= 0`). Fail fast with readable errors. Expose the effective config at `GET /config`.

**1.3 Tooling.** Add `ruff` (lint + format), `mypy` (strict on `src/dbserve`), `pytest` + `pytest-asyncio` + `pytest-cov`, `pre-commit`. Full type hints on all public functions.

**1.4 CI.** `.github/workflows/ci.yml`: Python 3.11, install CPU torch, run ruff, mypy, pytest with coverage (target at least 80% on `scheduling/` and `app.py`). Add status and coverage badges to the README.

**Acceptance:** `make lint test` passes locally and in CI.

---

### PHASE 2: Fix the Real Bottleneck (CPU preprocessing + serving path)

**2.1 Move preprocessing off the event loop.** Decode + resize + normalize must run in a worker pool (`ProcessPoolExecutor` sized `min(4, cpu_count-1)`, configurable) and **before** entering the batch queue, so the queue holds ready tensors and the GPU batch loop never waits on PIL. Return uint8 tensors (smaller IPC) and do float conversion and normalization **on the GPU** in the batch step.

**2.2 Efficient GPU path.** In `runner.py`:
- `torch.inference_mode()`, `channels_last`, optional `fp16`/`bf16` autocast (config flag `precision: fp32|fp16`).
- Pinned-memory staging buffer and `non_blocking=True` H2D copy.
- Pre-allocated batch buffer; avoid repeated `torch.stack` allocation.
- Warm-up across **all** batch sizes up to `max_batch` (avoids first-hit cuDNN autotune latency).
- Optional `torch.compile` behind a flag (default off; document the Windows caveats).
- Keep CUDA-event GPU timing and separate `queue_wait_ms`, `preprocess_ms`, `h2d_ms`, `gpu_ms`, `postprocess_ms`, `server_total_ms`.

**2.3 Model registry.** Support `resnet18`, `resnet50`, `vit_b_16` via config (torchvision pretrained weights). Return top-k labels with ImageNet class names (bundle a small `imagenet_classes.json`). Check VRAM fits an 8 GB card at `max_batch=32` for each model, and document the safe max batch per model.

**2.4 Request lifecycle hardening.**
- Bounded queue and **backpressure**: return `503` with `Retry-After` when the queue is full.
- Per-request **timeout** (`request_timeout_ms`): return `504` and cancel the queued item if it is still pending.
- Handle client disconnects (skip work for cancelled futures).
- Graceful shutdown: drain in-flight batches, reject new requests.
- Input validation: content-type, max size, decode errors produce a `400` with a structured error body.
- Add `POST /predict/batch` (multipart, multiple files) as an optional client-side-batching comparison.

**Acceptance:** at concurrency 32 on `resnet18`, throughput must **no longer collapse** relative to concurrency 4 (document the measured before/after in `docs/CHANGELOG.md`; do not invent numbers).

---

### PHASE 3: Scheduling Policies (the intellectual core)

Define `BatchPolicy` in `scheduling/base.py`:

```python
class BatchPolicy(Protocol):
    def should_dispatch(self, state: QueueState, now: float) -> DispatchDecision: ...
    def observe(self, batch_size: int, gpu_ms: float, e2e_ms: list[float]) -> None: ...
```

`QueueState` exposes: queue length, age of the oldest request, per-request deadlines (if any), and the recent arrival rate (EWMA).

Implement and unit-test four policies:

1. **`none`**: batch size 1 (baseline).
2. **`fixed`**: wait up to `max_wait_ms` for exactly `B` items, then dispatch a partial batch on timeout. Keep the backlog-draining behavior (drain first, then wait).
3. **`adaptive`** (existing heuristic, cleaned up): tiered by queue length, **plus** an arrival-rate EWMA so staggered arrivals no longer collapse to batch size 1 (the known adaptive defect: `qsize()==0` at dequeue). Include a short comment explaining the fix.
4. **`slo_aware`** (the novelty, headline feature):
   - Input: a latency target `slo_ms` (and optional per-request `X-Deadline-Ms` header).
   - Use a **profiled latency model** `gpu_ms(b) ≈ a + c·b` fitted from `benchmarks/profile_model.py` output (JSON at `configs/profiles/<model>.json`), refined online with an EWMA of observed batch times.
   - Dispatch rule: dispatch when **any** of the following holds: (i) batch is full (`max_batch`); (ii) `oldest_age + predicted_gpu_ms(current_b) + safety_margin >= slo_ms`; (iii) adding one more item would push predicted completion past the earliest deadline.
   - Under overload, **shed load**: reject requests that cannot meet their deadline with `503` (counted as `shed_total`) instead of serving them late.
   - Document the policy in `docs/architecture.md` with a pseudo-code block and a timing diagram.

**Tests (must add):**
- Property-style tests with a fake clock and a fake model: every request gets exactly one response; no batch exceeds `max_batch`; FIFO is preserved within a batch; no request waits longer than `max_wait_ms` + one batch time in `fixed`; `slo_aware` never dispatches later than the deadline rule allows.
- Regression tests for both historical bugs (backlog collapse, adaptive staggered-arrival collapse).
- Shutdown and cancellation tests.

**Acceptance:** all policies selectable via config; `GET /stats` reports per-policy batch-size histogram, shed count, and queue depth.

---

### PHASE 4: Observability

- `GET /metrics` in Prometheus format: request counters (by status), latency histograms (end-to-end, queue wait, GPU), batch-size histogram, queue depth gauge, shed/timeout counters, GPU utilization (via `pynvml`, optional).
- Structured JSON logs with a request ID (`X-Request-ID` propagated and echoed).
- `docker-compose` optional profile `observability` with Prometheus and a pre-provisioned Grafana dashboard JSON (`deploy/grafana/dashboard.json`) showing throughput, p50/p95/p99, batch size, queue depth, GPU util.

**Acceptance:** a screenshot of the Grafana dashboard under load is saved to `docs/assets/` (only if actually captured; otherwise leave the placeholder).

---

### PHASE 5: Benchmark Harness v2

**5.1 `benchmarks/loadgen.py`** supports:
- **Closed-loop** (N concurrent clients), kept for comparability.
- **Open-loop Poisson** at rate λ req/s (arrivals independent of responses).
- **Bursty** arrivals (two-state MMPP: low/high rate with configurable dwell times).
- Warm-up period excluded from stats; fixed RNG seed; per-request CSV (`t_send, t_recv, status, latency_ms, batch_size, queue_wait_ms`).

**5.2 `benchmarks/profile_model.py`:** measure `gpu_ms` for batch sizes 1, 2, 4, …, max for each model (with CUDA events, warm-up, N repeats). Output JSON consumed by `slo_aware`. Also report samples/s per batch size.

**5.3 `benchmarks/run_suite.py`:** orchestrates the sweep: `models x policies x workloads x rates x repeats`, starts and stops the server per policy, **verifies `/health` and `/config` report the intended mode before each run (abort otherwise)**, runs `monitor_gpu.py` in parallel, and writes into `results/<timestamp>/`.

**5.4 `benchmarks/analyze.py` (fix known flaws):**
- Compute **pooled** p50/p95/p99 from raw per-request latencies across repeats (never average per-trial percentiles).
- Report mean ± 95% CI for throughput (bootstrap or t-interval over repeats).
- **Goodput at SLO**: completed requests under `slo_ms` per second; SLO-violation rate; shed rate.
- Join GPU telemetry (utilization %, memory, power, clocks, temperature) with each trial window; plot utilization vs. policy.
- Plots (matplotlib, consistent style, saved to `results/figures/` and curated into `docs/assets/`):
  1. Throughput vs. latency (p95) curve per policy, the **headline trade-off plot** the abstract promises.
  2. Goodput vs. offered load (open-loop) per policy.
  3. Latency CDF at a fixed load.
  4. Batch-size distribution per policy.
  5. GPU utilization per policy.
  6. Latency breakdown stacked bar (queue, preprocess, H2D, GPU, other).
- Emit `results/summary.csv` and `results/summary.md` (a table ready to paste into the README).

**Acceptance:** `make bench-quick` (about 5 min smoke sweep) and `make bench-full` both run end to end on the 4060 and produce plots. Document runtimes.

---

### PHASE 6: External Baseline (Triton Inference Server)

- `benchmarks/triton/export_onnx.py`: export the chosen model to ONNX with dynamic batch axis (optionally also build a TensorRT plan if trivially available).
- `model_repository/<model>/config.pbtxt` with `dynamic_batching { preferred_batch_size: [...] max_queue_delay_microseconds: ... }` matched to our `max_batch` and `max_wait_ms` for a fair comparison.
- `docker-compose` profile `triton` using the official NVIDIA Triton image (document WSL2 + NVIDIA Container Toolkit setup for Windows).
- `triton_client_bench.py` reuses the same load generator workloads and image payloads so both systems face **identical traffic** (send raw bytes or pre-resized tensors consistently, and document the fairness caveats: preprocessing placement, protocol HTTP vs. gRPC, precision).
- Add Triton rows to the same plots ("dbserve-slo_aware vs. dbserve-fixed vs. Triton dynamic batching").
- If Triton cannot run in the environment, provide a **fallback baseline** (ONNX Runtime GPU + a static-batch server, or TorchServe) and state this clearly. Never claim a Triton comparison that was not run.

**Acceptance:** one table in the README comparing our best policy vs. Triton at 1 to 2 load levels, with the **honest** reading (including where Triton wins).

---

### PHASE 7: Packaging and Deployment

- **Dockerfile** (multi-stage; `nvidia/cuda` runtime base; non-root user; healthcheck hitting `/health`; model weights cached in a volume).
- **docker-compose.yml** with GPU reservation, env-based config, profiles: `default`, `observability`, `triton`.
- `Makefile` + `scripts/*.ps1`: `setup`, `run`, `test`, `lint`, `typecheck`, `profile`, `bench-quick`, `bench-full`, `docker-build`, `docker-up`.
- Release-ready: tag `v1.0.0`, `CHANGELOG`, `LICENSE` (MIT), `CITATION.cff`, `CONTRIBUTING.md`, issue templates.

---

### PHASE 8: Documentation and Report

**8.1 README.md** (the most important file). Structure:
1. One-line pitch + CI/coverage/license badges.
2. **Headline plot** (throughput vs. p95 latency per policy) and a 5-line result summary, using only real measured values.
3. Quickstart (Docker and local, copy-paste for PowerShell).
4. Architecture diagram (Mermaid) + request lifecycle.
5. Policies explained in 2–3 lines each.
6. API reference (curl examples for `/predict`, `/predict/batch`, `/health`, `/stats`, `/metrics`, `/config`).
7. How to reproduce the benchmarks.
8. Results table + Triton comparison + honest interpretation.
9. Limitations and future work.
10. Project context: DLAC (25CS3112E) course project; team and guide credits.

**8.2 `docs/REPORT.md`:** Abstract (update it to match what was actually built: names the model, the policies, the baseline; consistent tense), Introduction and Motivation, Related Work (Triton, TorchServe, Clipper, Clockwork, Orca/vLLM batching ideas, and mention continuous batching as a LLM analogue), System Design, Scheduling Policies, Implementation Details, Experimental Setup (hardware/software table, workloads, metrics definitions), Results (every figure explained), Discussion (when batching helps and hurts, the CPU-bottleneck finding, the throughput-latency trade-off), Threats to Validity, Conclusion, References, Appendix (bug-fix case study with before/after batch-size histograms for the two scheduler defects).

**8.3 `docs/architecture.md` / `methodology.md` / `limitations.md`:** update to the new design. Limitations must honestly state: single GPU, single machine, laptop thermals, synthetic and ImageNet-style images, no accuracy evaluation, HTTP overhead, etc.

**8.4 `docs/INTERVIEW_NOTES.md`** (for the author, not for the public README): a 1-page cheat sheet of key design decisions, the two bugs and how they were found, why p95 pooled beats mean-of-p95, open vs. closed loop, and likely interview questions with concise answers.

---

## 5. Quality Gates (all must pass before declaring done)

- [ ] `ruff check` and `ruff format --check` clean
- [ ] `mypy --strict src/dbserve` clean
- [ ] `pytest` passes on CPU, coverage at least 80% for scheduling and app
- [ ] All four policies selectable and tested; both historical bugs have regression tests
- [ ] `docker compose up` brings up a working server; `/health`, `/config`, `/metrics` respond
- [ ] `make bench-quick` runs end to end and generates the headline plot
- [ ] Analyzer uses pooled percentiles (unit-tested with a known synthetic distribution)
- [ ] Open-loop Poisson and bursty generators produce the expected mean arrival rate (unit-tested statistically)
- [ ] Triton (or documented fallback) baseline runs with the identical workload
- [ ] README has the headline plot, quickstart, and honest results (no invented numbers)
- [ ] `docs/REPORT.md` complete; abstract matches the actual implementation
- [ ] No secrets, no large binaries, and no raw result files committed; `.gitignore` updated
- [ ] Tag `v1.0.0`

---

## 6. Suggested Order and Time Boxes

| Phase | Focus | Priority |
| :--- | :--- | :--- |
| 1 | Foundations, CI | Must |
| 2 | CPU bottleneck + GPU path + registry + hardening | Must |
| 3 | Policies incl. SLO-aware | Must |
| 5 | Benchmark harness v2 | Must |
| 8 | README + report | Must |
| 4 | Observability | Should |
| 6 | Triton baseline | Should (high resume value) |
| 7 | Docker, release | Should |

If time is limited, complete Phases 1, 2, 3, 5, and 8 first, then 6, 4, and 7.

---

## 7. What NOT To Do

- Do not build or document any RTX 4060 vs. RTX 5060 comparison.
- Do not add model training, accuracy benchmarking, or a frontend UI.
- Do not add unrelated frameworks (Kubernetes, Ray, etc.).
- Do not overclaim novelty. Describe `slo_aware` as "a latency-model-driven, deadline-aware batching policy evaluated against a Triton baseline," not as a breakthrough.
- Do not delete `docs/DLAC Project Abstract.docx` or `docs/experiment_log_template.csv`.

---

## 8. Final Deliverable Summary for the Agent

When finished, output a short `docs/COMPLETION_REPORT.md` listing: phases completed, anything skipped and why, commands to reproduce each figure, known issues, and the exact list of benchmark runs that still need to be executed on a GPU machine by the author.
