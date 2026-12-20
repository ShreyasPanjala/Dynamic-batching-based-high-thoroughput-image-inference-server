# Dynamic Batching-Based High-Throughput Image Inference Server

[![CI](https://github.com/ShreyasPanjala/Dynamic-batching-based-high-thoroughput-image-inference-server/actions/workflows/ci.yml/badge.svg)](https://github.com/ShreyasPanjala/Dynamic-batching-based-high-thoroughput-image-inference-server/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![PyTorch 2.11 + CUDA 12.8](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-ee4c2c.svg)](pyproject.toml)
[![Typed: mypy --strict](https://img.shields.io/badge/mypy-strict-blue.svg)](pyproject.toml)
[![Lint: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An asynchronous, GPU-accelerated computer vision inference server (**`dbserve`**) built with **FastAPI**, **PyTorch**, and **CUDA**, designed to investigate and mitigate throughput–latency trade-offs under concurrent load through pluggable dynamic batching policies.

`dbserve` pairs off-event-loop `uint8` preprocessing, pinned host-to-device staging, on-GPU normalization, bounded admission control, and `torch.cuda.Event` kernel instrumentation with five batching policies (`none`, `fixed`, `adaptive`, `slo_aware`, and `goodput_aware`), Prometheus/Grafana observability, MLflow provenance tracking, and a decoupled open-loop Poisson/MMPP benchmark harness alongside a matched **ONNX Runtime GPU (`CUDAExecutionProvider`)** parity script.

> **Status & Scientific Integrity Note (2026-12-20):** After an independent senior ML research audit flagged clock/CPU/pacing flaws in early smoke runs, the benchmark harness, `GoodputAwarePolicy`, admission control, active-window GPU telemetry, `analyze.py`, and matched ORT parity script were remediated and validated on a **5-policy sustained pilot (`n=1`, `15 s`/run)** — see [docs/POST_AUDIT_REMEDIATION.md](docs/POST_AUDIT_REMEDIATION.md) and [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md). The full multi-repeat 75-run benchmark matrix is **awaiting user approval**. Earlier Dec 3 / smoke results below are preserved for provenance only.

---

## Key Highlights & Measured Findings (`resnet50` FP16, RTX 4060 Laptop GPU)

![Throughput vs Pooled p95 Latency](docs/assets/throughput_vs_p95.png)

- **4.36x higher saturated open-loop throughput (`140 req/s` Poisson):** `adaptive` reaches **37.34 RPS** (mean batch `14.40`, pooled `p95 = 2033.3 ms`) vs. `none` at **8.56 RPS** (pooled `p95 = 4994.1 ms` with request timeouts) — **2.46x lower p95 tail latency**.
- **2.15x closed-loop scaling (`c=16`):** `fixed` reaches **62.35 RPS** (`p95 = 276.0 ms`) and `slo_aware` reaches **55.71 RPS** (`p95 = 223.3 ms`, average batch `15.12`) compared to sequential `none` at **29.05 RPS** (`p95 = 471.1 ms`).
- **Competitive with ONNX Runtime GPU baseline (`ort_fixed`, `CUDAExecutionProvider`):** Under identical seeded `60 req/s` Poisson load, `dbserve adaptive` delivers matching throughput (**15.95 vs. 16.05 RPS**) with **2.65x lower pooled p95 latency** (**959.4 ms vs. 2543.5 ms**) by avoiding fixed wait penalties during traffic lulls.
- **Overload protection via `slo_aware` (`slo_ms = 80`):** At `60 req/s` Poisson overload, proactive deadline-based load shedding (`65.6%` HTTP `503`) keeps served `p95` at **699.8 ms** (`p50 = 289.4 ms`) instead of allowing queue backlogs to degrade toward 5 seconds.
- **Systems bottleneck elimination:** Moving image decode/resize off the asyncio loop (`uint8` CHW IPC payload, normalizing on GPU), using pinned CPU staging buffers, and replacing single-loop `httpx.AsyncClient` Windows IOCP contention eliminated a 60% throughput collapse on `resnet18` (`c=4 -> c=32`: `47.82 RPS` recovered to `97.47–111.19 RPS`).

---

## Table of Contents

- [Architecture & Request Lifecycle](#architecture--request-lifecycle)
- [Scheduling Policies](#scheduling-policies)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Benchmarking & Reproduction](#benchmarking--reproduction)
- [Empirical Results](#empirical-results)
- [Testing & Code Quality](#testing--code-quality)
- [Limitations & Future Work](#limitations--future-work)
- [Contributors & Citation](#contributors--citation)

---

## Architecture & Request Lifecycle

```mermaid
flowchart TD
    C["Client / LoadGen<br/>(Closed, Poisson, MMPP)"] -->|"POST /predict or /predict/batch"| API["FastAPI App (src/dbserve/app.py)<br/>Validation + X-Request-ID + X-Deadline-Ms"]
    API -->|"Raw JPEG/PNG bytes"| PP["Off-Loop Preprocessor Pool<br/>(ProcessPool / ThreadPool -> CHW uint8)"]
    PP -->|"uint8 Tensor (3x224x224)"| Q["Bounded Async Queue<br/>(503 Retry-After / 504 Timeout / Cancel)"]
    Q -->|"QueueState snapshot"| POL{"BatchPolicy"}
    POL -->|"none"| P1["BS = 1"]
    POL -->|"fixed"| P2["Greedy drain up to B, wait max_wait_ms"]
    POL -->|"adaptive"| P3["Queue depth tiers + Arrival EWMA"]
    POL -->|"slo_aware"| P4["Profiled gpu_ms(b) + Shed 503"]
    P1 & P2 & P3 & P4 -->|"FIFO Batch"| EXEC["Single GPU Worker Thread"]
    EXEC -->|"Pinned H2D + GPU Norm + Autocast"| CUDA["PyTorch Vision Model<br/>(ResNet-18 / ResNet-50 / ViT-B/16)"]
    CUDA -->|"CUDA Event gpu_ms + Top-K"| API
```

1. **HTTP Ingestion & Validation ([`app.py`](src/dbserve/app.py)):** Validates `Content-Type` (`400`) and payload size (`413`), attaches or echoes `X-Request-ID`, reads optional per-request `X-Deadline-Ms` headers, and returns structured `ErrorResponse` payloads.
2. **Off-Loop `uint8` Preprocessing ([`preprocess.py`](src/dbserve/preprocess.py)):** Decodes and center-crops images inside a configurable `ProcessPoolExecutor` / `ThreadPoolExecutor` *before* enqueueing. Passing `uint8` tensors reduces IPC memory traffic 4x over `float32`.
3. **Policy-Driven Scheduling ([`scheduling/`](src/dbserve/scheduling/)):** A bounded `asyncio.Queue` enforces queue backpressure (`503 Retry-After`), per-request timeouts (`504`), client cancellation tracking, and graceful shutdown draining. The scheduler snapshots `QueueState` and delegates dispatch/wait/shed decisions to the active `BatchPolicy`.
4. **GPU Execution ([`models/runner.py`](src/dbserve/models/runner.py)):** Copies `uint8` batches into pre-allocated pinned host buffers (`non_blocking=True` H2D), converts to float and normalizes directly on GPU, runs `channels_last` forward passes under optional `fp16`/`bf16` autocast on a dedicated single-worker thread, and records kernel duration via `torch.cuda.Event`.
5. **Observability ([`metrics.py`](src/dbserve/metrics.py), [`logging.py`](src/dbserve/logging.py)):** Exposes Prometheus counters, gauges, histograms, and `pynvml` GPU metrics on `GET /metrics` alongside JSON structured logs.

---

## Scheduling Policies

| Policy | Selection Mechanism | Overload / Tail Behavior | Best Suited For |
| :--- | :--- | :--- | :--- |
| **`none`** | Immediate dispatch with `batch_size = 1` | Minimal single-request latency under light traffic; saturates early under load | Baseline & strict idle latency measurement |
| **`fixed`** | Greedily drains up to `min(fixed_batch_size, max_batch_size)` ready items; waits up to `max_wait_ms` for remaining slots | High steady-state throughput; incurs up to `max_wait_ms` queueing delay on sparse traffic | Predictable, high-rate homogeneous traffic |
| **`adaptive`** | Maps queue depth to tiered targets (`<=2 -> 1`, `<=8 -> 8`, `>8 -> max_batch_size`) combined with arrival-rate EWMA coalescing (`ewma_arrival_rps`) | Avoids batching collapse on staggered streams while staying fast at low arrival rates | Mixed / bursty traffic without explicit SLAs |
| **`slo_aware`** | Uses offline fitted linear latency model (`gpu_ms(b) ≈ a + c·b`) + bounded online EWMA residual calibration; dispatches when `b+1` threatens `min_slack` | Proactively sheds unachievable queued requests (`HTTP 503 Retry-After`) to protect goodput | Latency-critical services with explicit SLOs |

---

## Tech Stack

- **API & Runtime:** Python `3.11`, FastAPI, Starlette, Uvicorn (`httptools`, `h11`), `pydantic` v2, `pydantic-settings`, PyYAML
- **ML & GPU Acceleration:** PyTorch `2.11` (`+cu128`), Torchvision `0.26` (`resnet18`, `resnet50`, `vit_b_16` with ImageNet-1K labels), CUDA `12.8` (`autocast`, `channels_last`, pinned memory, `torch.cuda.Event`), Pillow, NumPy
- **Observability:** `prometheus-client`, `nvidia-ml-py` (`pynvml`), `psutil`, Prometheus & pre-provisioned Grafana dashboard ([`deploy/`](deploy/))
- **Benchmarking & External Baseline:** `httpx`, Pandas, Matplotlib, ONNX (`onnx`), ONNX Runtime GPU (`onnxruntime-gpu` `CUDAExecutionProvider`), NVIDIA Triton `config.pbtxt` specs ([`benchmarks/triton/`](benchmarks/triton/))
- **Quality & Packaging:** `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `mypy --strict`, `pre-commit`, GitHub Actions CI, multi-stage CUDA `Dockerfile` & `docker-compose.yml`

---

## Project Structure

```text
.
├── .github/
│   ├── ISSUE_TEMPLATE/             # Bug report & feature request templates
│   └── workflows/ci.yml            # GitHub Actions CI: ruff, mypy --strict, pytest + coverage
├── benchmarks/
│   ├── triton/                     # ONNX export, Triton config.pbtxt, ORT GPU baseline & client
│   ├── analyze.py                  # Pooled percentiles, 95% CIs, goodput, and figure generation
│   ├── loadgen.py                  # Multi-worker HTTP load generator (closed, Poisson, MMPP)
│   ├── make_test_image.py          # Deterministic synthetic RGB JPEG generator
│   ├── monitor_gpu.py              # In-process pynvml GPU telemetry sampler
│   ├── profile_model.py            # Batch sweep GPU profiler (fits a + c*b for slo_aware)
│   ├── run_suite.py                # Automated multi-policy benchmark runner
│   ├── system_info.py              # Hardware / CUDA / PyTorch environment snapshot
│   └── README.md
├── configs/
│   ├── profiles/                   # Measured RTX 4060 linear profiles (resnet18, resnet50, vit_b_16)
│   ├── example.yaml
│   ├── resnet18.yaml
│   ├── resnet50.yaml
│   ├── slo_aware.yaml
│   └── vit_b_16.yaml
├── deploy/
│   ├── grafana/                    # Pre-provisioned Grafana datasources & dashboard JSON
│   └── prometheus.yml              # Prometheus scrape configuration for dbserve /metrics
├── docs/
│   ├── assets/                     # Curated diagnostic figures embedded in reports
│   ├── CHANGELOG.md
│   ├── DLAC Project Abstract.docx
│   ├── INTERVIEW_NOTES.md
│   ├── REPORT.md                   # Complete technical report & bug-fix case study
│   ├── architecture.md             # Pipeline design, pseudocode, and timing budget
│   ├── limitations.md
│   └── methodology.md
├── results/                        # Git-ignored benchmark outputs (README.md & .gitkeep tracked)
├── scripts/                        # Windows PowerShell helper scripts (setup, run, test, bench)
├── src/dbserve/
│   ├── models/                     # Model registry, runner, ImageNet labels
│   ├── scheduling/                 # BatchPolicy protocol + none, fixed, adaptive, slo_aware, engine
│   ├── app.py                      # FastAPI application & endpoints
│   ├── cli.py                      # dbserve-server & dbserve-bench console entry points
│   ├── config.py                   # pydantic-settings (defaults -> YAML -> env vars)
│   ├── logging.py                  # Structured JSON logging + X-Request-ID filter
│   ├── metrics.py                  # Prometheus counters/histograms + pynvml GPU gauges
│   ├── preprocess.py               # Off-loop ProcessPool/ThreadPool uint8 preprocessor
│   └── schemas.py                  # Typed API request/response schemas
├── test_images/synthetic.jpg
├── tests/                          # Unit, policy, preprocessing, observability, and API tests
├── CITATION.cff
├── CONTRIBUTING.md
├── Dockerfile
├── LICENSE
├── Makefile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

---

## Quickstart

### Option A: Local Setup (Windows 11 / PowerShell)

```powershell
git clone https://github.com/ShreyasPanjala/Dynamic-batching-based-high-thoroughput-image-inference-server.git
cd Dynamic-batching-based-high-thoroughput-image-inference-server

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install PyTorch matching your NVIDIA CUDA driver (e.g., CUDA 12.8; omit index-url for CPU-only)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,bench]"

# Generate synthetic test image and record host hardware telemetry
python benchmarks/make_test_image.py
python benchmarks/system_info.py
```

Start the server using a YAML profile or CLI script:

```powershell
$env:CONFIG_PATH = "configs/resnet50.yaml"
uvicorn dbserve.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Or via the installed entry point / PowerShell helpers:

```powershell
dbserve-server --config configs/slo_aware.yaml
# PowerShell shortcuts:
.\scripts\run.ps1 -ConfigPath configs/resnet50.yaml
.\scripts\test.ps1
.\scripts\lint.ps1
.\scripts\typecheck.ps1
```

### Option B: Docker Compose (Linux / Windows WSL2 + NVIDIA Container Toolkit)

```bash
docker compose up --build                         # Inference server on :8000
docker compose --profile observability up         # + Prometheus (:9090) & Grafana (:3000)
docker compose --profile triton up                # + NVIDIA Triton (:8001)
```

---

## Configuration

Settings follow strict precedence: **`DBSERVE_*` / legacy env vars** > **YAML file (`CONFIG_PATH`)** > **field defaults** ([`config.py`](src/dbserve/config.py)).

Key YAML sections (see [`configs/slo_aware.yaml`](configs/slo_aware.yaml)):

- **`server`**: `host`, `port`, `workers` (`1` recommended for single-GPU CUDA access)
- **`batching`**: `mode` (`none` | `fixed` | `adaptive` | `slo_aware`), `fixed_batch_size`, `max_batch_size`, `max_wait_ms`, `max_queue_size`, `slo_ms`, `slo_safety_margin_ms`, `request_timeout_ms`, `profile_path`
- **`model`**: `name` (`resnet18` | `resnet50` | `vit_b_16`), `device` (`cuda:0` | `cpu`), `precision` (`fp32` | `fp16` | `bf16`), `channels_last`, `pinned_memory`, `torch_compile`, `top_k`, `preprocess_workers`, `warmup_batches`, `max_content_length_mb`

---

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Service status, active scheduling mode, model name, device, and precision |
| `/config` | `GET` | Effective validated runtime configuration |
| `/stats` | `GET` | Processed count, batch size histogram, queue depth, shed/timeout/cancel totals, and EWMAs |
| `/metrics` | `GET` | Prometheus text exposition (latency/batch/queue histograms + optional `pynvml` GPU gauges) |
| `/predict` | `POST` | Single-image inference (`file` multipart; optional `X-Request-ID`, `X-Deadline-Ms` headers) |
| `/predict/batch` | `POST` | Explicit client-side batch inference (`files` multipart) |

### Example Requests & Response

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/stats
curl -X POST -H "X-Deadline-Ms: 80" -F "file=@test_images/synthetic.jpg" http://127.0.0.1:8000/predict
curl -X POST -F "files=@test_images/synthetic.jpg" -F "files=@test_images/synthetic.jpg" http://127.0.0.1:8000/predict/batch
```

Example `/predict` JSON response (`schemas.PredictResponse`):

```json
{
  "class_id": 899,
  "label": "water jug",
  "top_k": [
    { "class_id": 899, "label": "water jug", "probability": 0.142 }
  ],
  "batch_size": 8,
  "preprocess_ms": 1.84,
  "queue_ms": 11.21,
  "h2d_ms": 0.64,
  "gpu_batch_ms": 14.35,
  "postprocess_ms": 0.19,
  "server_batch_ms": 15.18,
  "server_total_ms": 28.23,
  "request_id": "9f1c2e7a-..."
}
```

---

## Benchmarking & Reproduction

1. **Profile isolated GPU latency vs. batch size** (writes `configs/profiles/<model>.json`):
   ```powershell
   .\.venv\Scripts\python benchmarks/profile_model.py --models resnet18 resnet50 vit_b_16 --max-batch 32
   ```
2. **Run quick (~3.5 min) or full multi-repeat benchmark sweep**:
   ```powershell
   .\scripts\bench_quick.ps1
   .\scripts\bench_full.ps1
   ```
3. **Run the ONNX Runtime GPU baseline** (requires `pip install -e ".[onnx]"`):
   ```powershell
   .\scripts\bench_triton_ort.ps1
   ```
4. **Compute pooled statistics and regenerate the 6 figures under `results/<timestamp>/figures/`**:
   ```powershell
   .\.venv\Scripts\python benchmarks/analyze.py --results-dir results/<timestamp> --slo-ms 80
   ```

---

## Empirical Results (Legacy Dec 3 Snapshot — Superseded)

> **Audit Warning (2026-12-20):** The legacy tables below were single-trial (`n=1`, `ci95=0.0`) runs collected on driver `621.24` without `system_info.json` and compared FP32 ORT (`max_batch=16`) against FP16 PyTorch. For the **remediated, verified pilot (`n=1`, `15 s`, driver `621.40`, active-window GPU telemetry)** and the **strictly matched FP32 PyTorch vs ORT CUDA parity results**, see [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md) and [docs/POST_AUDIT_REMEDIATION.md](docs/POST_AUDIT_REMEDIATION.md).

All legacy measurements below were collected on **Windows 11**, **Python 3.11.9**, **PyTorch 2.11.0+cu128**, **NVIDIA Driver 621.24**, and an **NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM)**.

### 1. Isolated GPU Kernel Profiles (`benchmarks/profile_model.py`)

| Model (Precision) | `bs=1` GPU ms (img/s) | `bs=16` GPU ms (img/s) | `bs=32` GPU ms (img/s) | Peak VRAM @ `bs=32` | Linear Fit (`a + c·b`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `resnet18` (`fp32`) | 6.02 ms (166.2) | 8.04 ms (1989.3) | 16.49 ms (1940.7) | 269.1 MiB | `4.306 + 0.3322·b` |
| `resnet50` (`fp16`) | 15.28 ms (65.5) | 14.62 ms (1094.5) | 24.64 ms (1298.7) | 288.4 MiB | `13.167 + 0.2645·b` |
| `vit_b_16` (`fp16`) | 17.11 ms (58.4) | 36.34 ms (440.3) | 72.67 ms (440.4) | 524.8 MiB | `11.435 + 1.8244·b` |

### 2. End-to-End `resnet50` (`fp16`) vs. ONNX Runtime GPU (`CUDAExecutionProvider`)

Measured using `run_suite.py --quick` (`slo_ms = 80.0 ms`; recorded while laptop GPU operated in a ~4.6–5.8 W low-power SM clock state):

| Workload | Policy / Baseline | Throughput (RPS) | Shed Rate | Pooled p50 (ms) | Pooled p95 (ms) | Avg Batch |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Closed `c=16` | `none` | 29.05 | 0.0% | 397.1 | 471.1 | 1.00 |
| Closed `c=16` | `fixed` (`B=8`) | **62.35** | 0.0% | **91.4** | 276.0 | 7.52 |
| Closed `c=16` | `adaptive` | 55.96 | 0.0% | 108.4 | 264.6 | 7.70 |
| Closed `c=16` | `slo_aware` | 55.71 | 2.5% | 134.0 | **223.3** | 15.12 |
| Poisson `60 req/s` | `none` | 10.41 | 0.0% | 4458.2 | 4920.4 | 1.00 |
| Poisson `60 req/s` | `fixed` (`B=8`) | 15.48 | 0.0% | 563.6 | 1356.0 | 6.07 |
| Poisson `60 req/s` | `adaptive` | 15.95 | 0.0% | 402.6 | 959.4 | 9.69 |
| Poisson `60 req/s` | `ort_fixed` (`CUDAExecutionProvider`, `B=16`) | **16.05** | 0.0% | 1047.0 | 2543.5 | 14.59 |
| Poisson `60 req/s` | `slo_aware` (`slo_ms=80`) | 7.51 | 65.6% | **289.4** | **699.8** | 3.59 |
| Poisson `140 req/s` | `none` | 8.56 | 0.0% | 4896.9 | 4994.1 | 1.00 |
| Poisson `140 req/s` | `fixed` (`B=8`) | 34.95 | 0.0% | 1705.5 | 2849.5 | 7.82 |
| Poisson `140 req/s` | `adaptive` | **37.34** | 0.0% | 1330.4 | **2033.3** | 14.40 |
| Poisson `140 req/s` | `ort_fixed` (`CUDAExecutionProvider`, `B=16`) | 36.30 | 0.0% | **993.5** | 2306.9 | 15.77 |

For detailed stage latency breakdowns, latency CDFs, batch histograms, goodput plots, and root-cause analyses, see [docs/REPORT.md](docs/REPORT.md).

---

## Testing & Code Quality

Run linting, formatting checks, strict type checking, and tests locally:

```powershell
.\.venv\Scripts\ruff check src tests benchmarks
.\.venv\Scripts\ruff format --check src tests benchmarks
.\.venv\Scripts\mypy --strict src/dbserve
.\.venv\Scripts\pytest --cov=dbserve --cov-report=term-missing
```

---

## Limitations & Future Work

- **Single-GPU, single-process inference worker:** Serializes CUDA execution via `ThreadPoolExecutor(max_workers=1)`; multi-GPU and concurrent CUDA streams are outside current scope.
- **Laptop thermal/power boost sensitivity:** Short bursts can stay in low-wattage SM clock states unless run on AC power in Best Performance mode with sustained warm-up.
- **Baseline execution environment:** Because Docker and NVIDIA Container Toolkit were not installed on the local Windows host, the empirical baseline uses `onnxruntime-gpu` (`CUDAExecutionProvider`, FP32 ONNX) inside a matching FastAPI dynamic batcher; NVIDIA Triton `config.pbtxt` and Compose definitions are provided for Linux/WSL2 verification.
- **Synthetic workload images:** `test_images/synthetic.jpg` is pseudorandom RGB noise meant solely for throughput/latency systems testing, not Top-1 accuracy benchmarking.

See [docs/limitations.md](docs/limitations.md) for full caveats.

---

## Contributors & Citation

Developed for **Deep Learning with Accelerated Computing (25CS3112E)**, A.Y. 2026–2027 (Team 5, Section 13; Guide: Mrs. A. Jyothi).

- **Shreyas Panjala**
- **Ch Karthikeya**
- **Sujit Vakkalanka**

Licensed under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
