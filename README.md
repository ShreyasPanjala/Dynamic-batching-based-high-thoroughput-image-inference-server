# Dynamic Batching-Based High-Throughput Image Inference Server

[![CI](https://github.com/ShreyasPanjala/Dynamic-batching-based-high-thoroughput-image-inference-server/actions/workflows/ci.yml/badge.svg)](https://github.com/ShreyasPanjala/Dynamic-batching-based-high-thoroughput-image-inference-server/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![PyTorch 2.11 + CUDA 12.8](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-ee4c2c.svg)](pyproject.toml)
[![Typed: mypy --strict](https://img.shields.io/badge/mypy-strict-blue.svg)](pyproject.toml)
[![Lint: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An asynchronous, GPU-accelerated computer vision inference server (**`dbserve`**) built with **FastAPI**, **PyTorch**, and **CUDA**, designed to investigate and mitigate throughput–latency trade-offs under concurrent load through pluggable dynamic batching policies.

`dbserve` pairs off-event-loop `uint8` preprocessing, pinned host-to-device staging, on-GPU normalization, bounded admission control, and `torch.cuda.Event` kernel instrumentation with five batching policies (`none`, `fixed`, `adaptive`, `slo_aware`, and `goodput_aware`), Prometheus/Grafana observability, MLflow provenance tracking, and a decoupled open-loop Poisson/MMPP benchmark harness alongside a matched **ONNX Runtime GPU (`CUDAExecutionProvider`)** parity script.

> **Status & Scientific Integrity Note (2026-12-21):** Following an independent ML research audit and post-audit remediation, all benchmark findings below reflect the **held-out 36-run comparison (`seed_base=900`, `n=3` repeats × `10 s`/run, `resnet50` FP16, COCO `val2017`, `slo_ms = 80 ms`)** and **interleaved paired PyTorch vs. ONNX Runtime CUDA EP parity** — see [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md) and [docs/GOODPUT_V2_EVALUATION.md](docs/GOODPUT_V2_EVALUATION.md). The full 75-run matrix (`results/exp_full_matrix_frozen/`) remains incomplete (partial `none` `r=1` trials only); NVIDIA Triton container benchmarking and remote CI remain unverified.

---

## Key Highlights & Measured Findings (`resnet50` FP16, RTX 4060 Laptop GPU)

![Throughput vs Pooled p95 Latency](docs/assets/throughput_vs_p95.png)

- **Batch-coalescing policies (`adaptive`, `fixed`) outperform `goodput_aware` variants under medium-to-high load (`60–100 req/s`):** On held-out `n=3` Poisson trials (`slo_ms = 80 ms`), `adaptive` achieved **`45.32 ± 7.45 req/s` goodput** (`77.7%` deadline compliance, `0.0%` shed, `58.31 ± 4.58 req/s` total successful predictions) at `60 req/s` and **`38.19 ± 8.40 req/s` goodput** (`38.4%` deadline compliance, `99.46 ± 1.43 req/s` successful predictions) at `100 req/s`. `fixed` achieved **`41.58 ± 2.96 req/s`** (`60 req/s`) and **`33.12 ± 5.67 req/s`** (`100 req/s`) goodput.
- **Honest negative finding for `goodput_aware` (`v1` & `v2`) under tight `80 ms` SLO:** Proactive per-request admission shedding (`goodput_v1`: `51.7%–80.5%` shed; `goodput_v2`: `64.2%–96.9%` shed) kept conditional surviving-request p95 latency lower (`84.8–129.1 ms` for `v1`), but severely reduced **overall deadline compliance** (`9.90–22.59 req/s` goodput for `v1`; `1.32–10.13 req/s` for `v2`). **Evidence-supported explanation (not conclusively established causation):** heavy shedding kept batches near `bs=1.00–1.02` and coincided with GPU SM clocks dropping to `210–420 MHz` (`1.94–4.16 W`) vs. `788–900 MHz` (`7.40–9.26 W`) under `adaptive`/`fixed`.
- **Interleaved paired ORT CUDA EP vs. PyTorch (`resnet50` FP32, `2640 MHz`):** On identical tensor batches (`top1_agreement = 1.0000`, `max_logit_abs_diff = 0.003372`), ORT CUDA EP is faster in compute-only latency at `bs=1–8` (`5.34–11.55 ms` vs. `12.76–14.37 ms`), while at `bs=16` full-batch latency with pinned H2D is comparable (`32.11 ms` PyTorch vs. `34.14 ms` ORT).
- **Verification & Dataset Scope:** Before repository cleanup, **`78/78` automated tests passed** locally (**`84%` code coverage**) and **`15/15` robustness corpus checks passed**. The COCO `val2017` workload dataset contains **`5,000` images**; ImageNet-V2 contains **`10,000` images**, of which accuracy evaluation currently covers only the **`500`-image `resnet18` subset** (`0.5900` Top-1, `1.0000` FP32/FP16 agreement).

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
| **`slo_aware`** | Uses offline fitted linear latency model (`gpu_ms(b) ≈ a + c·b`) + bounded online EWMA residual calibration; dispatches when `b+1` threatens `min_slack` | Proactively sheds unachievable queued requests (`HTTP 503 Retry-After`) to protect surviving-request latency | Latency-critical services with explicit SLOs |
| **`goodput_aware`** | Combines `AdmissionController`, end-to-end latency estimation (`preprocess + queue + gpu + response_overhead`), optional EDF ordering, and online residual/curve calibration (`v1`/`v2`) | Bounds surviving-request p95 latency via early `503` shedding, but under tight `80 ms` SLOs on dynamically clocked laptop GPUs can under-batch (`bs≈1`) and lose goodput to `adaptive`/`fixed` | Controlled admission/SLO studies and ablation research |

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
│   ├── run_experiment.py           # Automated multi-policy benchmark & MLflow runner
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

## Empirical Results (Held-Out 36-Run Comparison & Paired ORT Parity)

> **Metric Distinction:** **Throughput (RPS)** counts all successful HTTP `200` predictions per second, whereas **Goodput (RPS)** and **Deadline Compliance (DC)** count only successful predictions that finish within `latency_ms <= 80.0 ms` (all offered requests in the denominator).

All measurements below were collected on **Windows 11 (`10.0.26300`)**, **Python `3.11.9`**, **PyTorch `2.11.0+cu128`**, **NVIDIA Driver `621.40`**, and an **NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` VRAM)** without forced GPU clock locking.

### 1. Held-Out `n=3` Poisson Comparison (`results/exp_compare_v2_fixed_heldout`, `seed_base=900`, `slo_ms = 80 ms`)

| Rate | Policy | Throughput (RPS ± 95% CI) | Goodput ≤80 ms (RPS ± 95% CI) | DC (All) | Shed (%) | Pooled p95 (ms) | Avg Batch | SM MHz |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | `fixed` | `29.52 ± 3.45` | **`24.80 ± 3.62`** | **0.8401** | 0.0% | 100.3 | 1.97 | 562 |
| 30 | `adaptive` | `28.27 ± 4.95` | `23.16 ± 8.76` | 0.8153 | 0.0% | 1559.8* | 3.39 | 525 |
| 30 | `goodput_v1` | `24.85 ± 2.09` | `22.59 ± 1.77` | 0.7658 | 15.8% | **84.8** | 1.02 | 660 |
| 30 | `goodput_v2` | `10.56 ± 19.14` | `9.13 ± 17.28` | 0.3097 | 64.2% | 97.2 | 1.02 | 332 |
| 60 | `adaptive` | `58.31 ± 4.58` | **`45.32 ± 7.45`** | **0.7773** | 0.0% | 103.8 | 3.32 | 900 |
| 60 | `fixed` | `58.36 ± 4.62` | `41.58 ± 2.96` | 0.7125 | 0.0% | 112.2 | 3.38 | 792 |
| 60 | `goodput_v1` | `28.19 ± 0.93` | `22.29 ± 3.69` | 0.3818 | 51.7% | **97.5** | 1.01 | 642 |
| 60 | `goodput_v2` | `13.89 ± 4.12` | `10.13 ± 3.22` | 0.1733 | 76.2% | 111.4 | 1.00 | 420 |
| 100 | `adaptive` | **`99.46 ± 1.43`** | **`38.19 ± 8.40`** | **0.3839** | 0.0% | 349.4 | 8.81 | 788 |
| 100 | `fixed` | `97.83 ± 7.55` | `33.12 ± 5.67` | 0.3353 | 0.9% | 463.9 | 5.95 | 898 |
| 100 | `goodput_v1` | `19.40 ± 2.92` | `9.90 ± 3.57` | 0.0996 | 80.5% | **129.1** | 1.00 | 460 |
| 100 | `goodput_v2` | `3.06 ± 2.35` | `1.32 ± 2.41` | 0.0133 | **96.9%** | 431.6 | 1.00 | 210 |

*\*`adaptive r=30` pooled p95 reflects one outlier repeat (`r2`, `480 MHz`, `p95 = 1872.7 ms`); `r1` was `176.3 ms` and `r3` was `83.7 ms`.*

### 2. Interleaved Paired PyTorch vs. ONNX Runtime CUDA EP (`results/runtime_parity_resnet50_fp32_paired.json`)

Strictly matched `resnet50` (`IMAGENET1K_V2`, FP32 NCHW, all rows at `2640 MHz`, `top1_agreement = 1.0000`, `max_logit_abs_diff = 0.003372`):

| Batch Size | PyTorch Compute / Full (ms) | ORT CUDA Compute / Full (ms) |
| ---: | ---: | ---: |
| `1` | `14.36 / 15.10` | **`5.34 / 6.33`** |
| `4` | `14.37 / 15.67` | **`6.66 / 8.63`** |
| `8` | `12.76 / 15.82` | **`11.55 / 15.15`** |
| `16` | `26.98` / **`32.11`** | **`26.17`** / `34.14` |

See [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md), [docs/GOODPUT_V2_EVALUATION.md](docs/GOODPUT_V2_EVALUATION.md), and [docs/REPORT.md](docs/REPORT.md) (historical Dec 3 phase report) for full details.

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
