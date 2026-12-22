# Dynamic Batching-Based High-Throughput Image Inference Server

[![CI](https://github.com/ShreyasPanjala/Dynamic-batching-based-high-thoroughput-image-inference-server/actions/workflows/ci.yml/badge.svg)](https://github.com/ShreyasPanjala/Dynamic-batching-based-high-thoroughput-image-inference-server/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![PyTorch 2.11 + CUDA 12.8](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-ee4c2c.svg)](pyproject.toml)
[![Typed: mypy --strict](https://img.shields.io/badge/mypy-strict-blue.svg)](pyproject.toml)
[![Lint: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An asynchronous, GPU-accelerated computer vision inference server (**`dbserve`**) built with **FastAPI**, **PyTorch**, and **CUDA**, designed to investigate and mitigate throughput–latency trade-offs under concurrent load through pluggable dynamic batching policies.

`dbserve` pairs off-event-loop `uint8` preprocessing, pinned host-to-device staging, on-GPU normalization, bounded admission control, and `torch.cuda.Event` kernel instrumentation with five batching policies (`none`, `fixed`, `adaptive`, `slo_aware`, and `goodput_aware`), Prometheus/Grafana observability, MLflow provenance tracking, and a decoupled open-loop Poisson/MMPP benchmark harness alongside a matched **ONNX Runtime GPU (`CUDAExecutionProvider`)** parity script.

> **Status & Scientific Integrity Note (2026-12-22):** The **complete research campaign** (**`181` total serving trials**: `169` clean `dbserve` controlled trials + `12` **NVIDIA Triton `24.08-py3` GPU container** reference trials, plus **`30,000` full ImageNet-V2 image-model evaluations** — `10,000` images × `3` models; `git_dirty=False` on all `dbserve` trials, `0` unaccounted, `0` client saturations, `0` non-SLO failures) is complete — see [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md). Clock-locked causal ablations remain unverified (unsupported on laptop GPU governor). Triton runs are contextualized system references under a different protocol (pre-decoded FP32 binary HTTP v2 in Linux WSL2), **not** a matched kernel-only comparison.

---

## Key Highlights & Measured Findings (`resnet50` FP16, RTX 4060 Laptop GPU)

![Throughput vs Pooled p95 Latency](docs/assets/throughput_vs_p95.png)

- **Dynamic batching dominates sequential `none` at medium-to-saturated load (`75`-run matrix, `slo_ms = 80 ms`):** At `60 req/s` Poisson, `fixed` achieves **`49.90 ± 5.39 req/s` goodput** (`84.6%` DC, `p95 = 98.4 ms`) and `adaptive` achieves **`47.82 ± 4.17`** (`81.1%` DC) vs. `none` at **`0.10 req/s`** (`39.7%` timeouts, `p95 = 5006.5 ms`). At **`140 req/s` saturation**, **`adaptive` leads (`18.32 ± 11.01 req/s`, `p95 = 545.2 ms`, `bs = 15.39`)**, just ahead of **`slo_aware` (`17.48 ± 2.36`, `28.9%` shed, `p95 = 257.0 ms`)**, while `fixed` (`B=8`) collapses to `6.04 req/s` (`p95 = 1995.3 ms`).
- **Bursty MMPP workloads favor `adaptive`:** Under two-state bursty MMPP (`low=60 / high=150 rps`), `adaptive` achieved **`41.64 ± 6.90 req/s` goodput** (`bs = 10.74`) vs. `fixed` (`34.62 ± 5.62`), `slo_aware` (`26.03 ± 5.36`), `goodput_aware` (`19.58 ± 2.94`), and `none` (`0.53 ± 0.63`).
- **Honest negative finding & ablation proof for `goodput_aware`:** Under tight `80 ms` SLOs on `resnet50` FP16, `goodput_aware` over-shed (`41.3%–89.3%` at `60–140 rps`, `bs=1.00–1.05`) and lost to `fixed`/`adaptive`. **Ablation (`24` runs)** proved that online correction, EDF, and admission control each *helped* at `100 rps`, while the conservative e2e `bs=1` shedding + adaptive-batch interaction caused the loss (`gp_gpu_only`: **`47.43 req/s`**, **`2.41×`** `gp_full`; `gp_no_adapt`: **`43.66 req/s`**, **`2.22×`**). Cross-model **`vit_b_16`** (`2445–2640 MHz` boost) corroborated this: `goodput_aware` shed only `6.4%` (`44.02 req/s` vs `adaptive` `46.62`).
- **Full `10,000`-image ImageNet-V2 Accuracy (`cuda:0`, `seed=42`):** `resnet18` (`0.5724` Top-1, `0.9989` FP32/FP16 agree), `resnet50` (**`0.6994`** Top-1, `0.9994` agree), `vit_b_16` (`0.6952` Top-1, **`0.8924`** Top-5, `0.9991` agree); `1.0000` seq/batch agreement across all 3 models.
- **NVIDIA Triton `24.08-py3` GPU Container Reference (`12` trials, pre-decoded FP32 binary HTTP v2, WSL2):** Parity `top1_agreement = 1.0` (`max_logit_abs_diff = 0.001351`). Warm repeats (`r=2,3`) reached **`52.28`** (`60 rps`), **`82.95`** (`100 rps`), and **`93.91 req/s`** (`140 rps`) goodput at `1130–2325 MHz` (while `rep=1` hit `4.2–4.4 s` dynamic-shape warmup stalls; all-3-repeat CIs and protocol differences disclosed in [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md)).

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
    POL -->|"goodput_aware"| P5["E2E Est. + Admission + EDF"]
    P1 & P2 & P3 & P4 & P5 -->|"FIFO / EDF Batch"| EXEC["Single GPU Worker Thread"]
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
- **`batching`**: `mode` (`none` | `fixed` | `adaptive` | `slo_aware` | `goodput_aware`), `fixed_batch_size`, `max_batch_size`, `max_wait_ms`, `max_queue_size`, `slo_ms`, `slo_safety_margin_ms`, `request_timeout_ms`, `profile_path`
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

## Empirical Results (`181` Serving Trials, `30,000` ImageNet-V2 Evaluations, Paired ORT & Triton `24.08` Reference)

> **Metric Distinction:** **Throughput (RPS)** counts all successful HTTP `200` predictions per second, whereas **Goodput (RPS)** and **Deadline Compliance (`DC_all`)** count only successful predictions completing within `latency_ms <= 80.0 ms` (all offered requests in the denominator).

All `dbserve` measurements below were collected on **Windows 11 (`10.0.26300`)**, **Python `3.11.9`**, **PyTorch `2.11.0+cu128`**, **NVIDIA Driver `621.40`**, AC power (`BatteryStatus = 2`), and an **NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` VRAM)** without forced GPU clock locking (`0` unaccounted, `0` client saturations, `0` non-SLO failures across all `169` `dbserve` trials; `git_dirty=False`). Total campaign: `75` full-matrix + `24` ablation + `20` `resnet18` + `20` `vit_b_16` + `30` MMPP + `12` Triton = **`181` serving trials**, plus **`30,000` ImageNet-V2 image-model evaluations** (`10,000` × `3` models). Invalid WinError 1455 runs remain archived with `INVALID_FOR_COMPARISON.md` under `results/exp_full_matrix_campaign_invalid_backup/`.

### 1. Full 75-Run Frozen Matrix (`results/exp_full_matrix_campaign`, `seed_base=2027`, `60 s × 3 repeats`, `slo_ms = 80 ms`)

| Rate | Policy | Throughput (RPS ± 95% CI) | Goodput ≤80 ms (RPS ± 95% CI) | `DC_all` | Shed % | TO % | Pooled p95 (ms) | Avg Batch | SM MHz |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | `none` | `9.76 ± 0.80` | **`9.00 ± 0.69`** | **`0.9227`** | `0.0%` | `0.0%` | `86.7` | `1.00` | `365` |
| 10 | `goodput_aware` | `9.46 ± 0.97` | `8.83 ± 1.07` | `0.9047` | `3.1%` | `0.0%` | **`83.5`** | `1.01` | `330` |
| 10 | `adaptive` | `9.76 ± 0.80` | `7.36 ± 1.80` | `0.7540` | `0.0%` | `0.0%` | `99.7` | `1.18` | `328` |
| 10 | `fixed` | `9.75 ± 0.80` | `6.39 ± 0.75` | `0.6556` | `0.0%` | `0.0%` | `104.3` | `1.25` | `300` |
| 10 | `slo_aware` | `9.67 ± 0.75` | `1.07 ± 0.06` | `0.1100` | `0.8%` | `0.0%` | `132.2` | `1.59` | `260` |
| 30 | `fixed` | `29.94 ± 1.51` | **`27.82 ± 1.16`** | **`0.9292`** | `0.0%` | `0.0%` | **`84.0`** | `1.78` | `615` |
| 30 | `adaptive` | `29.94 ± 1.50` | `27.02 ± 2.46` | `0.9024` | `0.0%` | `0.0%` | `87.2` | `1.87` | `585` |
| 30 | `goodput_aware` | `26.91 ± 0.52` | `24.60 ± 1.23` | `0.8218` | `10.1%` | `0.0%` | `85.7` | `1.14` | `800` |
| 30 | `none` | `29.93 ± 1.47` | `21.56 ± 4.05` | `0.7207` | `0.0%` | `0.0%` | `157.4` | `1.00` | `918` |
| 30 | `slo_aware` | `29.86 ± 1.53` | `11.72 ± 0.71` | `0.3921` | `0.2%` | `0.0%` | `118.6` | `2.77` | `445` |
| 60 | `fixed` | `58.96 ± 0.87` | **`49.90 ± 5.39`** | **`0.8464`** | `0.0%` | `0.0%` | **`98.4`** | `2.99` | `942` |
| 60 | `adaptive` | `58.96 ± 0.87` | `47.82 ± 4.17` | `0.8111` | `0.0%` | `0.0%` | `102.5` | `3.22` | `925` |
| 60 | `slo_aware` | `58.32 ± 1.15` | `27.02 ± 0.20` | `0.4585` | `1.0%` | `0.0%` | `117.6` | `4.17` | `595` |
| 60 | `goodput_aware` | `34.61 ± 1.93` | `25.74 ± 1.95` | `0.4367` | `41.3%` | `0.0%` | `99.0` | `1.05` | `955` |
| 60 | `none` | `30.46 ± 18.94` | `0.10 ± 0.34` | `0.0019` | `4.7%` | `39.7%` | `5006.5` | `1.00` | `975` |
| 100 | `fixed` | `100.14 ± 4.72` | **`56.13 ± 20.00`** | **`0.5613`** | `0.0%` | `0.0%` | `166.3` | `5.07` | `880` |
| 100 | `adaptive` | `100.05 ± 4.11` | `49.35 ± 13.93` | `0.4934` | `0.1%` | `0.0%` | `310.8` | `7.39` | `835` |
| 100 | `slo_aware` | `93.62 ± 5.11` | `36.16 ± 3.47` | `0.3612` | `6.5%` | `0.0%` | `144.6` | `6.16` | `892` |
| 100 | `goodput_aware` | `26.63 ± 0.71` | `14.20 ± 1.28` | `0.1420` | `73.4%` | `0.0%` | **`121.3`** | `1.00` | `688` |
| 100 | `none` | `19.40 ± 2.93` | `0.03 ± 0.06` | `0.0003` | `40.6%` | `38.5%` | `5016.3` | `1.00` | `875` |
| 140 | `adaptive` | **`140.14 ± 1.82`** | **`18.32 ± 11.01`** | **`0.1306`** | `0.2%` | `0.0%` | `545.2` | `15.39` | `812` |
| 140 | `slo_aware` | `99.76 ± 2.79` | `17.48 ± 2.36` | `0.1245` | `28.9%` | `0.0%` | `257.0` | `8.35` | `698` |
| 140 | `fixed` | `138.65 ± 5.93` | `6.04 ± 13.00` | `0.0431` | `1.2%` | `0.0%` | `1995.3` | `7.79` | `928` |
| 140 | `goodput_aware` | `15.07 ± 1.69` | `5.01 ± 0.76` | `0.0357` | `89.3%` | `0.0%` | **`191.8`** | `1.00` | `430` |
| 140 | `none` | `16.93 ± 3.49` | `0.01 ± 0.02` | `0.0001` | `57.6%` | `29.4%` | `5037.1` | `1.00` | `640` |

### 2. Full `10,000`-Image ImageNet-V2 Accuracy (`cuda:0`, `batch_size=32`, `seed=42`)

| Model | FP32 Top-1 | FP32 Top-5 | FP16 Top-1 | FP32/FP16 Agree | Seq/Batch Agree (`n=32`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | `0.5724` | `0.8002` | `0.5720` | `0.9989` | `1.0000` |
| `resnet50` | **`0.6994`** | `0.8881` | **`0.6996`** | **`0.9994`** | `1.0000` |
| `vit_b_16` | `0.6952` | **`0.8924`** | `0.6956` | `0.9991` | `1.0000` |

### 3. Interleaved Paired PyTorch vs. ONNX Runtime CUDA EP (`results/runtime_parity_resnet50_fp32_paired.json`)

Strictly matched `resnet50` (`IMAGENET1K_V2`, FP32 NCHW, all rows at `2640 MHz`, `top1_agreement = 1.0000`, `max_logit_abs_diff = 0.003372`):

| Batch Size | PyTorch Compute / Full (ms) | ORT CUDA Compute / Full (ms) |
| ---: | ---: | ---: |
| `1` | `14.36 / 15.10` | **`5.34 / 6.33`** |
| `4` | `14.37 / 15.67` | **`6.66 / 8.63`** |
| `8` | `12.76 / 15.82` | **`11.55 / 15.15`** |
| `16` | `26.98` / **`32.11`** | **`26.17`** / `34.14` |

### 4. NVIDIA Triton `24.08-py3` Reference & Protocol Fairness Disclosure (`12` trials, `results/exp_triton_campaign/`)

> **Not a Matched Comparison:** Triton and `dbserve` were evaluated under intentionally different serving protocols and environments. Do **not** compare these raw HTTP goodput figures as an apples-to-apples kernel-only benchmark.

| Dimension | `dbserve` (`exp_full_matrix_campaign`) | NVIDIA Triton `24.08-py3` (`exp_triton_campaign`) |
| :--- | :--- | :--- |
| Input payload | Raw JPEG multipart upload (`POST /predict`) | Pre-decoded FP32 NCHW binary tensor (KServe v2 HTTP) |
| Preprocessing | Server-side Pillow decode/resize/crop + GPU norm | Client-side decode/resize/crop/normalize before send |
| Runtime & precision | PyTorch `2.11.0+cu128`, `channels_last`, **FP16** | `onnxruntime_onnx` EP, **FP32** ONNX |
| Batching config | `max_batch_size=16`, `max_wait_ms=20` (5 policies) | `max_batch_size=16`, `preferred=[4,8,16]`, `max_queue_delay=20 ms` |
| OS / environment | Native Windows 11 (`60 s × 3` repeats) | Docker Desktop Linux/WSL2 NVIDIA runtime (`15 s × 3` repeats) |
| Median SM clock range | `255–1005 MHz` across trials | `1130–2325 MHz` mean per-rate median (`765–2640 MHz` per trial) |

Numerical parity vs. PyTorch `resnet50` `IMAGENET1K_V2` FP32: `top1_agreement = 1.0`, `max_logit_abs_diff = 0.001351`, `mean_logit_abs_diff = 0.000196`. All `12/12` trials had `0` failures, `0` unaccounted, `0` client saturations, and `max p95_arrival_lag_ms = 2.750 ms`. Warm repeats (`r=2,3`) reached `28.14` (`30 rps`), `52.28` (`60 rps`), `82.95` (`100 rps`), and `93.91 req/s` (`140 rps`) goodput, while `r=1` exhibited `4.2–4.4 s` dynamic-shape warmup stalls at `30`, `100`, and `140 rps` (all-3-repeat CIs and full tables in [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md)).

See [docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md) for the complete ablation, cross-model (`resnet18`, `vit_b_16`), MMPP bursty workload, paired effect sizes (`Cohen's dz`), and scientific integrity disclosures.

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
- **External baseline protocol differences:** Both the interleaved paired `onnxruntime-gpu` (`CUDAExecutionProvider`, FP32 NCHW tensor-only) parity check and the **NVIDIA Triton `24.08-py3` GPU container** reference (`12` trials via Docker Desktop Linux/WSL2) are complete. Because Triton received pre-decoded FP32 binary tensors over KServe v2 HTTP inside WSL2 (`1130–2325 MHz`) while `dbserve` decoded raw JPEGs and ran PyTorch FP16 on Windows (`255–1005 MHz`), those serving numbers are contextualized references rather than matched kernel-only comparisons.
- **Synthetic workload images:** `test_images/synthetic.jpg` is pseudorandom RGB noise meant solely for throughput/latency systems testing, not Top-1 accuracy benchmarking.

See [docs/limitations.md](docs/limitations.md) for full caveats.

---

## Contributors & Citation

Developed for **Deep Learning with Accelerated Computing (25CS3112E)**, A.Y. 2026–2027 (Team 5, Section 13; Guide: Mrs. A. Jyothi).

- **Shreyas Panjala**
- **Ch Karthikeya**
- **Sujit Vakkalanka**

Licensed under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
