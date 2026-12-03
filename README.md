# Dynamic Batching-Based High-Throughput Image Inference Server

[![CI](https://github.com/SujitVakkalanka1/DLAC-Project-/actions/workflows/ci.yml/badge.svg)](https://github.com/SujitVakkalanka1/DLAC-Project-/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-84%25-brightgreen)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)

An asynchronous, GPU-accelerated vision inference server (`dbserve`) built with **FastAPI**, **PyTorch**, and **CUDA**, featuring off-event-loop `uint8` preprocessing, pinned H2D staging, Prometheus observability, an open-loop Poisson/MMPP benchmark harness, and a latency-model-driven **SLO-aware dynamic batcher** evaluated against an **ONNX Runtime GPU** baseline.

> **Disclaimer:** Results depend heavily on hardware, GPU power/thermal state (TGP), PyTorch/CUDA versions, model architecture, and workload arrival pattern. This is an experimental academic and ML-systems engineering project, not a claim of universal superiority over production inference servers.

---

## Headline Results (`resnet50` FP16, RTX 4060 Laptop GPU)

![Throughput vs Pooled p95 Latency](docs/assets/throughput_vs_p95.png)

- **Dynamic batching multiplies saturated throughput:** Under open-loop Poisson `140 req/s` traffic on `resnet50`, `adaptive` achieves **37.34 RPS** (mean batch `14.40`, `p95=2033 ms`) vs. `none` at **8.56 RPS** (`p95=4994 ms`, 436 timeouts) — **4.36x higher throughput** and **2.46x lower p95 latency**.
- **Closed-loop scaling (`c=16`):** `fixed` reaches **62.35 RPS** and `slo_aware` reaches **55.71 RPS** (`p95=223.3 ms`, avg batch `15.12`) compared to `none` at **29.05 RPS** (`p95=471.1 ms`).
- **Baseline parity (`ort_fixed`, `CUDAExecutionProvider`):** Under identical `60 req/s` Poisson load, `dbserve adaptive` achieves matching throughput (**15.95 vs. 16.05 RPS**) with **2.65x lower p95 latency** (**959.4 ms vs. 2543.5 ms**) via adaptive batch sizing and GPU-side normalization.
- **Overload protection (`slo_aware`):** Under tight `slo_ms=80 ms` at `60 req/s` Poisson load, proactive load shedding (`65.6%` shed with HTTP `503`) keeps served `p95` at **699.8 ms** (`p50=289.4 ms`) instead of letting queues blow past 4.9 seconds.
- **Root-cause optimization:** Replacing single-loop `httpx.AsyncClient` contention and moving `uint8` normalization onto GPU eliminated the `c=4 -> c=32` throughput collapse on `resnet18` (`47.82 RPS` -> `97.47–111.19 RPS`).

*(Note: The `run_suite.py --quick` sweep ran in a low-power ~4.6–5.8 W GPU boost state; see [Benchmark Results](#benchmark-results) and [Limitations](#limitations--future-work).)*

---

## Quickstart (Windows PowerShell & Docker)

### Local Setup (Windows 11 / PowerShell)

```powershell
git clone https://github.com/SujitVakkalanka1/DLAC-Project-.git
cd DLAC-Project-

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install PyTorch matching your NVIDIA CUDA driver (e.g. CUDA 12.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,bench]"

# Generate deterministic test image and collect system telemetry
python benchmarks/make_test_image.py
python benchmarks/system_info.py
```

Run the server (`configs/resnet50.yaml` or env vars):

```powershell
$env:CONFIG_PATH = "configs/resnet50.yaml"
uvicorn dbserve.app:app --host 127.0.0.1 --port 8000 --workers 1
```

Or use the PowerShell helper scripts:

```powershell
.\scripts\run.ps1 -ConfigPath configs/resnet50.yaml
.\scripts\test.ps1
.\scripts\lint.ps1
.\scripts\typecheck.ps1
```

### Docker Compose (Linux / Windows WSL2 + NVIDIA Container Toolkit)

```bash
docker compose up --build                         # Server on :8000
docker compose --profile observability up         # + Prometheus (:9090) & Grafana (:3000)
docker compose --profile triton up                # + NVIDIA Triton (:8001)
```

---

## Architecture & Request Lifecycle

```mermaid
flowchart TD
    C["Client Load Generator<br/>(Closed / Poisson / MMPP)"] -->|"POST /predict or /predict/batch"| API["FastAPI App (src/dbserve/app.py)<br/>Validation + X-Request-ID"]
    API -->|"Raw image bytes"| PP["Off-Loop Preprocessor Pool<br/>(ProcessPool / ThreadPool -> CHW uint8)"]
    PP -->|"uint8 Tensor (3x224x224)"| Q["Bounded Async Queue<br/>(503 Retry-After / 504 Timeout / Cancel)"]
    Q -->|"QueueState snapshot"| POL{"BatchPolicy"}
    POL -->|"none"| P1["BS = 1"]
    POL -->|"fixed"| P2["Drain up to B, wait max_wait_ms"]
    POL -->|"adaptive"| P3["Queue tiers + Arrival EWMA"]
    POL -->|"slo_aware"| P4["Profiled gpu_ms(b) + Shed 503"]
    P1 & P2 & P3 & P4 -->|"FIFO Batch"| EXEC["Single GPU Worker Thread"]
    EXEC -->|"Pinned H2D + GPU Norm + Autocast"| CUDA["PyTorch Vision Model<br/>(ResNet-18 / ResNet-50 / ViT-B/16)"]
    CUDA -->|"CUDA Event gpu_ms + Top-K"| API
```

1. **Ingestion & Validation**: `/predict` assigns/propagates `X-Request-ID`, validates `Content-Type` (`400`) and payload size (`413`).
2. **Off-Loop Preprocessing**: `Preprocessor` (`src/dbserve/preprocess.py`) decodes, resizes, and center-crops into a compact CHW `uint8` tensor (4x smaller than `float32`) before queueing.
3. **Policy-Driven Scheduling**: `Scheduler` (`src/dbserve/scheduling/engine.py`) tracks arrival rate EWMA, queue ages, and per-request deadlines (`X-Deadline-Ms`), invoking the configured `BatchPolicy`.
4. **GPU Execution**: `ImageModel` (`src/dbserve/models/runner.py`) copies `uint8` tensors into pre-allocated pinned staging memory (`non_blocking=True`), normalizes on GPU, executes with `channels_last` and optional `fp16`/`bf16` autocast, and records isolated kernel time via `torch.cuda.Event`.

---

## Scheduling Policies

- **`none`**: Dispatches every arriving request immediately with batch size 1 (latency baseline).
- **`fixed`**: Greedily drains up to `min(fixed_batch_size, max_batch_size)` queued requests and waits up to `max_wait_ms` for additional arrivals before dispatching partial batches.
- **`adaptive`**: Scales target batch size across queue-depth tiers (`<=2 -> 1`, `<=8 -> 8`, `>8 -> max_batch_size`) augmented with an arrival-rate EWMA so staggered continuous arrivals coalesce instead of collapsing to batch size 1.
- **`slo_aware`**: Uses a profiled linear latency model (`gpu_ms(b) ≈ a + c·b`) with bounded online EWMA residual calibration to batch up to `max_batch_size` without violating `slo_ms` (or `X-Deadline-Ms`), proactively shedding unachievable requests (`503`).

---

## API Reference

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/health` | `GET` | Service status, active batch mode, model name, device, precision |
| `/config` | `GET` | Effective validated configuration (`pydantic-settings`) |
| `/stats` | `GET` | Processed count, batch histogram, queue depth, shed/timeout counts, EWMAs |
| `/metrics` | `GET` | Prometheus text exposition (counters, histograms, `pynvml` GPU gauges) |
| `/predict` | `POST` | Single-image inference (`file` multipart, optional `X-Request-ID`, `X-Deadline-Ms`) |
| `/predict/batch` | `POST` | Explicit client-side batch inference (`files` multipart) |

Example requests (PowerShell / curl):

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/config
curl http://127.0.0.1:8000/stats
curl -X POST -H "X-Deadline-Ms: 80" -F "file=@test_images/synthetic.jpg" http://127.0.0.1:8000/predict
curl -X POST -F "files=@test_images/synthetic.jpg" -F "files=@test_images/synthetic.jpg" http://127.0.0.1:8000/predict/batch
```

---

## Reproducing Benchmarks

1. **Profile GPU latency vs. batch size** (outputs `configs/profiles/<model>.json` used by `slo_aware`):
   ```powershell
   .\.venv\Scripts\python benchmarks/profile_model.py --models resnet18 resnet50 vit_b_16 --max-batch 32
   ```
2. **Run quick (~3.5 min) or full benchmark sweep**:
   ```powershell
   .\scripts\bench_quick.ps1
   .\scripts\bench_full.ps1
   ```
3. **Run ONNX Runtime GPU baseline** (or Triton via `docker compose --profile triton up`):
   ```powershell
   .\scripts\bench_triton_ort.ps1
   ```
4. **Analyze pooled percentiles, goodput, GPU telemetry, and regenerate figures**:
   ```powershell
   .\.venv\Scripts\python benchmarks/analyze.py --results-dir results/<timestamp> --slo-ms 80
   ```

---

## Benchmark Results

### 1. Isolated GPU Kernel Profiles (`benchmarks/profile_model.py`, RTX 4060 Laptop GPU)

| Model (Precision) | `bs=1` GPU ms (img/s) | `bs=16` GPU ms (img/s) | `bs=32` GPU ms (img/s) | Peak VRAM @ `bs=32` | Linear Fit (`a + c·b`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `resnet18` (`fp32`) | 6.02 ms (166.2) | 8.04 ms (1989.3) | 16.49 ms (1940.7) | 269.1 MiB | `4.306 + 0.3322·b` |
| `resnet50` (`fp16`) | 15.28 ms (65.5) | 14.62 ms (1094.5) | 24.64 ms (1298.7) | 288.4 MiB | `13.167 + 0.2645·b` |
| `vit_b_16` (`fp16`) | 17.11 ms (58.4) | 36.34 ms (440.3) | 72.67 ms (440.4) | 524.8 MiB | `11.435 + 1.8244·b` |

### 2. End-to-End `resnet50` (`fp16`) Comparison vs. ONNX Runtime GPU (`CUDAExecutionProvider`)

Measured on RTX 4060 Laptop GPU (note: recorded during a low-power ~4.6–5.8 W GPU boost state; `slo_ms = 80.0 ms`):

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

See [docs/REPORT.md](docs/REPORT.md) for all 6 diagnostic plots (`docs/assets/`) and detailed analysis.

---

## Limitations & Future Work

- **Single-GPU, single-process server**: Uses `ThreadPoolExecutor(max_workers=1)` for serialized CUDA access; no multi-GPU or multi-stream scheduling.
- **Laptop GPU Boost & Power Limits**: Short benchmark bursts on a laptop can stay at low P8/P5 SM clocks (210–870 MHz, ~5 W) unless plugged into AC power in Best Performance mode with sustained load.
- **Triton Container Baseline**: NVIDIA Triton (`docker compose --profile triton up`) requires Docker + NVIDIA Container Toolkit on Linux/WSL2; because Docker is not installed on the test Windows host, our empirical baseline uses ONNX Runtime GPU (`CUDAExecutionProvider`) inside an identical FastAPI dynamic batcher.
- **Synthetic Test Payload**: `test_images/synthetic.jpg` is pseudorandom RGB noise used purely for systems benchmarking, not classification accuracy evaluation.

---

## Project Context

Course Project for **Deep Learning with Accelerated Computing (25CS3112E)**, A.Y. 2026–2027.  
**Team 5 (Section 13):** Shreyas P (`2520080001`), Ch Karthikeya (`2520080022`), Sujit V (`2520090085`).  
**Guide:** Mrs. A. Jyothi, Assistant Professor, CSE.
