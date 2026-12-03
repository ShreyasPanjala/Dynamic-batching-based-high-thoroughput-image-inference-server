# Dynamic Batching-Based High-Throughput Image Inference Server (`dbserve`)

**Course:** Deep Learning with Accelerated Computing (25CS3112E), A.Y. 2026–2027  
**Team 5 (Section 13):** Shreyas Panjala (`2520080001`), Ch Karthikeya (`2520080022`), Sujit Vakkalanka (`2520090085`)  
**Faculty Guide:** Mrs. A. Jyothi, Assistant Professor, CSE

---

## Abstract

This report presents `dbserve`, an asynchronous GPU image inference server built with Python 3.11, FastAPI, PyTorch 2.11, and CUDA 12.8 to study throughput–latency trade-offs under dynamic request batching. The server supports three pretrained vision backbones (`resnet18`, `resnet50`, `vit_b_16`) and implements four pluggable scheduling policies (`none`, `fixed`, `adaptive`, and `slo_aware`) over a bounded asynchronous queue with off-event-loop `uint8` preprocessing, pinned host-to-device staging, and on-GPU normalization. Using an open-loop Poisson and closed-loop benchmark harness with pooled percentile aggregation and `pynvml` GPU telemetry on an NVIDIA GeForce RTX 4060 Laptop GPU, we evaluate all four policies alongside an ONNX Runtime GPU (`CUDAExecutionProvider`) dynamic-batching baseline. Under `140 req/s` Poisson load on `resnet50` (FP16), dynamic batching (`adaptive`) increases throughput by **4.36x** (`37.34 RPS` vs. `8.56 RPS` for `none`) and reduces pooled p95 latency by **2.46x** (`2033 ms` vs. `4994 ms`), while `slo_aware` proactively sheds unachievable overload (`503`) to bound served tail latency.

---

## 1. Introduction and Motivation

Interactive deep learning inference services face a fundamental tension between **request latency** and **GPU utilization**. Serving requests sequentially (`batch_size = 1`) minimizes queue delay at low arrival rates but underutilizes GPU tensor cores, causing throughput to saturate at the kernel-launch and memory-bandwidth floor. Conversely, statically waiting for large batches amortizes kernel launches and weights reads across multiple inputs, but penalizes sparse arrivals with long waiting times.

On an RTX 4060 Laptop GPU, isolated `resnet50` (FP16) GPU execution scales from **65.5 img/s** at `batch_size = 1` (`15.28 ms`) to **1,094.5 img/s** at `batch_size = 16` (`14.62 ms`) and **1,298.7 img/s** at `batch_size = 32` (`24.64 ms`). Bridging this 16x–20x compute scaling to an HTTP API requires eliminating CPU preprocessing bottlenecks on the event loop, avoiding scheduler collapse under queue backlogs, and matching batch formation to explicit latency service-level objectives (SLOs).

---

## 2. Related Work

Production and academic ML serving systems address dynamic batching along three dimensions:
- **NVIDIA Triton Inference Server** provides C++/gRPC/HTTP dynamic batching configured via `preferred_batch_size` and `max_queue_delay_microseconds`.
- **TorchServe** and **Clipper** (Crankshaw et al., NSDI 2017) introduced adaptive batching windows and AIMD/heuristic batch sizing for black-box vision models.
- **Clockwork** (Gujarati et al., OSDI 2020) demonstrated that predictable DNN execution times enable proactive admission control and strict SLO enforcement under overload.
- **Orca** (Yu et al., OSDI 2022) and **vLLM** (Kwon et al., SOSP 2023) generalized batching to iteration-level *continuous batching* for autoregressive LLMs, where requests join and leave at token boundaries rather than waiting for full sequence completion.

Our `slo_aware` policy adapts Clockwork-style latency modeling (`gpu_ms(b) ≈ a + c·b`) and proactive shedding to an educational, transparent PyTorch/FastAPI image-serving architecture, evaluated alongside an ONNX Runtime GPU baseline and Triton `config.pbtxt` equivalents.

---

## 3. System Design

`dbserve` separates ingestion, CPU decoding, scheduling, and GPU execution into four decoupled stages:

1. **HTTP Ingestion (`src/dbserve/app.py`)**: FastAPI validates `Content-Type` (`400`), payload size (`413`), propagates `X-Request-ID`, accepts optional `X-Deadline-Ms`, and enforces bounded-queue backpressure (`503 Retry-After`) and per-request timeouts (`504`). An explicit `POST /predict/batch` endpoint supports client-side batch comparison.
2. **Off-Loop Preprocessing (`src/dbserve/preprocess.py`)**: Incoming bytes are decoded, aspect-resized, and center-cropped via Pillow inside a configurable worker pool (`ProcessPoolExecutor` or `ThreadPoolExecutor`) *prior* to queueing. Workers return compact CHW `uint8` tensors (150 KB vs. 600 KB for `float32`), deferring float conversion and ImageNet normalization to the GPU.
3. **Policy-Driven Scheduler (`src/dbserve/scheduling/engine.py`)**: A single background coroutine pops active requests, snapshots `QueueState`, queries the active `BatchPolicy`, handles overload shedding, and dispatches FIFO batches to `ThreadPoolExecutor(max_workers=1)`.
4. **GPU Runner (`src/dbserve/models/runner.py`)**: Pre-allocated pinned CPU staging buffers (`pin_memory=True`) feed `non_blocking=True` H2D copies, on-GPU normalization, `channels_last` memory layout (for CNNs), optional `fp16`/`bf16` autocast, full batch warm-up (`1..max_batch`), and `torch.cuda.Event` kernel timing.

---

## 4. Scheduling Policies

- **`none`**: Immediately dispatches every single request (`batch_size = 1`).
- **`fixed`**: Greedily drains up to `min(fixed_batch_size, max_batch_size)` queued items and waits up to `max_wait_ms` for additional arrivals before dispatching partial batches.
- **`adaptive`**: Maps queue depth to tiered batch targets (`<=2 -> 1`, `<=8 -> 8`, `>8 -> max_batch`) augmented by an arrival-rate EWMA (`ewma_arrival_rps >= 25`) so staggered continuous streams coalesce rather than collapsing to batch size 1.
- **`slo_aware`**: Uses an offline linear regression profile `gpu_ms(b) ≈ a + c·b` (`configs/profiles/<model>.json`) refined online via bounded EWMA residuals. Requests whose `age_ms + predict_gpu_ms(1) + margin > deadline_ms` are proactively shed (`503`). Candidate batches dispatch immediately when full, when current execution reaches slack, or when waiting for `b + 1` would violate the earliest deadline.

---

## 5. Experimental Setup

| Component | Verified Specification |
| :--- | :--- |
| **Host OS & CPU** | Windows 11 (`10.0.26300`), AMD64 Family 25 Model 117, 15.31 GB RAM |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM), Driver `621.24` |
| **Software Stack** | Python `3.11.9`, PyTorch `2.11.0+cu128`, Torchvision `0.26.0+cu128`, CUDA `12.8`, FastAPI `0.165.0`, ONNX Runtime GPU `1.21.1` |
| **Models Profiled** | `resnet18` (`fp32`), `resnet50` (`fp16`), `vit_b_16` (`fp16`) |
| **Workloads** | Closed-loop (`c ∈ {4, 16, 32}`, 120 reqs) & Open-loop Poisson (`λ ∈ {60, 140}` req/s, 5 s, seed 43), after 20 warm-up reqs |
| **Baseline** | ONNX Runtime GPU (`CUDAExecutionProvider`, FP32 ONNX) inside identical FastAPI dynamic batcher (`B=16`, `max_wait=20 ms`) |

---

## 6. Results and Analysis

### 6.1 Isolated GPU Profiles & VRAM Footprint

All three vision architectures fit comfortably within the 8 GB VRAM ceiling at `batch_size = 32`:
- `resnet18` (`fp32`): `269.1 MiB` peak VRAM, `6.02 ms` (`bs=1`, `166.2 img/s`) → `8.04 ms` (`bs=16`, `1,989.3 img/s`).
- `resnet50` (`fp16`): `288.4 MiB` peak VRAM, `15.28 ms` (`bs=1`, `65.5 img/s`) → `14.62 ms` (`bs=16`, `1,094.5 img/s`).
- `vit_b_16` (`fp16`): `524.8 MiB` peak VRAM, `17.11 ms` (`bs=1`, `58.4 img/s`) → `36.34 ms` (`bs=16`, `440.3 img/s`).

### 6.2 Throughput–Latency Trade-off & Figures

| Figure | Description |
| :--- | :--- |
| ![Throughput vs p95](assets/throughput_vs_p95.png) | **Throughput vs. Pooled p95 Latency:** Batched policies (`fixed`, `adaptive`, `slo_aware`, `ort_fixed`) achieve 2x–4.36x higher throughput than `none` while keeping p95 well below `none` under high load. |
| ![Goodput vs Load](assets/goodput_vs_load.png) | **Goodput Under 80 ms SLO:** At `c=4`, `fixed` (`46.8 RPS`) and `adaptive` (`43.8 RPS`) maintain high goodput; under `c=16`, `slo_aware` outperforms `none` by 10x in goodput (`2.38 vs 0.24 RPS`) by packing batches to `15.12`. |
| ![Latency CDF](assets/latency_cdf.png) | **Client Latency CDF:** Demonstrates the severe heavy tail of `none` (approaching 5,000 ms timeout) compared to left-shifted distributions for `adaptive`, `fixed`, and `slo_aware`. |
| ![Batch Size Distribution](assets/batch_size_distribution.png) | **Observed Batch Sizes:** Confirms `none` stays at `1`, `fixed` clusters around `8`, and `adaptive`/`slo_aware` expand dynamically up to `16` under backlog. |
| ![GPU Utilization](assets/gpu_utilization.png) | **GPU Utilization (`pynvml`):** Shows 6.7%–15.3% average SM utilization across policies during the low-power (~4.6–5.8 W) sweep, confirming laptop clock ramping dominates short 5 s runs. |
| ![Latency Breakdown](assets/latency_breakdown.png) | **Stage Latency Breakdown:** Isolates `queue_wait_ms`, `preprocess_ms`, `h2d_ms`, and `gpu_ms` from client traces, proving queuing delay—not GPU compute—drives tail latency under overload. |

---

## 7. Discussion

1. **Client & CPU Bottleneck Finding**: Early `resnet18` runs collapsed from `120.09 RPS` (`c=4`) to `47.82 RPS` (`c=32`). Diagnostics proved two culprits: (a) single-loop `httpx.AsyncClient` Windows IOCP contention starved even `/health` (`85 RPS` vs. `1,117 RPS` with thread-local persistent clients), and (b) per-request float preprocessing added host overhead. Moving to persistent worker clients, `uint8` GPU normalization, and pinned staging eliminated the collapse (`97.47–111.19 RPS` at `c=32`).
2. **Polling Overhead on Windows WDDM**: Spawning `nvidia-smi.exe` every 0.25 s stalled CUDA H2D/kernel launches by `50–150 ms`; switching `monitor_gpu.py` to in-process `pynvml` eliminated WDDM driver stalls.
3. **Adaptive vs. ORT GPU Baseline**: Under identical `60 req/s` Poisson load, `dbserve adaptive` matched `ort_fixed` throughput (`15.95 vs. 16.05 RPS`) while cutting pooled p95 by **2.65x** (`959.4 ms vs. 2,543.5 ms`) because adaptive batching avoided waiting for `B=16` during lighter lulls.

---

## 8. Threats to Validity

- **Laptop Power State**: `run_suite.py --quick` executed while the laptop GPU ran at `4.6–5.8 W` (`210–870 MHz` SM clocks), inflating per-batch latency compared to `profile_model.py` (`1890 MHz` sustained boost).
- **Single-Trial Quick Sweep**: Quick-suite rows represent 1 repeat (`CI = 0.00`); multi-repeat full runs (`--repeats 3`) are required for tight confidence intervals.
- **ORT vs. Triton**: The local baseline ran ONNX Runtime FP32 in Python/FastAPI rather than Triton C++ / TensorRT because Docker is not installed on the test machine.

---

## 9. Conclusion and References

`dbserve` demonstrates a complete, tested, and observable GPU inference server with pluggable batch scheduling policies. Fixing queue-draining, staggered-arrival coalescing, outlier-clamped SLO prediction, and client/preprocessing bottlenecks yielded up to **4.36x** open-loop throughput gains over sequential execution and competitive latency against ONNX Runtime GPU.

**References:**
1. Crankshaw et al., *Clipper: A Low-Latency Online Prediction Serving System*, USENIX NSDI 2017.
2. Gujarati et al., *Serving DNNs like Clockwork: Performance Predictability from the Bottom Up*, USENIX OSDI 2020.
3. Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, USENIX OSDI 2022.
4. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)*, ACM SOSP 2023.
5. NVIDIA Corporation, *Triton Inference Server Dynamic Batching Documentation*.

---

## Appendix: Scheduler Bug-Fix Case Study

During the initial codebase audit, two defects caused `fixed` and `adaptive` modes to degenerate to `batch_size = 1`:

1. **Defect 1 — Queue Backlog Deadline Collapse:** The original worker initialized `deadline = first.enqueued + self.wait` (`20 ms`) and evaluated `if remaining <= 0: break` before draining queued items. Whenever a prior GPU batch took `25 ms`, queued requests aged past `20 ms`, causing the worker to abort collection immediately:
   - **Before (32 concurrent requests, 25 ms infer):** `fixed` produced `{8: 1, 1: 24}` (25 batches); `adaptive` produced `{16: 1, 1: 16}` (17 batches).
   - **After (greedy `queue.get_nowait()` drain before timeout):** `fixed` (`B=4`, 8 reqs) produces `{4: 2}`; `adaptive` (`max_batch=8`, 16 reqs) produces `{8: 2}`.
2. **Defect 2 — Adaptive Staggered-Arrival Collapse:** When requests arrived `2 ms` apart, `queue.qsize()` was `0` upon dequeue, so `_target(1)` returned `1` and dispatched immediately without waiting:
   - **Before (20 staggered requests, 2 ms apart):** `{1: 20}` (20 singleton batches).
   - **After (arrival-rate EWMA check in `AdaptivePolicy`):** Staggered streams elevate `target = 8` and coalesce (`s.batches < 12` for 12 staggered requests, verified in `tests/test_policies.py`).
