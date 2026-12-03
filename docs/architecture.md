# System Architecture & Request Lifecycle

This document describes the architectural design, concurrency model, and execution flow of the **Dynamic Batching-Based High-Throughput Image Inference Server**.

## 1. High-Level Architecture Overview

The system is designed as an asynchronous, single-worker GPU inference server that bridges an asynchronous HTTP front-end (FastAPI / ASGI) with a synchronous, batched deep learning forward pass (PyTorch / CUDA).

```mermaid
flowchart TD
    subgraph ClientLayer["Client Layer (HTTP / Multi-Client)"]
        Client1["Client Worker 1"]
        Client2["Client Worker 2"]
        ClientN["Client Worker N"]
    end

    subgraph FastAPILayer["FastAPI / ASGI Server (Uvicorn Worker)"]
        EP["POST /predict"]
        PP["Async CPU Preprocessing<br/>(asyncio.to_thread / Pillow)"]
        Q["Async Request Queue<br/>(asyncio.Queue, max=512)"]
    end

    subgraph BatchScheduler["Batch Scheduler Engine (src/scheduler.py)"]
        Worker["Background Batch Worker (_worker)"]
        Policy{"Policy Selection"}
        PolNone["None (BS=1)"]
        PolFixed["Fixed (BS=fixed_size)"]
        PolAdaptive["Adaptive (Queue Pressure Heuristic)"]
    end

    subgraph GPUBackend["Execution Backend (src/model.py)"]
        Executor["Single-Thread Executor<br/>(ThreadPoolExecutor)"]
        CUDAStack["Tensor Stacking & PCIe Transfer<br/>(CPU -> GPU VRAM)"]
        Kernel["ResNet-18 Forward Pass<br/>(torch.cuda.Event Timed)"]
        D2H["Result Transfer & Argmax<br/>(GPU -> CPU)"]
    end

    Client1 -->|Multipart Image| EP
    Client2 -->|Multipart Image| EP
    ClientN -->|Multipart Image| EP
    EP --> PP
    PP -->|Preprocessed Tensor| Q
    Q --> Worker
    Worker --> Policy
    Policy --> PolNone
    Policy --> PolFixed
    Policy --> PolAdaptive
    PolNone --> Executor
    PolFixed --> Executor
    PolAdaptive --> Executor
    Executor --> CUDAStack
    CUDAStack --> Kernel
    Kernel --> D2H
    D2H -->|Predictions + Timings| Worker
    Worker -->|Resolve Futures| EP
    EP -->|JSON Response| Client1
    EP -->|JSON Response| Client2
    EP -->|JSON Response| ClientN
```

---

## 2. Request Lifecycle & Concurrency Pipeline

1. **HTTP Ingestion**:
   - Incoming image requests are received by the `/predict` FastAPI endpoint.
   - Content length is verified against the configurable size limit (default 10 MB). Oversized payloads immediately return `413 Payload Too Large`.

2. **Asynchronous Preprocessing**:
   - Image decompression (Pillow) and canonical ResNet transformations (resize to 256, center-crop to 224, float normalization) are executed via `asyncio.to_thread` in Python's thread pool.
   - This prevents blocking the main asyncio event loop during CPU-intensive image decoding.
   - If an uploaded file cannot be parsed as a valid image, a `400 Bad Request` is returned.

3. **Queue Ingestion**:
   - A preprocessed tensor is packaged with an `asyncio.Future` and a high-resolution timestamp (`time.perf_counter()`).
   - The request is placed into `asyncio.Queue` via `put_nowait()`.
   - If the queue is at capacity (`max_queue=512`), `asyncio.QueueFull` is caught and returned as `503 Service Unavailable`.

4. **Batch Formation**:
   - The dedicated scheduler worker (`_worker`) dequeues the first waiting request.
   - Based on the configured policy (`none`, `fixed`, `adaptive`), a target batch size is computed.
   - The worker greedily drains all already-available requests from the queue up to `target`.
   - If the batch has not yet reached `target` and the policy is `fixed` or `adaptive`, the worker waits up to `max_wait_ms` for new arrivals before timing out.

5. **GPU Inference**:
   - The gathered batch of tensors is dispatched to `ThreadPoolExecutor(max_workers=1)`. A single execution thread ensures serialized access to the CUDA device without race conditions or CUDA context thrashing.
   - Tensors are stacked into a 4D batch tensor `(B, 3, 224, 224)` and transferred to `cuda:0`.
   - Forward pass timing is measured on device using `torch.cuda.Event(enable_timing=True)`.
   - Classification labels are computed via `.argmax(dim=1).cpu().tolist()`.

6. **Response Dispatch**:
   - Futures are resolved with predictions, observed batch size, queue latency (`queue_ms`), GPU kernel latency (`gpu_batch_ms`), and server wall-clock batch time (`server_batch_ms`).
   - The HTTP response is returned to the awaiting client coroutine.

---

## 3. Threading and Device Synchronization

| Operation | Execution Context | Mechanism |
| :--- | :--- | :--- |
| Event Loop & Queue Management | Main Thread | `asyncio` event loop |
| Image Decoding & Transforms | Default Async Thread Pool | `asyncio.to_thread` |
| GPU Stacking & Inference | Inference Worker Thread | `ThreadPoolExecutor(max_workers=1)` |
| GPU Kernel Timing | NVIDIA CUDA Hardware | `torch.cuda.Event` & `torch.cuda.synchronize()` |

---

## 4. Scheduling Policies & `slo_aware` Design

All schedulers implement `BatchPolicy` (`src/dbserve/scheduling/base.py`) over `QueueState(queue_len, oldest_age_ms, earliest_deadline_ms, ewma_arrival_rps)`:

1. **`none`**: Dispatches every arriving request immediately with batch size 1.
2. **`fixed`**: Greedily drains up to `min(fixed_size, max_batch)` already-queued requests (preventing backlog collapse) and waits up to `max_wait_ms` before dispatching a partial batch.
3. **`adaptive`**: Scales target batch size by queue depth (`<=2 -> 1`, `<=8 -> 8`, `>8 -> max_batch`), augmented by an arrival-rate EWMA (`ewma_arrival_rps >= 25`) so staggered streams coalesce instead of collapsing to batch size 1.
4. **`slo_aware`**: Models GPU batch latency as $\hat{t}_{\text{gpu}}(b) = a + c \cdot b + \epsilon_{\text{ewma}}$ calibrated from offline profiling (`configs/profiles/<model>.json`) and refined online.

### `slo_aware` Dispatch & Load-Shedding Pseudocode

```text
function should_dispatch(state, now):
  for each queued request i with age a_i and deadline D_i (default slo_ms):
    if a_i + predict_gpu_ms(1) + safety_margin > D_i:
      mark i for load shedding (HTTP 503 Retry-After)

  b = min(len(viable_requests), max_batch)
  min_slack = min(D_i - a_i for i in viable_requests[:b])

  if b >= max_batch:
    return DISPATCH(b, reason="slo_max_batch")
  if predict_gpu_ms(b) + safety_margin >= min_slack:
    return DISPATCH(b, reason="slo_deadline_imminent")
  if predict_gpu_ms(b + 1) + safety_margin > min_slack:
    return DISPATCH(b, reason="slo_next_would_violate")

  headroom = min_slack - (predict_gpu_ms(b + 1) + safety_margin)
  return WAIT(timeout_ms=headroom)
```

### `slo_aware` Timing Budget Diagram

```text
Arrival t0                      Dispatch t_d                    SLO Deadline (t0 + slo_ms)
|--------- oldest_age_ms --------|--- predict_gpu_ms(b) ---|margin|
                                 |<------- slack_ms ------->|
                                 ^
                   Wait while slack_ms > predict_gpu_ms(b+1) + margin
                   Shed if oldest_age_ms + predict_gpu_ms(1) + margin > D_i
```

