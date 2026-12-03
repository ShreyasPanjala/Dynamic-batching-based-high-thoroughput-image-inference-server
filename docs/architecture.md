# System Architecture & Request Lifecycle

This document describes the architectural design, concurrency model, and execution pipeline of `dbserve` (**Dynamic Batching-Based High-Throughput Image Inference Server**).

## 1. High-Level Architecture Overview

```mermaid
flowchart TD
    subgraph ClientLayer["Client Layer"]
        C1["HTTP Client / LoadGen<br/>(Closed, Poisson, MMPP)"]
    end

    subgraph FastAPILayer["FastAPI / ASGI Server (src/dbserve/app.py)"]
        EP["POST /predict | /predict/batch"]
        OBS["Prometheus /metrics & JSON Logs<br/>(X-Request-ID)"]
        PP["Off-Loop Preprocessor Pool<br/>(src/dbserve/preprocess.py -> CHW uint8)"]
        Q["Bounded Async Queue<br/>(503 Retry-After / 504 Timeout / Cancel)"]
    end

    subgraph SchedulerEngine["Policy-Driven Scheduler (src/dbserve/scheduling/)"]
        Worker["Worker Loop & Arrival EWMA"]
        PolNone["NonePolicy (BS=1)"]
        PolFixed["FixedPolicy (Greedy Drain + Wait)"]
        PolAdaptive["AdaptivePolicy (Queue Tiers + EWMA)"]
        PolSLO["SLOAwarePolicy (a + c*b + Shed 503)"]
    end

    subgraph GPUBackend["Execution Backend (src/dbserve/models/runner.py)"]
        Exec["Single-Thread Executor"]
        Pin["Pinned Staging Buffer + Non-Blocking H2D"]
        Norm["On-GPU Float Conversion & Normalization"]
        Model["ResNet-18 / ResNet-50 / ViT-B/16<br/>(channels_last, fp16/bf16, CUDA Events)"]
    end

    C1 --> EP
    EP --> PP
    PP --> Q
    Q --> Worker
    Worker --> PolNone & PolFixed & PolAdaptive & PolSLO
    PolNone & PolFixed & PolAdaptive & PolSLO --> Exec
    Exec --> Pin --> Norm --> Model
    Model -->|"Top-K + Stage Timings"| Worker --> EP --> C1
    EP -.-> OBS
```

## 2. Package Layout

- `src/dbserve/config.py`: `pydantic-settings` configuration supporting defaults -> YAML (`CONFIG_PATH`) -> environment variables, exposed via `GET /config`.
- `src/dbserve/preprocess.py`: Top-level Pillow decode + aspect-preserving resize + center-crop running in `ProcessPoolExecutor` (or `ThreadPoolExecutor` when `preprocess_workers=0`) before queueing, returning compact CHW `uint8` tensors.
- `src/dbserve/models/registry.py`: Model registry for `resnet18`, `resnet50`, and `vit_b_16` with bundled `imagenet_classes.json`.
- `src/dbserve/models/runner.py`: Pre-allocated pinned CPU staging buffers, `non_blocking=True` H2D copy, GPU-side normalization, `channels_last`, `fp16`/`bf16` autocast, full batch warm-up (`1..max_batch`), and `torch.cuda.Event` kernel timing.
- `src/dbserve/scheduling/`: Pluggable `BatchPolicy` protocol (`base.py`) with `none.py`, `fixed.py`, `adaptive.py`, `slo_aware.py`, and `engine.py`.
- `src/dbserve/metrics.py` & `src/dbserve/logging.py`: Prometheus exposition (`/metrics`), optional `pynvml` GPU telemetry gauges, and structured JSON logging.

## 3. `slo_aware` Scheduling Pseudocode & Timing Budget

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

```text
Arrival t0                      Dispatch t_d                    SLO Deadline (t0 + slo_ms)
|--------- oldest_age_ms --------|--- predict_gpu_ms(b) ---|margin|
                                 |<------- slack_ms ------->|
```
