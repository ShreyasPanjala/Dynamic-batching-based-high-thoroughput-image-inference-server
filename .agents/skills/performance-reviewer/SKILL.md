---
name: performance-reviewer
description: Specializes in GPU profiling, CPU bottlenecks, latency breakdown, batching efficiency, memory utilization, and workload generation for dbserve.
---

# Performance Reviewer Skill (`dbserve`)

Use this skill when profiling `dbserve`, reviewing benchmark suites, investigating latency spikes or throughput regressions, or inspecting workload generators.

## Review Checklist

1. **GPU Profiling & Timing Accuracy**
   - Ensure warm-up iterations precede measured windows (CUDA context init, cuDNN autotune, allocator warmup).
   - Verify `torch.cuda.synchronize()` or CUDA events bracket GPU inference timing.
   - Check `nvidia-ml-py` / NVML sampling captures GPU utilization, VRAM used/total, power draw, temperature, and clocks; note laptop thermal throttling on RTX 4060 Laptop GPU (8 GiB VRAM).

2. **CPU & Host-to-Device Bottlenecks**
   - Profile request parsing, multipart decoding, Pillow decode/resize, tensor conversion, and batch collation (`torch.stack`) as separate phases from GPU forward pass.
   - Verify preprocessing is bounded (semaphore/executor or max pixels/bytes) so bursts do not starve the asyncio event loop.
   - Check pinned memory / non-blocking H2D transfers only when justified and measured.

3. **Latency Breakdown & Tail Behavior**
   - Separate end-to-end client latency into: network/HTTP overhead, admission/queue wait, preprocessing time, batch wait time, GPU inference time, and response serialization.
   - Report p50, p90, p95, p99, max, throughput (req/s), error/rejection rate, and SLO goodput (fraction completing within SLO budget).

4. **Batching Efficiency & Memory Safety**
   - Inspect effective batch size distribution (`min`, `mean`, `median`, `p95`, `max`) alongside queue depth and max-wait timeouts.
   - Confirm bounded queue depth and admission control protect VRAM and RAM under overload, with clean recovery after bursts subside.

5. **Workload Generation Accuracy**
   - For open-loop (Poisson/constant-rate) loadgen, compare **scheduled** vs. **actual** arrival timestamps to quantify pacing lag / coordinated omission.
   - Ensure multi-image (`--image-dir`) benchmarks log image dimensions, file size, MIME type, and deterministic sampling seed.
