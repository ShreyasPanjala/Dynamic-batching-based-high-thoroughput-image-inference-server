# Interview & Defense Cheat Sheet (`dbserve`)

## 1. 30-Second Elevator Pitch
> "I built `dbserve`, an asynchronous GPU image inference server in FastAPI and PyTorch with four pluggable batching policies—including an SLO-aware policy driven by offline CUDA-event latency profiling and online EWMA residual calibration. I diagnosed and fixed two batching-collapse bugs, eliminated an `httpx` client/preprocessing bottleneck that caused 60% throughput collapse at concurrency 32, added Prometheus/Grafana observability, and benchmarked open-loop Poisson traffic against an ONNX Runtime GPU baseline."

## 2. Key Technical Stories & Bugs Caught
1. **Queue Backlog Deadline Collapse (`scheduler.py`)**: Under load (>20 ms prior batch), queued items had `now - enqueued > max_wait_ms`, so checking the deadline *before* `queue.get_nowait()` broke out with `batch_size = 1` (`{8: 1, 1: 24}`). **Fix:** Greedily drain ready items first, then wait up to `max_wait_ms` only if `len(batch) < target`.
2. **Adaptive Staggered-Arrival Collapse**: Evaluating `qsize()` alone returned `0` for spaced requests (e.g., every 2 ms), causing immediate singleton dispatch (`{1: 20}`). **Fix:** Track arrival-rate EWMA (`ewma_arrival_rps`) with idle decay so active streams coalesce up to `max_wait_ms`.
3. **SLOAwarePolicy Outlier Lockout**: A cold-start `159 ms` GPU spike corrupted `residual_ewma_ms` above `slo_ms = 50 ms`, causing `predict_gpu_ms(1) > slo_ms` and permanently shedding 100% of requests (preventing `observe()` from ever recovering). **Fix:** Ignore `> 3x` baseline outliers and clamp online residuals.
4. **Windows `httpx.AsyncClient` & `nvidia-smi.exe` Stalls**: Single-loop `httpx.AsyncClient` starved even `GET /health` at `c=32` (`85 RPS` vs `1,117 RPS` with persistent thread-local `httpx.Client`s). Spawning `nvidia-smi.exe` every `0.25 s` caused WDDM locks adding `50–150 ms` to CUDA launches; switching to in-process `pynvml` eliminated the stall.

## 3. Likely Systems Interview Questions & Crisp Answers
- **Why pooled percentiles instead of averaging per-trial p95?** Percentiles are non-linear order statistics; averaging `[p95(trial_1), p95(trial_2)]` has no valid probabilistic interpretation when trial sample counts or tail shapes differ. Always pool raw samples first.
- **Why open-loop Poisson vs. closed-loop concurrency?** Closed-loop (`N` workers waiting for responses) couples arrival rate to service latency—a slow server slows down incoming requests and hides queue explosion ("coordinated omission"). Open-loop arrivals test real queuing and overload shedding.
- **Why return `uint8` tensors from preprocessing and normalize on GPU?** Reduces cross-process IPC payload by 4x (`uint8` vs `float32`) and fuses float casting + `(x/255 - mean)/std` into fast GPU vector ops alongside pinned memory `non_blocking=True` H2D copies.
- **How does `slo_aware` differ from Triton dynamic batching?** Triton optimizes throughput via `preferred_batch_size` and `max_queue_delay_microseconds` without per-request deadline shedding; `slo_aware` uses a fitted `a + c·b` latency model to hold only while `b + 1` fits within `min_slack` and sheds impossible requests (`503`) early.
