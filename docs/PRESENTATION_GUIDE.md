# Presentation & Live Demo Guide (`dbserve`)

> **Course:** Deep Learning with Accelerated Computing (25CS3112E) — Team 5 (Section 13)  
> **Hardware Target:** NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` VRAM), Python `3.11.9`, PyTorch `2.11.0+cu128`

---

## 1. Live Server Demonstration (Executable PowerShell Commands)

### Step A — Start the Server (Terminal 1)
Start `dbserve` with `adaptive` batching, `resnet50`, `fp16`, and `cuda:0` on port `8000`:
```powershell
.\.venv\Scripts\Activate.ps1
$env:BATCH_MODE = "adaptive"
$env:MODEL_NAME = "resnet50"
$env:PRECISION = "fp16"
$env:DEVICE = "cuda:0"
$env:PREPROCESS_WORKERS = "4"
.\.venv\Scripts\python.exe -m uvicorn dbserve.app:app --host 127.0.0.1 --port 8000 --workers 1
```
*(Or using the YAML config: `$env:CONFIG_PATH = "configs/resnet50.yaml"; .\.venv\Scripts\python.exe -m uvicorn dbserve.app:app --host 127.0.0.1 --port 8000 --workers 1`)*

### Step B — Run Live API Demonstrations (Terminal 2)

1. **Health Check (`GET /health` & `GET /config`)**
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Depth 4
Invoke-RestMethod -Uri "http://127.0.0.1:8000/config" | ConvertTo-Json -Depth 4
```

2. **Warm-up (Send 5 Warm-Up Requests to Stabilize CUDA Kernels & Clocks)**
```powershell
1..5 | ForEach-Object {
    curl.exe -s -o NUL -w "Warmup $_ -> HTTP %{http_code} (%{time_total}s)`n" -F "file=@test_images/synthetic.jpg" http://127.0.0.1:8000/predict
}
```

3. **Single-Image Inference (`POST /predict` with `X-Deadline-Ms` & `X-Request-ID`)**
```powershell
curl.exe -s -H "X-Request-ID: demo-single-01" -H "X-Deadline-Ms: 80" -F "file=@test_images/synthetic.jpg" http://127.0.0.1:8000/predict | python -m json.tool
```
*(Point out `class_id`, `label`, `batch_size`, `preprocess_ms`, `queue_ms`, `h2d_ms`, `gpu_batch_ms`, `server_total_ms`.)*

4. **Batch Inference (`POST /predict/batch` with Multiple Images)**
```powershell
curl.exe -s -F "files=@test_images/synthetic.jpg" -F "files=@test_images/synthetic.jpg" -F "files=@test_images/synthetic.jpg" -F "files=@test_images/synthetic.jpg" http://127.0.0.1:8000/predict/batch | python -m json.tool
```

5. **Invalid-Image & Invalid-Header Validation (`HTTP 400` / `413` Handling)**
```powershell
# Invalid MIME / corrupted bytes -> HTTP 400
"not-an-image" | Set-Content -Path "$env:TEMP\bad_input.txt" -Encoding ASCII
curl.exe -i -F "file=@$env:TEMP\bad_input.txt;type=text/plain" http://127.0.0.1:8000/predict

# Invalid X-Deadline-Ms header -> HTTP 400
curl.exe -i -H "X-Deadline-Ms: NaN" -F "file=@test_images/synthetic.jpg" http://127.0.0.1:8000/predict
```

6. **Prometheus Metrics & Runtime Stats (`GET /metrics` & `GET /stats`)**
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/stats" | ConvertTo-Json -Depth 4
(Invoke-WebRequest -Uri "http://127.0.0.1:8000/metrics").Content -split "`n" | Select-String -Pattern "^dbserve_" | Select-Object -First 25
```

---

## 2. Five Best Existing Benchmark Graphs (Exact Locations)

All five primary figures below are generated from the **validated held-out `n=3` comparison (`seed_base=900`, `resnet50` FP16, COCO `val2017`, `slo_ms = 80 ms`)** and **interleaved paired ORT vs. PyTorch parity**:

1. **Goodput vs. Offered Load (Headline Result):**  
   `results/exp_compare_v2_fixed_heldout/figures/goodput_vs_load.png` *(also mirrored at `docs/assets/goodput_vs_load.png`)*  
   *Shows `adaptive` (`45.32 req/s` @ 60 RPS) and `fixed` (`41.58 req/s`) outperforming `goodput_v1` and `goodput_v2`.*
2. **Throughput vs. Pooled p95 Latency (Pareto Trade-off):**  
   `results/exp_compare_v2_fixed_heldout/figures/throughput_vs_p95.png` *(also at `docs/assets/throughput_vs_p95.png`)*  
   *Shows total successful predictions/s vs. tail latency across 30/60/100 RPS.*
3. **Stage Latency Breakdown (`preprocess`, `queue`, `h2d`, `gpu`):**  
   `results/exp_compare_v2_fixed_heldout/figures/latency_breakdown.png` *(also at `docs/assets/latency_breakdown.png`)*  
   *Stratified by arrival rate, proving queue wait vs. GPU kernel time across policies.*
4. **Observed Batch Size Distribution:**  
   `results/exp_compare_v2_fixed_heldout/figures/batch_size_distribution.png` *(also at `docs/assets/batch_size_distribution.png`)*  
   *Shows `adaptive`/`fixed` scaling to `bs=3.3–8.8` while `goodput_v1`/`v2` collapsed to `bs=1.00–1.02`.*
5. **Interleaved Paired PyTorch vs. ONNX Runtime CUDA EP Parity:**  
   `results/exp_compare_v2_fixed_heldout/figures/runtime_parity_ort_vs_pytorch.png`  
   *Shows compute-only vs. full-batch latency at `2640 MHz` (`bs=1, 4, 8, 16`) with `1.0000` Top-1 agreement.*

---

## 3. Concise 10-Minute Presentation Script

- **0:00–1:30 | Problem & Motivation:**  
  Interactive vision inference faces a fundamental tension: serving `batch_size = 1` minimizes idle wait but underutilizes GPU tensor cores, whereas large static batches hurt sparse-traffic latency. We built **`dbserve`**, an asynchronous FastAPI + PyTorch/CUDA server to study dynamic batching policies under realistic open-loop traffic and strict 80 ms SLOs.
- **1:30–3:30 | System Architecture:**  
  Walk through the 4 decoupled stages: (1) FastAPI ingestion with `X-Deadline-Ms` validation and bounded admission control; (2) off-event-loop `ProcessPool`/`ThreadPool` `uint8` preprocessing (4x smaller IPC payloads, normalizing on GPU); (3) pluggable async batch scheduler (`none`, `fixed`, `adaptive`, `slo_aware`, `goodput_aware`); (4) single-worker CUDA runner with pinned H2D buffers, `channels_last` FP16 autocast, and `torch.cuda.Event` timing.
- **3:30–5:00 | Five Scheduling Policies & Experimental Rigor:**  
  Briefly contrast the 5 policies, our three datasets (COCO `val2017`, ImageNet-V2, Robustness corpus), and our post-audit remediation (fixing open-loop pacing lag, drain-time RPS dilution, active-window `pynvml` slicing, and `78/78` local unit/regression tests).
- **5:00–7:30 | Live Server Demo:**  
  Run Terminal 1 (`adaptive`, `resnet50`, `fp16`, `cuda:0`) and Terminal 2 (`/health`, warm-up, `/predict`, `/predict/batch`, invalid input `400`, `/metrics`).
- **7:30–9:00 | Key Results & Honest Negative Finding:**  
  Present the held-out 36-run comparison (`goodput_vs_load.png`, `batch_size_distribution.png`, `runtime_parity_ort_vs_pytorch.png`): `adaptive` and `fixed` achieved **3.8×–4.5× higher goodput** than `goodput_aware` variants at 60–100 RPS because conservative `bs=1` shedding (`64%–97%` in `v2`) prevented batch formation and coincided with GPU SM clock downclocking (`210–420 MHz` vs. `788–900 MHz`).
- **9:00–10:00 | Limitations & Future Scope:**  
  Note single-GPU serialization, incomplete 75-run matrix, unverified Docker/Triton baseline, and partial ImageNet-V2 accuracy scope (`500/10,000` on `resnet18`), then open for Q&A.

---

## 4. Simple Explanation of the Five Scheduling Policies

1. **`none` (Baseline Sequential):** Processes every request immediately as `batch_size = 1`. Lowest latency when idle, saturates earliest under load.
2. **`fixed` (Static Window Batching):** Drains up to `fixed_batch_size` (e.g., `8`) items and waits up to `max_wait_ms` (`20 ms`) for stragglers before dispatching. High throughput, but incurs wait delay on sparse traffic.
3. **`adaptive` (Queue-Depth + Arrival-Rate Coalescing):** Scales target batch size with queue depth (`<=2 -> 1`, `<=8 -> 8`, `>8 -> max_batch_size`) and uses arrival-rate EWMA so steady streams coalesce into batches without starving.
4. **`slo_aware` (Offline Linear Profile + Shedding):** Uses a profiled `gpu_ms(b) ≈ a + c·b` model plus online EWMA residuals; dispatches before `b+1` would breach `min_slack` and sheds impossible requests (`HTTP 503`).
5. **`goodput_aware` (`v1`/`v2` End-to-End Admission + EDF):** Extends `slo_aware` with `AdmissionController`, end-to-end overhead estimation (`preprocess + queue + gpu + response_overhead`), optional Earliest Deadline First (`use_edf`), and recovery probes.

---

## 5. Dataset Selection & Justification

| Dataset | Size | Purpose in `dbserve` | Justification |
| :--- | ---: | :--- | :--- |
| **COCO 2017 `val2017`** | 5,000 images | End-to-end serving throughput, latency, & preprocessing benchmarks | Diverse real-world resolutions and aspect ratios exercise JPEG decoding, resizing, and IPC overhead realistically (unlike fixed synthetic JPEGs). Never used for ImageNet accuracy. |
| **ImageNet-V2 (Matched Frequency)** | 10,000 images (500-image `resnet18` subset evaluated) | Classification accuracy, FP32/FP16 parity, & sequential-vs-batched parity | Standard 1,000-class ImageNet out-of-distribution test set with numeric class IDs matching `torchvision` labels. |
| **Custom Robustness Corpus** | 15 images (`10` valid, `4` corrupted, `1` rejected) | Input validation & edge-case safety | Deterministic (`seed=2026`) test suite covering EXIF rotation, RGBA/alpha, truncated JPEGs, and pixel-bomb rejection (`15/15` passed). |

---

## 6. Research Findings, Limitations & Future Scope

- **Findings:**
  - `adaptive` (`45.32 req/s` goodput @ 60 RPS; `38.19 req/s` @ 100 RPS) and `fixed` (`41.58` / `33.12 req/s`) outperform `goodput_v1` and `goodput_v2` under medium-to-high load with `80 ms` SLO.
  - `goodput_v2` suffered `64.2%–96.9%` shedding; GPU clock starvation (`210–420 MHz`) is an evidence-supported explanation (not conclusively established causation).
  - Interleaved paired ORT CUDA EP is `2.2×–2.7×` faster in compute-only latency at `bs=1–4`, while PyTorch FP32 full-batch with pinned H2D is competitive at `bs=16` (`32.11 ms` vs. `34.14 ms`).
- **Limitations:** Incomplete 75-run matrix (`results/exp_full_matrix_frozen/` has partial `none` `r=1` trials only); Triton unverified (`docker` absent); remote CI unverified; accuracy evaluated on `500/10,000` ImageNet-V2 images (`resnet18` only); laptop dynamic clock governor (`210–2640 MHz`).
- **Future Scope:** Complete the 75-run matrix on AC power; run clock-locked controlled ablations to test causality; evaluate `n=10,000` ImageNet-V2 across `resnet18`/`resnet50`/`vit_b_16`; benchmark NVIDIA Triton via Docker/WSL2; support multi-GPU / CUDA stream concurrency.

---

## 7. Ten Likely Professor Questions & Concise Answers

1. **Why did `adaptive` beat your proposed `goodput_aware` policy?**  
   Under a tight `80 ms` SLO, `goodput_aware` estimated single-request (`bs=1`) completion near the deadline and shed `52%–97%` of requests before batches could form, starving batch coalescing and coinciding with GPU downclocking (`210–420 MHz`). `adaptive` coalesced `3–9` requests, keeping clocks higher (`788–900 MHz`) and achieving `3.8×–4.5×` higher goodput.
2. **Is GPU clock starvation proven as the cause of `goodput_v2`'s collapse?**  
   No — it is an **evidence-supported explanation**, not conclusively established causation, because we did not run clock-locked controlled trials on this laptop GPU.
3. **What is the difference between throughput and goodput (deadline compliance)?**  
   Throughput counts all successful `HTTP 200` predictions per second regardless of latency. Goodput counts only successful predictions completing within `latency_ms <= 80 ms` (divided by total offered duration), and deadline compliance divides by all offered requests.
4. **Why use open-loop Poisson arrivals instead of closed-loop concurrency?**  
   Closed-loop workers wait for responses before sending the next request, which masks queue explosion ("coordinated omission"). Open-loop Poisson arrivals decouple request generation from server latency, exposing real queueing and overload behavior.
5. **Why not average per-trial p95 latencies across repeats?**  
   Percentiles are non-linear order statistics. Averaging `p95` across trials with different sample counts or tail shapes is mathematically invalid; we pool raw per-request latencies first and compute Student-$t$ 95% CIs on trial-level throughput/goodput.
6. **Why return `uint8` tensors from preprocessing and normalize on GPU?**  
   `uint8` CHW tensors (`150 KB`) are 4× smaller than `float32` (`600 KB`), cutting IPC serialization overhead, while float casting and ImageNet mean/std normalization run as fast fused vector ops on the GPU.
7. **How did you ensure ImageNet-V2 class IDs didn't get scrambled?**  
   `torchvision` uses numeric ImageNet class indices (`0..999`), whereas alphabetical folder sorting orders `"10"` before `"2"`. We explicitly parse `int(dir_name)` and verify mappings in `data/manifests/imagenetv2.json`.
8. **Why wasn't COCO `val2017` used for classification accuracy?**  
   COCO is an object-detection dataset with 80 categories, not 1,000-class ImageNet labels. We use COCO strictly for realistic variable-resolution serving workloads and ImageNet-V2 for classification accuracy.
9. **How does `slo_aware` compare to NVIDIA Triton dynamic batching?**  
   Triton batches using `preferred_batch_size` and `max_queue_delay_microseconds` without per-request deadline shedding; `slo_aware` models `gpu_ms(b) ≈ a + c·b` to dispatch before `b+1` breaches slack and sheds unachievable requests (`503`). Triton benchmarking remains unverified here because Docker is not installed.
10. **What happens if a client sends a malformed image, pixel bomb, or `NaN` deadline?**  
    Invalid MIME/corrupted images return `HTTP 400`, oversized uploads or >40 MP pixel bombs return `HTTP 413` before queueing, and non-finite or `<=0` `X-Deadline-Ms` headers return `HTTP 400` without poisoning scheduler state.
