// dbserve — Verified project data sourced directly from the merged repository:
//   - configs/profiles/{resnet18,resnet50,vit_b_16}.json (updated 2026-12-20)
//   - docs/FINAL_RESEARCH_REPORT.md (held-out 36-run comparison, seed_base=900)
//   - docs/GOODPUT_V2_EVALUATION.md & docs/DATASET_CARD.md
//   - results/runtime_parity_resnet50_fp32_paired.{json,csv} (cited in docs/FINAL_RESEARCH_REPORT.md)

export const POLICY_META = {
  none: {
    id: "none",
    label: "none",
    title: "Sequential (BS = 1)",
    color: "#8B9B91",
    summary: "Dispatches each request immediately as a singleton batch. Lowest idle latency; saturates earliest under load.",
  },
  fixed: {
    id: "fixed",
    label: "fixed",
    title: "Fixed Dynamic",
    color: "#E07A5F",
    summary: "Greedily drains up to min(fixed_batch_size, max_batch_size) items and waits up to max_wait_ms for remaining slots.",
  },
  adaptive: {
    id: "adaptive",
    label: "adaptive",
    title: "Adaptive EWMA",
    color: "#4ADE80",
    summary: "Maps queue depth to tiered batch targets (<=2 → 1, <=8 → 8, >8 → max) with arrival-rate EWMA coalescing.",
  },
  slo_aware: {
    id: "slo_aware",
    label: "slo_aware",
    title: "SLO-Aware + Shed",
    color: "#D4B16A",
    summary: "Uses profiled gpu_ms(b) ≈ a + c·b with bounded EWMA residuals and proactively sheds unachievable requests (HTTP 503).",
  },
  goodput_v1: {
    id: "goodput_v1",
    label: "goodput_v1",
    title: "Goodput-Aware v1",
    color: "#D4B16A",
    summary: "Extends slo_aware with end-to-end completion estimates (response_overhead_ms=2.0), optional EDF, and AdmissionController.",
  },
  goodput_v2: {
    id: "goodput_v2",
    label: "goodput_v2",
    title: "Goodput-Aware v2",
    color: "#C5DDD0",
    summary: "Calibrated response_overhead_ms=6.7 ms + uncertainty_z=0.5 + recovery probes (honest negative result: over-conservative shedding).",
  },
};

export const MODEL_PROFILES = {
  resnet18: {
    id: "resnet18",
    name: "ResNet-18",
    model_name: "resnet18",
    device: "cuda:0",
    precision: "fp32",
    sm_clock_mhz_median: 2640.0,
    power_draw_w_mean: 35.16,
    linear_fit: { intercept_ms: 5.9364, slope_ms: 0.2611 },
    measurements: [
      { batch_size: 1, mean_gpu_ms: 7.971, std_gpu_ms: 1.718, mean_server_batch_ms: 11.922, gpu_throughput_sps: 125.4 },
      { batch_size: 2, mean_gpu_ms: 8.32, std_gpu_ms: 0.721, mean_server_batch_ms: 9.509, gpu_throughput_sps: 240.4 },
      { batch_size: 4, mean_gpu_ms: 7.129, std_gpu_ms: 1.023, mean_server_batch_ms: 8.394, gpu_throughput_sps: 561.1 },
      { batch_size: 8, mean_gpu_ms: 6.241, std_gpu_ms: 1.195, mean_server_batch_ms: 7.631, gpu_throughput_sps: 1281.8 },
      { batch_size: 12, mean_gpu_ms: 7.214, std_gpu_ms: 1.042, mean_server_batch_ms: 9.09, gpu_throughput_sps: 1663.4 },
      { batch_size: 16, mean_gpu_ms: 8.043, std_gpu_ms: 0.473, mean_server_batch_ms: 10.109, gpu_throughput_sps: 1989.3 },
      { batch_size: 24, mean_gpu_ms: 11.964, std_gpu_ms: 0.061, mean_server_batch_ms: 15.066, gpu_throughput_sps: 2006.0 },
      { batch_size: 32, mean_gpu_ms: 16.457, std_gpu_ms: 0.056, mean_server_batch_ms: 20.61, gpu_throughput_sps: 1944.5 },
    ],
  },
  resnet50: {
    id: "resnet50",
    name: "ResNet-50",
    model_name: "resnet50",
    device: "cuda:0",
    precision: "fp16",
    sm_clock_mhz_median: 1342.5,
    power_draw_w_mean: 21.47,
    linear_fit: { intercept_ms: 25.4096, slope_ms: 0.01 },
    measurements: [
      { batch_size: 1, mean_gpu_ms: 24.342, std_gpu_ms: 5.269, mean_server_batch_ms: 26.268, gpu_throughput_sps: 41.1 },
      { batch_size: 2, mean_gpu_ms: 28.12, std_gpu_ms: 13.291, mean_server_batch_ms: 57.37, gpu_throughput_sps: 71.1 },
      { batch_size: 4, mean_gpu_ms: 24.246, std_gpu_ms: 4.635, mean_server_batch_ms: 49.5, gpu_throughput_sps: 165.0 },
      { batch_size: 8, mean_gpu_ms: 19.324, std_gpu_ms: 4.235, mean_server_batch_ms: 26.073, gpu_throughput_sps: 414.0 },
      { batch_size: 12, mean_gpu_ms: 32.391, std_gpu_ms: 16.767, mean_server_batch_ms: 90.158, gpu_throughput_sps: 370.5 },
      { batch_size: 16, mean_gpu_ms: 23.382, std_gpu_ms: 3.351, mean_server_batch_ms: 55.114, gpu_throughput_sps: 684.3 },
      { batch_size: 24, mean_gpu_ms: 22.293, std_gpu_ms: 2.964, mean_server_batch_ms: 54.952, gpu_throughput_sps: 1076.6 },
      { batch_size: 32, mean_gpu_ms: 24.776, std_gpu_ms: 0.716, mean_server_batch_ms: 29.469, gpu_throughput_sps: 1291.6 },
    ],
  },
  vit_b_16: {
    id: "vit_b_16",
    name: "ViT-B/16",
    model_name: "vit_b_16",
    device: "cuda:0",
    precision: "fp16",
    sm_clock_mhz_median: 2640.0,
    power_draw_w_mean: 51.56,
    linear_fit: { intercept_ms: 18.4543, slope_ms: 1.5399 },
    measurements: [
      { batch_size: 1, mean_gpu_ms: 24.779, std_gpu_ms: 2.353, mean_server_batch_ms: 29.671, gpu_throughput_sps: 40.4 },
      { batch_size: 2, mean_gpu_ms: 25.711, std_gpu_ms: 2.756, mean_server_batch_ms: 28.174, gpu_throughput_sps: 77.8 },
      { batch_size: 4, mean_gpu_ms: 25.212, std_gpu_ms: 3.55, mean_server_batch_ms: 26.997, gpu_throughput_sps: 158.7 },
      { batch_size: 8, mean_gpu_ms: 27.291, std_gpu_ms: 2.883, mean_server_batch_ms: 32.894, gpu_throughput_sps: 293.1 },
      { batch_size: 12, mean_gpu_ms: 31.092, std_gpu_ms: 1.998, mean_server_batch_ms: 42.385, gpu_throughput_sps: 385.9 },
      { batch_size: 16, mean_gpu_ms: 36.885, std_gpu_ms: 1.013, mean_server_batch_ms: 83.564, gpu_throughput_sps: 433.8 },
      { batch_size: 24, mean_gpu_ms: 56.578, std_gpu_ms: 0.32, mean_server_batch_ms: 88.406, gpu_throughput_sps: 424.2 },
      { batch_size: 32, mean_gpu_ms: 72.535, std_gpu_ms: 0.186, mean_server_batch_ms: 129.332, gpu_throughput_sps: 441.2 },
    ],
  },
};

// Held-out 36-run comparison (seed_base=900, n=3 repeats x 10s, resnet50 FP16, COCO val2017, slo_ms=80 ms)
// Source: docs/FINAL_RESEARCH_REPORT.md
export const BENCHMARK_WORKLOADS = {
  poisson_30: {
    id: "poisson_30",
    label: "Poisson 30 req/s",
    note: "Held-out open-loop COCO val2017 (λ = 30 req/s, n=3 × 10 s, seed_base=900, slo=80 ms). adaptive r=30 p95 includes 1 low-clock outlier repeat (r2: 480 MHz, 1,872.7 ms; r1=176.3 ms, r3=83.7 ms).",
    rows: [
      { policy: "fixed", rps: 29.52, rps_ci: 3.45, goodput: 24.8, goodput_ci: 3.62, dc: 84.0, shed_pct: 0.0, p95_ms: 100.3, avg_batch: 1.97, sm_mhz: 562, power_w: 6.19, configNote: "B = 8" },
      { policy: "adaptive", rps: 28.27, rps_ci: 4.95, goodput: 23.16, goodput_ci: 8.76, dc: 81.5, shed_pct: 0.0, p95_ms: 1559.8, avg_batch: 3.39, sm_mhz: 525, power_w: 5.7, configNote: "EWMA tiers" },
      { policy: "goodput_v1", rps: 24.85, rps_ci: 2.09, goodput: 22.59, goodput_ci: 1.77, dc: 76.6, shed_pct: 15.8, p95_ms: 84.8, avg_batch: 1.02, sm_mhz: 660, power_w: 5.49, configNote: "oh = 2.0 ms" },
      { policy: "goodput_v2", rps: 10.56, rps_ci: 19.14, goodput: 9.13, goodput_ci: 17.28, dc: 31.0, shed_pct: 64.2, p95_ms: 97.2, avg_batch: 1.02, sm_mhz: 332, power_w: 3.31, configNote: "oh = 6.7 ms" },
    ],
  },
  poisson_60: {
    id: "poisson_60",
    label: "Poisson 60 req/s",
    note: "Held-out open-loop COCO val2017 (λ = 60 req/s, n=3 × 10 s, seed_base=900, slo=80 ms). adaptive delivers 45.32 req/s goodput (77.7% DC) vs 22.29 (v1) and 10.13 (v2).",
    rows: [
      { policy: "adaptive", rps: 58.31, rps_ci: 4.58, goodput: 45.32, goodput_ci: 7.45, dc: 77.7, shed_pct: 0.0, p95_ms: 103.8, avg_batch: 3.32, sm_mhz: 900, power_w: 7.4, configNote: "EWMA tiers" },
      { policy: "fixed", rps: 58.36, rps_ci: 4.62, goodput: 41.58, goodput_ci: 2.96, dc: 71.3, shed_pct: 0.0, p95_ms: 112.2, avg_batch: 3.38, sm_mhz: 792, power_w: 7.43, configNote: "B = 8" },
      { policy: "goodput_v1", rps: 28.19, rps_ci: 0.93, goodput: 22.29, goodput_ci: 3.69, dc: 38.2, shed_pct: 51.7, p95_ms: 97.5, avg_batch: 1.01, sm_mhz: 642, power_w: 6.69, configNote: "oh = 2.0 ms" },
      { policy: "goodput_v2", rps: 13.89, rps_ci: 4.12, goodput: 10.13, goodput_ci: 3.22, dc: 17.3, shed_pct: 76.2, p95_ms: 111.4, avg_batch: 1.0, sm_mhz: 420, power_w: 4.16, configNote: "oh = 6.7 ms" },
    ],
  },
  poisson_100: {
    id: "poisson_100",
    label: "Poisson 100 req/s",
    note: "Held-out open-loop COCO val2017 (λ = 100 req/s, n=3 × 10 s, seed_base=900, slo=80 ms). goodput_v2 sheds 96.9% of requests while SM clocks drop to 210 MHz (1.94 W).",
    rows: [
      { policy: "adaptive", rps: 99.46, rps_ci: 1.43, goodput: 38.19, goodput_ci: 8.4, dc: 38.4, shed_pct: 0.0, p95_ms: 349.4, avg_batch: 8.81, sm_mhz: 788, power_w: 9.12, configNote: "EWMA tiers" },
      { policy: "fixed", rps: 97.83, rps_ci: 7.55, goodput: 33.12, goodput_ci: 5.67, dc: 33.5, shed_pct: 0.9, p95_ms: 463.9, avg_batch: 5.95, sm_mhz: 898, power_w: 9.26, configNote: "B = 8" },
      { policy: "goodput_v1", rps: 19.4, rps_ci: 2.92, goodput: 9.9, goodput_ci: 3.57, dc: 10.0, shed_pct: 80.5, p95_ms: 129.1, avg_batch: 1.0, sm_mhz: 460, power_w: 5.18, configNote: "oh = 2.0 ms" },
      { policy: "goodput_v2", rps: 3.06, rps_ci: 2.35, goodput: 1.32, goodput_ci: 2.41, dc: 1.3, shed_pct: 96.9, p95_ms: 431.6, avg_batch: 1.0, sm_mhz: 210, power_w: 1.94, configNote: "oh = 6.7 ms" },
    ],
  },
};

// Interleaved paired runtime parity (docs/FINAL_RESEARCH_REPORT.md §4, 2640.0 MHz, IMAGENET1K_V2 FP32)
export const RUNTIME_PARITY_ROWS = [
  { bs: 1, pt_compute: 14.36, ort_compute: 5.34, pt_full: 15.1, ort_full: 6.33 },
  { bs: 4, pt_compute: 14.37, ort_compute: 6.66, pt_full: 15.67, ort_full: 8.63 },
  { bs: 8, pt_compute: 12.76, ort_compute: 11.55, pt_full: 15.82, ort_full: 15.15 },
  { bs: 16, pt_compute: 26.98, ort_compute: 26.17, pt_full: 32.11, ort_full: 34.14 },
];

export const DATASET_SUMMARY = [
  { name: "COCO 2017 val2017", count: "5,000 images", role: "End-to-end serving benchmarks", note: "Variable resolutions & JPEG sizes; never used for ImageNet accuracy." },
  { name: "ImageNet-V2 Matched Freq.", count: "10,000 images", role: "Accuracy & parity (500 eval)", note: "resnet18 n=500: FP32/FP16 Top-1 0.5900, Top-5 0.8220, parity 1.0000." },
  { name: "Robustness Corpus", count: "15 files (seed 2026)", role: "Edge-case validation", note: "15/15 passed (valid=10, corrupted=4, rejected=1 >10 MiB)." },
];

export const PIPELINE_STAGES = [
  {
    id: "ingest",
    index: "01",
    title: "HTTP Ingestion & Admission",
    subtitle: "app.py · admission.py",
    summary:
      "Validates multipart image Content-Type, upload byte limits, and X-Deadline-Ms headers (HTTP 400 on NaN/inf/non-positive). Enforces AdmissionController limits across both /predict and /predict/batch before allocating preprocess workers.",
    source: "src/dbserve/app.py · admission.py",
    budget: "~0.1–0.4 ms",
    errors: "400 invalid/deadline · 413 >10 MB · 499 disconnect · 503 admission",
    outputs: "Raw JPEG/PNG bytes + request metadata",
    key: "POST /predict & /predict/batch",
  },
  {
    id: "preprocess",
    index: "02",
    title: "Off-Loop uint8 Decode",
    subtitle: "preprocess.py · ProcessPool",
    summary:
      "Decodes, aspect-resizes, and center-crops images inside a configurable ProcessPoolExecutor or ThreadPoolExecutor prior to enqueueing. Emits compact CHW uint8 tensors (150 KB vs. 600 KB float32) — cutting IPC memory traffic 4× while keeping the asyncio loop unblocked.",
    source: "src/dbserve/preprocess.py",
    budget: "~1.2–3.0 ms (off loop)",
    errors: "400 corrupted · 413 pixel bomb",
    outputs: "uint8 tensor (3 × 224 × 224)",
    key: "4× smaller IPC payload",
  },
  {
    id: "queue",
    index: "03",
    title: "Bounded Async Queue",
    subtitle: "engine.py · Backpressure",
    summary:
      "Holds ready uint8 tensors inside a bounded asyncio.Queue (default 512). Enforces hard backpressure (503 Retry-After), per-request timeouts (504), client cancellation skipping, arrival-rate EWMA tracking with idle decay, and strict_profile=True compatibility checking.",
    source: "src/dbserve/scheduling/engine.py",
    budget: "0 ms → policy wait window",
    errors: "503 Queue full · 504 Timeout",
    outputs: "QueueState snapshot (ages, deadlines, RPS)",
    key: "FIFO / optional EDF + EWMA",
  },
  {
    id: "policy",
    index: "04",
    title: "Policy Engine (5 Modes)",
    subtitle: "scheduling/ · BatchPolicy",
    summary:
      "Greedily drains immediately ready items before evaluating waiting timeouts. Delegates dispatch, wait timeout, and shedding indices to the active BatchPolicy: none, fixed, adaptive, slo_aware, or goodput_aware (v1/v2 with residual decay and 500 ms recovery probes).",
    source: "src/dbserve/scheduling/*.py",
    budget: "<0.05 ms decision overhead",
    errors: "503 Retry-After (SLO / goodput shed)",
    outputs: "DispatchDecision(batch, wait, shed_indices)",
    key: "5 pluggable policies",
  },
  {
    id: "runner",
    index: "05",
    title: "Pinned H2D & CUDA",
    subtitle: "models/runner.py · 1 Worker",
    summary:
      "Copies uint8 batches into pre-allocated pinned host buffers for non_blocking=True H2D transfer. Casts and normalizes directly on GPU, runs channels_last forward passes (CNNs) under fp16/bf16 autocast on a dedicated single-thread executor, and instruments exact kernel time with torch.cuda.Event.",
    source: "src/dbserve/models/runner.py",
    budget: "6.2–72.5 ms (model & bs)",
    errors: "Graceful exception fan-out to batch futures",
    outputs: "Top-K ImageNet predictions + stage timings",
    key: "torch.cuda.Event telemetry",
  },
];

export const FIGURE_PLATES = [
  {
    id: "goodput_vs_load",
    src: "assets/figures/goodput_vs_load.png",
    title: "Goodput vs. Offered Load (80 ms SLO)",
    tag: "Plate 01",
    caption:
      "Held-out COCO val2017 (n=3 × 10 s, seed_base=900): adaptive (45.32 req/s @ 60 RPS; 38.19 @ 100 RPS) and fixed outperform goodput_v1 and goodput_v2 by 3.8×–4.5×.",
  },
  {
    id: "latency_cdf",
    src: "assets/figures/latency_cdf.png",
    title: "Client Latency CDF",
    tag: "Plate 02",
    caption:
      "Held-out per-request latency distribution across 30/60/100 req/s open-loop COCO val2017 sweeps under an 80 ms SLO.",
  },
  {
    id: "batch_size_distribution",
    src: "assets/figures/batch_size_distribution.png",
    title: "Observed Batch Size Distribution",
    tag: "Plate 03",
    caption:
      "adaptive and fixed dynamically scale batch sizes to 3.3–8.8 at 60–100 RPS, while goodput_v1/v2 collapse to 1.00–1.02 due to conservative shedding.",
  },
  {
    id: "gpu_utilization",
    src: "assets/figures/gpu_utilization.png",
    title: "GPU Utilization (Active Window)",
    tag: "Plate 04",
    caption:
      "Active-window pynvml telemetry sliced strictly to [t_wall_start, t_wall_end] showing SM clocks and power draw alongside batch utilization.",
  },
  {
    id: "latency_breakdown",
    src: "assets/figures/latency_breakdown.png",
    title: "Stage Latency Breakdown",
    tag: "Plate 05",
    caption:
      "Separates preprocess_ms, queue_ms, h2d_ms, and gpu_batch_ms stratified by arrival rate across the held-out comparison.",
  },
];
