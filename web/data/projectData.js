// dbserve — Verified project data sourced directly from the repository:
//   - configs/profiles/{resnet18,resnet50,vit_b_16}.json
//   - src/dbserve/models/registry.py
//   - README.md & docs/REPORT.md
//   - CITATION.cff

export const POLICY_META = {
  none: {
    id: "none",
    label: "none",
    title: "Sequential (BS = 1)",
    color: "#8B9B91",
    summary: "Dispatches each request immediately as a singleton batch. Lowest idle latency; saturates early under concurrency.",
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
    summary: "Maps queue depth to tiered batch targets (<=2 → 1, <=8 → 8, >8 → max) combined with arrival-rate EWMA coalescing.",
  },
  slo_aware: {
    id: "slo_aware",
    label: "slo_aware",
    title: "SLO-Aware + Shed",
    color: "#D4B16A",
    summary: "Uses profiled gpu_ms(b) ≈ a + c·b with online bounded EWMA residuals and proactively sheds unachievable requests (HTTP 503).",
  },
  ort_fixed: {
    id: "ort_fixed",
    label: "ort_fixed",
    title: "ONNX Runtime GPU",
    color: "#C5DDD0",
    summary: "External baseline running onnxruntime-gpu CUDAExecutionProvider (FP32 ONNX) inside a matching FastAPI batcher (B=16).",
  },
};

export const MODEL_PROFILES = {
  resnet18: {
    id: "resnet18",
    name: "ResNet-18",
    model_name: "resnet18",
    device: "cuda:0",
    precision: "fp32",
    peak_vram_mib: 269.1,
    resize_size: 256,
    crop_size: 224,
    supports_channels_last: true,
    safe_max_batch_8gb: 64,
    linear_fit: { intercept_ms: 4.306, slope_ms: 0.3322 },
    measurements: [
      { batch_size: 1, mean_gpu_ms: 6.016, std_gpu_ms: 1.078, mean_server_batch_ms: 6.868, gpu_throughput_sps: 166.2 },
      { batch_size: 2, mean_gpu_ms: 5.699, std_gpu_ms: 0.823, mean_server_batch_ms: 6.451, gpu_throughput_sps: 350.9 },
      { batch_size: 4, mean_gpu_ms: 5.994, std_gpu_ms: 1.108, mean_server_batch_ms: 6.901, gpu_throughput_sps: 667.3 },
      { batch_size: 8, mean_gpu_ms: 5.983, std_gpu_ms: 1.59, mean_server_batch_ms: 7.182, gpu_throughput_sps: 1337.1 },
      { batch_size: 12, mean_gpu_ms: 7.111, std_gpu_ms: 1.363, mean_server_batch_ms: 8.911, gpu_throughput_sps: 1687.6 },
      { batch_size: 16, mean_gpu_ms: 8.043, std_gpu_ms: 0.405, mean_server_batch_ms: 10.024, gpu_throughput_sps: 1989.3 },
      { batch_size: 24, mean_gpu_ms: 12.002, std_gpu_ms: 0.236, mean_server_batch_ms: 14.3, gpu_throughput_sps: 1999.7 },
      { batch_size: 32, mean_gpu_ms: 16.488, std_gpu_ms: 0.081, mean_server_batch_ms: 23.497, gpu_throughput_sps: 1940.7 },
    ],
  },
  resnet50: {
    id: "resnet50",
    name: "ResNet-50",
    model_name: "resnet50",
    device: "cuda:0",
    precision: "fp16",
    peak_vram_mib: 288.4,
    resize_size: 232,
    crop_size: 224,
    supports_channels_last: true,
    safe_max_batch_8gb: 32,
    linear_fit: { intercept_ms: 13.1666, slope_ms: 0.2645 },
    measurements: [
      { batch_size: 1, mean_gpu_ms: 15.277, std_gpu_ms: 1.346, mean_server_batch_ms: 16.279, gpu_throughput_sps: 65.5 },
      { batch_size: 2, mean_gpu_ms: 15.607, std_gpu_ms: 2.462, mean_server_batch_ms: 16.801, gpu_throughput_sps: 128.1 },
      { batch_size: 4, mean_gpu_ms: 14.257, std_gpu_ms: 1.288, mean_server_batch_ms: 15.417, gpu_throughput_sps: 280.6 },
      { batch_size: 8, mean_gpu_ms: 13.882, std_gpu_ms: 2.212, mean_server_batch_ms: 15.413, gpu_throughput_sps: 576.3 },
      { batch_size: 12, mean_gpu_ms: 14.97, std_gpu_ms: 1.607, mean_server_batch_ms: 16.648, gpu_throughput_sps: 801.6 },
      { batch_size: 16, mean_gpu_ms: 14.619, std_gpu_ms: 2.234, mean_server_batch_ms: 16.746, gpu_throughput_sps: 1094.5 },
      { batch_size: 24, mean_gpu_ms: 18.264, std_gpu_ms: 0.25, mean_server_batch_ms: 21.088, gpu_throughput_sps: 1314.0 },
      { batch_size: 32, mean_gpu_ms: 24.639, std_gpu_ms: 0.09, mean_server_batch_ms: 28.385, gpu_throughput_sps: 1298.7 },
    ],
  },
  vit_b_16: {
    id: "vit_b_16",
    name: "ViT-B/16",
    model_name: "vit_b_16",
    device: "cuda:0",
    precision: "fp16",
    peak_vram_mib: 524.8,
    resize_size: 256,
    crop_size: 224,
    supports_channels_last: false,
    safe_max_batch_8gb: 32,
    linear_fit: { intercept_ms: 11.4349, slope_ms: 1.8244 },
    measurements: [
      { batch_size: 1, mean_gpu_ms: 17.111, std_gpu_ms: 3.785, mean_server_batch_ms: 17.889, gpu_throughput_sps: 58.4 },
      { batch_size: 2, mean_gpu_ms: 17.25, std_gpu_ms: 1.606, mean_server_batch_ms: 18.095, gpu_throughput_sps: 115.9 },
      { batch_size: 4, mean_gpu_ms: 18.682, std_gpu_ms: 1.284, mean_server_batch_ms: 19.766, gpu_throughput_sps: 214.1 },
      { batch_size: 8, mean_gpu_ms: 23.727, std_gpu_ms: 0.383, mean_server_batch_ms: 25.128, gpu_throughput_sps: 337.2 },
      { batch_size: 12, mean_gpu_ms: 29.889, std_gpu_ms: 0.496, mean_server_batch_ms: 31.531, gpu_throughput_sps: 401.5 },
      { batch_size: 16, mean_gpu_ms: 36.336, std_gpu_ms: 0.204, mean_server_batch_ms: 38.3, gpu_throughput_sps: 440.3 },
      { batch_size: 24, mean_gpu_ms: 56.429, std_gpu_ms: 0.061, mean_server_batch_ms: 58.848, gpu_throughput_sps: 425.3 },
      { batch_size: 32, mean_gpu_ms: 72.668, std_gpu_ms: 0.116, mean_server_batch_ms: 75.996, gpu_throughput_sps: 440.4 },
    ],
  },
};

export const BENCHMARK_WORKLOADS = {
  closed_16: {
    id: "closed_16",
    label: "Closed c=16",
    note: "16 concurrent closed-loop clients, 120 measured requests after 20 warm-up requests (resnet50 FP16).",
    rows: [
      { policy: "none", rps: 29.05, shed_pct: 0.0, p50_ms: 397.1, p95_ms: 471.1, avg_batch: 1.0, configNote: "BS = 1" },
      { policy: "fixed", rps: 62.35, shed_pct: 0.0, p50_ms: 91.4, p95_ms: 276.0, avg_batch: 7.52, configNote: "B = 8" },
      { policy: "adaptive", rps: 55.96, shed_pct: 0.0, p50_ms: 108.4, p95_ms: 264.6, avg_batch: 7.7, configNote: "EWMA tiers" },
      { policy: "slo_aware", rps: 55.71, shed_pct: 2.5, p50_ms: 134.0, p95_ms: 223.3, avg_batch: 15.12, configNote: "slo_ms = 80" },
    ],
  },
  poisson_60: {
    id: "poisson_60",
    label: "Poisson 60 req/s",
    note: "Open-loop Poisson arrivals (λ = 60 req/s, 5 s, seed 43) comparing dbserve against ONNX Runtime GPU.",
    rows: [
      { policy: "none", rps: 10.41, shed_pct: 0.0, p50_ms: 4458.2, p95_ms: 4920.4, avg_batch: 1.0, configNote: "BS = 1" },
      { policy: "fixed", rps: 15.48, shed_pct: 0.0, p50_ms: 563.6, p95_ms: 1356.0, avg_batch: 6.07, configNote: "B = 8" },
      { policy: "adaptive", rps: 15.95, shed_pct: 0.0, p50_ms: 402.6, p95_ms: 959.4, avg_batch: 9.69, configNote: "EWMA tiers" },
      { policy: "ort_fixed", rps: 16.05, shed_pct: 0.0, p50_ms: 1047.0, p95_ms: 2543.5, avg_batch: 14.59, configNote: "CUDA EP, B=16" },
      { policy: "slo_aware", rps: 7.51, shed_pct: 65.6, p50_ms: 289.4, p95_ms: 699.8, avg_batch: 3.59, configNote: "slo_ms = 80" },
    ],
  },
  poisson_140: {
    id: "poisson_140",
    label: "Poisson 140 req/s",
    note: "Saturated open-loop Poisson load (λ = 140 req/s, 5 s, seed 43). Adaptive achieves 4.36× throughput over sequential.",
    rows: [
      { policy: "none", rps: 8.56, shed_pct: 0.0, p50_ms: 4896.9, p95_ms: 4994.1, avg_batch: 1.0, configNote: "BS = 1" },
      { policy: "fixed", rps: 34.95, shed_pct: 0.0, p50_ms: 1705.5, p95_ms: 2849.5, avg_batch: 7.82, configNote: "B = 8" },
      { policy: "adaptive", rps: 37.34, shed_pct: 0.0, p50_ms: 1330.4, p95_ms: 2033.3, avg_batch: 14.4, configNote: "EWMA tiers" },
      { policy: "ort_fixed", rps: 36.3, shed_pct: 0.0, p50_ms: 993.5, p95_ms: 2306.9, avg_batch: 15.77, configNote: "CUDA EP, B=16" },
    ],
  },
};

export const PIPELINE_STAGES = [
  {
    id: "ingest",
    index: "01",
    title: "HTTP Ingestion",
    subtitle: "app.py · FastAPI",
    summary:
      "Validates multipart image Content-Type and byte size before allocating compute. Assigns or echoes X-Request-ID, parses optional per-request X-Deadline-Ms headers, checks client disconnects, and serializes structured ErrorResponse payloads.",
    source: "src/dbserve/app.py",
    budget: "~0.1–0.4 ms",
    errors: "400 invalid · 413 >10 MB · 499 disconnect",
    outputs: "Raw JPEG/PNG bytes + request metadata",
    key: "POST /predict & /predict/batch",
  },
  {
    id: "preprocess",
    index: "02",
    title: "Off-Loop uint8 Decode",
    subtitle: "preprocess.py · ProcessPool",
    summary:
      "Decodes, aspect-resizes, and center-crops images inside a configurable ProcessPoolExecutor or ThreadPoolExecutor prior to enqueueing. Emits compact CHW uint8 tensors (150 KB vs. 600 KB float32) — cutting IPC memory traffic 4× while keeping the asyncio loop completely unblocked.",
    source: "src/dbserve/preprocess.py",
    budget: "~1.2–3.0 ms (off loop)",
    errors: "400 corrupted image payload",
    outputs: "uint8 tensor (3 × 224 × 224)",
    key: "4× smaller IPC payload",
  },
  {
    id: "queue",
    index: "03",
    title: "Bounded Async Queue",
    subtitle: "engine.py · Backpressure",
    summary:
      "Holds ready uint8 tensors inside a bounded asyncio.Queue (default 512). Enforces hard queue backpressure (503 Retry-After), per-request timeouts (504), client cancellation skipping, arrival-rate EWMA tracking with idle decay, and graceful in-flight draining on shutdown.",
    source: "src/dbserve/scheduling/engine.py",
    budget: "0 ms → policy wait window",
    errors: "503 Queue full · 504 Timeout",
    outputs: "QueueState snapshot (ages, deadlines, RPS)",
    key: "FIFO + idle-decayed EWMA",
  },
  {
    id: "policy",
    index: "04",
    title: "Policy Engine",
    subtitle: "scheduling/ · BatchPolicy",
    summary:
      "Greedily drains immediately ready items before evaluating waiting timeouts (preventing historical backlog collapse). Delegates dispatch, wait timeout, and overload shedding indices to the active BatchPolicy protocol: none, fixed, adaptive, or slo_aware.",
    source: "src/dbserve/scheduling/{none,fixed,adaptive,slo_aware}.py",
    budget: "<0.05 ms decision overhead",
    errors: "503 Retry-After (SLO load shed)",
    outputs: "DispatchDecision(batch, wait, shed_indices)",
    key: "Pluggable protocol",
  },
  {
    id: "runner",
    index: "05",
    title: "Pinned H2D & CUDA",
    subtitle: "models/runner.py · 1 Worker",
    summary:
      "Copies uint8 batches into pre-allocated pinned host buffers for non_blocking=True H2D transfer. Casts and normalizes directly on GPU, runs channels_last forward passes (CNNs) under fp16/bf16 autocast on a dedicated single-thread executor, and instruments exact kernel time with torch.cuda.Event.",
    source: "src/dbserve/models/runner.py",
    budget: "6.0–72.7 ms (model & bs)",
    errors: "Graceful exception fan-out to batch futures",
    outputs: "Top-K ImageNet predictions + stage timings",
    key: "torch.cuda.Event telemetry",
  },
];

export const FIGURE_PLATES = [
  {
    id: "goodput_vs_load",
    src: "assets/figures/goodput_vs_load.png",
    title: "Goodput Under 80 ms SLO",
    tag: "Plate 01",
    caption:
      "At c=4, fixed (46.8 RPS) and adaptive (43.8 RPS) maintain strong goodput; at c=16, slo_aware beats none by 10× (2.38 vs 0.24 RPS) by packing batches to 15.12.",
  },
  {
    id: "latency_cdf",
    src: "assets/figures/latency_cdf.png",
    title: "Client Latency CDF",
    tag: "Plate 02",
    caption:
      "Illustrates the heavy tail of sequential execution approaching the 5,000 ms timeout versus left-shifted distributions for adaptive, fixed, and slo_aware.",
  },
  {
    id: "batch_size_distribution",
    src: "assets/figures/batch_size_distribution.png",
    title: "Observed Batch Size Distribution",
    tag: "Plate 03",
    caption:
      "Confirms none stays strictly at batch size 1, fixed clusters around 8, and adaptive / slo_aware dynamically scale up to 16 under queue pressure.",
  },
  {
    id: "gpu_utilization",
    src: "assets/figures/gpu_utilization.png",
    title: "GPU Utilization (pynvml)",
    tag: "Plate 04",
    caption:
      "Average SM utilization (6.7%–15.3%) during the low-power ~4.6–5.8 W laptop sweep, showing how clock ramping affects short 5-second runs.",
  },
  {
    id: "latency_breakdown",
    src: "assets/figures/latency_breakdown.png",
    title: "Stage Latency Breakdown",
    tag: "Plate 05",
    caption:
      "Separates queue_wait_ms, preprocess_ms, h2d_ms, and gpu_ms from client traces — demonstrating that queueing delay, not GPU compute, dominates tail latency.",
  },
];

export const TEAM_MEMBERS = [
  { name: "Shreyas Panjala", id: "2520080001", role: "Team 5 · Section 13" },
  { name: "Ch Karthikeya", id: "2520080022", role: "Team 5 · Section 13" },
  { name: "Sujit Vakkalanka", id: "2520090085", role: "Team 5 · Section 13" },
];

export const CITATION_BIBTEX = `@software{dbserve_2026,
  title   = {Dynamic Batching-Based High-Throughput Image Inference Server},
  author  = {Panjala, Shreyas and Ch, Karthikeya and Vakkalanka, Sujit},
  year    = {2026},
  version = {1.0.0},
  license = {MIT},
  url     = {https://github.com/ShreyasPanjala/Dynamic-batching-based-high-thoroughput-image-inference-server}
}`;
