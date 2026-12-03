from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "dbserve_requests_total",
    "Total inference HTTP requests processed by status and endpoint",
    labelnames=["endpoint", "status"],
)

E2E_LATENCY_MS = Histogram(
    "dbserve_request_latency_ms",
    "Server-side end-to-end request latency in milliseconds",
    buckets=(1, 2, 5, 10, 15, 20, 30, 50, 75, 100, 150, 250, 500, 1000, 2500),
)

QUEUE_WAIT_MS = Histogram(
    "dbserve_queue_wait_ms",
    "Request queue wait time in milliseconds",
    buckets=(0.1, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 100, 250, 500),
)

GPU_BATCH_MS = Histogram(
    "dbserve_gpu_batch_ms",
    "GPU kernel forward-pass duration per batch in milliseconds",
    buckets=(0.5, 1, 2, 4, 8, 12, 20, 35, 50, 75, 100, 200),
)

BATCH_SIZE_HIST = Histogram(
    "dbserve_batch_size",
    "Observed batch sizes dispatched to the inference backend",
    buckets=(1, 2, 4, 6, 8, 12, 16, 24, 32, 64),
)

QUEUE_DEPTH = Gauge(
    "dbserve_queue_depth",
    "Current number of queued requests awaiting batching",
)

SHED_TOTAL = Counter(
    "dbserve_shed_total",
    "Total requests proactively shed due to SLO overload",
)

TIMEOUT_TOTAL = Counter(
    "dbserve_timeout_total",
    "Total requests that timed out waiting in queue",
)

GPU_UTIL_PERCENT = Gauge(
    "dbserve_gpu_utilization_percent",
    "Sampled NVIDIA GPU compute utilization percent",
)

GPU_MEMORY_USED_MB = Gauge(
    "dbserve_gpu_memory_used_mb",
    "Sampled NVIDIA GPU VRAM used in MiB",
)


def sample_gpu_metrics() -> None:
    """Poll pynvml if available and update GPU gauges (no-op on CPU-only hosts)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        GPU_UTIL_PERCENT.set(float(util.gpu))
        GPU_MEMORY_USED_MB.set(float(mem.used) / (1024.0 * 1024.0))
    except Exception:
        return None


def render_prometheus_metrics(queue_depth: int, *, poll_gpu: bool = True) -> tuple[bytes, str]:
    """Update dynamic gauges and render Prometheus text exposition payload."""
    QUEUE_DEPTH.set(queue_depth)
    if poll_gpu:
        sample_gpu_metrics()
    return generate_latest(), CONTENT_TYPE_LATEST
