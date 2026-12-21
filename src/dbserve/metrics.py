from __future__ import annotations

from typing import Any

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "dbserve_requests_total",
    "Total inference HTTP requests processed by status and endpoint",
    labelnames=["endpoint", "status"],
)

E2E_LATENCY_MS = Histogram(
    "dbserve_request_latency_ms",
    "Server-side end-to-end request latency in milliseconds",
    buckets=(1, 2, 5, 10, 15, 20, 30, 50, 75, 80, 100, 150, 250, 500, 1000, 2500, 5000, 10000),
)

PREPROCESS_MS = Histogram(
    "dbserve_preprocess_ms",
    "CPU image decoding and preprocessing time in milliseconds",
    buckets=(0.5, 1, 2, 5, 10, 15, 20, 30, 50, 100, 250),
)

QUEUE_WAIT_MS = Histogram(
    "dbserve_queue_wait_ms",
    "Request queue wait time in milliseconds",
    buckets=(0.1, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 100, 250, 500),
)

GPU_BATCH_MS = Histogram(
    "dbserve_gpu_batch_ms",
    "GPU kernel forward-pass duration per batch in milliseconds",
    buckets=(0.5, 1, 2, 4, 8, 12, 20, 35, 50, 75, 100, 200, 350, 500, 1000),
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

QUEUE_CAPACITY = Gauge(
    "dbserve_queue_capacity",
    "Configured maximum queue depth",
)

ADMISSION_INFLIGHT = Gauge(
    "dbserve_admission_inflight",
    "Current number of outstanding requests admitted across ingress, preprocess, queue, and inference",
)

SHED_TOTAL = Counter(
    "dbserve_shed_total",
    "Total requests proactively shed due to SLO overload",
)

REJECTED_TOTAL = Counter(
    "dbserve_rejected_total",
    "Total requests rejected by bounded admission control or full queue",
)

TIMEOUT_TOTAL = Counter(
    "dbserve_timeout_total",
    "Total requests that timed out waiting in queue",
)

DEADLINE_MET_TOTAL = Counter(
    "dbserve_deadline_met_total",
    "Total valid requests completed within their end-to-end deadline",
)

DEADLINE_MISSED_TOTAL = Counter(
    "dbserve_deadline_missed_total",
    "Total valid requests that missed their end-to-end deadline",
)

GPU_UTIL_PERCENT = Gauge(
    "dbserve_gpu_utilization_percent",
    "Sampled NVIDIA GPU compute utilization percent",
)

GPU_MEMORY_USED_MB = Gauge(
    "dbserve_gpu_memory_used_mb",
    "Sampled NVIDIA GPU VRAM used in MiB",
)

GPU_MEMORY_TOTAL_MB = Gauge(
    "dbserve_gpu_memory_total_mb",
    "Sampled NVIDIA GPU VRAM total in MiB",
)

GPU_TEMP_CELSIUS = Gauge(
    "dbserve_gpu_temperature_celsius",
    "Sampled NVIDIA GPU temperature in degrees Celsius",
)

GPU_POWER_WATTS = Gauge(
    "dbserve_gpu_power_watts",
    "Sampled NVIDIA GPU power draw in watts",
)

_nvml_state: dict[str, Any] = {"initialized": False, "failed": False, "handle": None, "mod": None}


def _ensure_nvml() -> tuple[Any, Any] | None:
    """Initialize pynvml once lazily (fixes repeated nvmlInit calls per scrape)."""
    if _nvml_state["failed"]:
        return None
    if _nvml_state["initialized"] and _nvml_state["handle"] is not None:
        return _nvml_state["mod"], _nvml_state["handle"]
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        _nvml_state["mod"] = pynvml
        _nvml_state["handle"] = handle
        _nvml_state["initialized"] = True
        return pynvml, handle
    except Exception:
        _nvml_state["failed"] = True
        return None


def read_sm_clock_mhz() -> float | None:
    """Read current GPU SM clock (MHz) via the lazily initialized NVML handle (None on CPU)."""
    nv = _ensure_nvml()
    if nv is None:
        return None
    pynvml, handle = nv
    try:
        return float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
    except Exception:
        return None


def sample_gpu_metrics() -> None:
    """Poll pynvml if available and update GPU gauges (no-op on CPU-only hosts)."""
    nv = _ensure_nvml()
    if nv is None:
        return
    pynvml, handle = nv
    try:
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        GPU_UTIL_PERCENT.set(float(util.gpu))
        GPU_MEMORY_USED_MB.set(float(mem.used) / (1024.0 * 1024.0))
        GPU_MEMORY_TOTAL_MB.set(float(mem.total) / (1024.0 * 1024.0))
        try:
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            GPU_TEMP_CELSIUS.set(float(temp))
        except Exception:
            pass
        try:
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            GPU_POWER_WATTS.set(float(power_mw) / 1000.0)
        except Exception:
            pass
    except Exception:
        return None


def render_prometheus_metrics(
    queue_depth: int,
    *,
    queue_capacity: int = 0,
    inflight: int = 0,
    poll_gpu: bool = True,
) -> tuple[bytes, str]:
    """Update dynamic gauges and render Prometheus text exposition payload."""
    QUEUE_DEPTH.set(queue_depth)
    if queue_capacity > 0:
        QUEUE_CAPACITY.set(queue_capacity)
    ADMISSION_INFLIGHT.set(inflight)
    if poll_gpu:
        sample_gpu_metrics()
    return generate_latest(), CONTENT_TYPE_LATEST
