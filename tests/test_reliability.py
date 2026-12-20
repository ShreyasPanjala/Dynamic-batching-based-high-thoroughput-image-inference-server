from __future__ import annotations

import asyncio
import io
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from benchmarks.analyze import analyze_directory
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from dbserve.app import create_app
from dbserve.config import load_settings
from dbserve.preprocess import ImageTooLargeError, Preprocessor, decode_resize_uint8
from dbserve.scheduling.adaptive import AdaptivePolicy
from dbserve.scheduling.base import QueueState
from dbserve.scheduling.engine import Scheduler
from dbserve.scheduling.fixed import FixedPolicy
from dbserve.scheduling.none import NonePolicy
from dbserve.scheduling.slo_aware import SLOAwarePolicy


def _jpeg_bytes(size: tuple[int, int] = (64, 64), mode: str = "RGB") -> bytes:
    rng = np.random.default_rng(11)
    if mode == "L":
        arr = rng.integers(0, 256, size=(size[1], size[0]), dtype=np.uint8)
    else:
        arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="JPEG")
    return buf.getvalue()


def _rgba_png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    arr = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    arr[..., 0] = 200
    arr[..., 3] = 128
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def test_analyze_does_not_mix_different_hardware_systems(tmp_path: Path) -> None:
    """Regression test: raw CSV latencies from distinct systems must never be pooled."""
    for sys_name, lat_val, tput in [("host_a", 10.0, 100.0), ("host_b", 200.0, 5.0)]:
        stem = tmp_path / f"{sys_name}_resnet18_fixed_c4"
        stem.with_suffix(".json").write_text(
            json.dumps(
                {
                    "system": sys_name,
                    "mode": "fixed",
                    "model_name": "resnet18",
                    "workload": "closed",
                    "concurrency": 4,
                    "requests": 10,
                    "successes": 10,
                    "shed_503": 0,
                    "throughput_success_rps": tput,
                    "slo_ms": 50.0,
                }
            ),
            encoding="utf-8",
        )
        pd.DataFrame(
            {
                "id": list(range(10)),
                "success": [1] * 10,
                "latency_ms": [lat_val] * 10,
                "batch_size": [4] * 10,
            }
        ).to_csv(stem.with_suffix(".csv"), index=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = analyze_directory(tmp_path, slo_ms=50.0)

    assert any("Multiple hardware systems" in str(w.message) for w in caught)
    row_a = summary[summary["system"] == "host_a"].iloc[0]
    row_b = summary[summary["system"] == "host_b"].iloc[0]
    assert row_a["pooled_p50_ms"] == 10.0
    assert row_b["pooled_p50_ms"] == 200.0
    assert row_a["slo_violation_rate"] == 0.0
    assert row_b["slo_violation_rate"] == 1.0


def test_preprocess_safety_limits_and_formats() -> None:
    """Reject empty payloads and images exceeding pixel limits; accept L and RGBA PNG."""
    with pytest.raises(ValueError, match="Empty image"):
        decode_resize_uint8(b"")

    rgb = _jpeg_bytes((128, 128), mode="RGB")
    with pytest.raises(ImageTooLargeError):
        decode_resize_uint8(rgb, max_pixels=10_000)

    gray_arr = decode_resize_uint8(_jpeg_bytes((80, 60), mode="L"))
    assert gray_arr.shape == (3, 224, 224)

    rgba_arr = decode_resize_uint8(_rgba_png_bytes((64, 64)))
    assert rgba_arr.shape == (3, 224, 224)


@pytest.mark.asyncio
async def test_preprocess_bounded_concurrency() -> None:
    prep = Preprocessor(workers=0, max_concurrent=2)
    try:
        payloads = [_jpeg_bytes((64, 64)) for _ in range(8)]
        tensors = await prep.preprocess_many(payloads)
        assert len(tensors) == 8
    finally:
        prep.close()


def test_api_rejects_oversized_pixel_bomb_cleanly() -> None:
    cfg = load_settings(
        mode="none",
        device="cpu",
        preprocess_workers=0,
        warmup_batches=False,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        # Force a tiny max_pixels limit on the active preprocessor
        app.state.preprocessor.max_pixels = 100
        resp = client.post(
            "/predict",
            files={"file": ("big_dims.jpg", _jpeg_bytes((64, 64)), "image/jpeg")},
        )
        assert resp.status_code == 413


@pytest.mark.asyncio
async def test_scheduler_shutdown_drains_pending_deque() -> None:
    """Regression test: requests already popped into _pending must fail cleanly on stop()."""
    gate = asyncio.Event()

    class BlockingModel:
        def infer(self, tensors: list[Any]) -> tuple[list[dict[str, Any]], float]:
            while not gate.is_set():
                time.sleep(0.01)
            return ([{"class_id": 0, "label": "ok"} for _ in tensors], 10.0)

    s = Scheduler(BlockingModel(), mode="fixed", fixed_size=4, max_wait_ms=5000)
    await s.start()
    task = asyncio.create_task(s.submit("item_in_pending"))
    await asyncio.sleep(0.05)  # Worker has popped item_in_pending into self._pending
    assert len(s._pending) == 1

    await s.stop()
    gate.set()
    with pytest.raises(RuntimeError, match="shutting down"):
        await asyncio.wait_for(task, timeout=2.0)


@pytest.mark.asyncio
async def test_scheduler_preserves_order_under_concurrency_and_cancellation() -> None:
    """1-to-1 prediction-to-request matching even when interleaved requests cancel."""

    class IdentityModel:
        def infer(self, tensors: list[Any]) -> tuple[list[dict[str, Any]], float]:
            time.sleep(0.02)
            return ([{"class_id": int(t), "label": f"cls_{t}"} for t in tensors], 20.0)

    s = Scheduler(IdentityModel(), mode="fixed", fixed_size=8, max_wait_ms=30)
    await s.start()
    try:
        tasks = [asyncio.create_task(s.submit(i)) for i in range(12)]
        # Cancel a subset immediately
        tasks[2].cancel()
        tasks[7].cancel()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        for i, out in enumerate(outcomes):
            if i in (2, 7):
                assert isinstance(out, asyncio.CancelledError)
            else:
                assert isinstance(out, dict)
                assert out["class_id"] == i
    finally:
        await s.stop()


@given(
    queue_len=st.integers(min_value=1, max_value=32),
    oldest_age_ms=st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    max_batch=st.integers(min_value=1, max_value=32),
    fixed_size=st.integers(min_value=1, max_value=32),
    max_wait_ms=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    ewma_rps=st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100, deadline=None)
def test_hypothesis_policy_invariants(
    queue_len: int,
    oldest_age_ms: float,
    max_batch: int,
    fixed_size: int,
    max_wait_ms: float,
    ewma_rps: float,
) -> None:
    ages = tuple(oldest_age_ms * (1.0 - i / max(1, queue_len)) for i in range(queue_len))
    deadlines: tuple[float | None, ...] = (None,) * queue_len
    state = QueueState(
        queue_len=queue_len,
        oldest_age_ms=ages[0],
        earliest_deadline_ms=50.0,
        ewma_arrival_rps=ewma_rps,
        request_ages_ms=ages,
        request_deadlines_ms=deadlines,
    )
    policies = [
        NonePolicy(),
        FixedPolicy(fixed_size=fixed_size, max_batch=max_batch, max_wait_ms=max_wait_ms),
        AdaptivePolicy(max_batch=max_batch, max_wait_ms=max_wait_ms),
        SLOAwarePolicy(max_batch=max_batch, slo_ms=50.0, safety_margin_ms=2.0),
    ]
    for policy in policies:
        decision = policy.should_dispatch(state, now=10.0)
        assert decision.target_batch_size <= max_batch
        assert decision.wait_timeout_ms >= 0.0
        for idx in decision.shed_indices:
            assert 0 <= idx < queue_len
        if decision.dispatch_now:
            assert decision.target_batch_size >= 1
        elif not decision.shed_indices:
            # Must never hang waiting indefinitely if non-empty and not dispatching
            assert decision.wait_timeout_ms >= 0.0
