from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dbserve.admission import AdmissionController
from dbserve.config import load_settings
from dbserve.scheduling.base import QueueState
from dbserve.scheduling.engine import LoadShedError, Scheduler
from dbserve.scheduling.goodput_aware import GoodputAwarePolicy
from dbserve.scheduling.slo_aware import SLOAwarePolicy


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, ms: float) -> None:
        self.t += ms / 1000.0


def _write_profile(tmp_path: Path, model_name: str = "resnet50") -> Path:
    path = tmp_path / f"{model_name}.json"
    path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "device": "cuda:0",
                "precision": "fp16",
                "linear_fit": {"intercept_ms": 13.0, "slope_ms": 0.3},
                "measurements": [
                    {"batch_size": 1, "mean_gpu_ms": 15.0, "mean_server_batch_ms": 16.0},
                    {"batch_size": 8, "mean_gpu_ms": 14.0, "mean_server_batch_ms": 16.0},
                    {"batch_size": 16, "mean_gpu_ms": 15.0, "mean_server_batch_ms": 17.0},
                    {"batch_size": 24, "mean_gpu_ms": 19.0, "mean_server_batch_ms": 22.0},
                    {"batch_size": 32, "mean_gpu_ms": 25.0, "mean_server_batch_ms": 29.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_profile_matching_and_curve_interpolation(tmp_path: Path) -> None:
    prof = _write_profile(tmp_path, "resnet50")
    p_ok = GoodputAwarePolicy(
        max_batch=32,
        profile_path=str(prof),
        expected_model="resnet50",
        expected_precision="fp16",
        expected_device="cuda:0",
        response_overhead_ms=2.0,
        safety_margin_ms=2.0,
    )
    assert p_ok.profile_matched is True
    # Midpoint between bs=16 (17.0) and bs=24 (22.0) should interpolate to 19.5 ms
    assert p_ok.predict_batch_ms(20) == pytest.approx(19.5, abs=0.01)
    assert p_ok.predict_finish_ms(20) == pytest.approx(23.5, abs=0.01)

    p_mismatch = GoodputAwarePolicy(
        max_batch=32,
        profile_path=str(prof),
        expected_model="resnet18",
        expected_precision="fp32",
        expected_device="cpu",
    )
    assert p_mismatch.profile_matched is False


def test_feasible_batch_shrinking_and_mixed_deadlines(tmp_path: Path) -> None:
    prof = _write_profile(tmp_path)
    p = GoodputAwarePolicy(
        max_batch=32,
        slo_ms=80.0,
        response_overhead_ms=2.0,
        safety_margin_ms=2.0,
        profile_path=str(prof),
    )
    # 20 items: oldest 16 have 23.0 ms slack.
    # Interpolated curve: bs=16 (17.0 + 4 = 21.0 <= 23), bs=19 (18.875 + 4 = 22.875 <= 23),
    # bs=20 (19.5 + 4 = 23.5 > 23). Exact largest feasible batch size is 19.
    ages = tuple([57.0] * 16 + [56.0] * 4)
    deadlines: tuple[float | None, ...] = (80.0,) * 20
    state = QueueState(
        queue_len=20,
        oldest_age_ms=57.0,
        earliest_deadline_ms=80.0,
        ewma_arrival_rps=100.0,
        request_ages_ms=ages,
        request_deadlines_ms=deadlines,
    )
    d = p.should_dispatch(state, now=10.0)
    assert d.dispatch_now is True
    assert d.target_batch_size == 19
    assert d.reason == "goodput_deadline_shrink"


def test_mixed_deadlines_sheds_only_infeasible() -> None:
    p = GoodputAwarePolicy(
        max_batch=8,
        slo_ms=80.0,
        intercept_ms=10.0,
        slope_ms=2.0,
        stage_overhead_ms=2.0,
        response_overhead_ms=2.0,
        safety_margin_ms=2.0,
    )
    # min_finish_ms(1) = 10 + 2 + 2 + 2 + 2 = 18 ms
    # Req 0: age=70, dl=80 (slack 10 -> SHED)
    # Req 1: age=5, dl=80 (slack 75 -> KEEP)
    # Req 2: age=5, dl=20 (slack 15 -> SHED)
    state = QueueState(
        queue_len=3,
        oldest_age_ms=70.0,
        earliest_deadline_ms=20.0,
        ewma_arrival_rps=10.0,
        request_ages_ms=(70.0, 5.0, 5.0),
        request_deadlines_ms=(80.0, 80.0, 20.0),
    )
    d = p.should_dispatch(state, now=10.0)
    assert d.shed_indices == (0, 2)
    assert d.target_batch_size >= 1


def test_goodput_aware_vs_slo_aware_end_to_end_awareness(tmp_path: Path) -> None:
    """goodput_aware accounts for H2D+post+response overhead where GPU-only slo_aware underestimates."""
    prof = _write_profile(tmp_path)
    gp = GoodputAwarePolicy(
        max_batch=32,
        slo_ms=80.0,
        response_overhead_ms=3.0,
        safety_margin_ms=2.0,
        profile_path=str(prof),
    )
    sa = SLOAwarePolicy(
        max_batch=32,
        slo_ms=80.0,
        safety_margin_ms=2.0,
        profile_path=str(prof),
    )
    # With 59 ms elapsed (slack = 21 ms):
    # - slo_aware linear fit predicts gpu_ms(1) = 13.3 + 2.0 = 15.3 <= 21 (keeps it!)
    # - goodput_aware profile predicts server_batch(1) = 16.0 + 3.0 + 2.0 = 21.0 (tight boundary!)
    # With 60 ms elapsed (slack = 20 ms): goodput_aware sheds infeasible request transparently.
    state = QueueState(
        queue_len=1,
        oldest_age_ms=60.0,
        earliest_deadline_ms=80.0,
        ewma_arrival_rps=20.0,
        request_ages_ms=(60.0,),
        request_deadlines_ms=(80.0,),
    )
    d_gp = gp.should_dispatch(state, now=1.0)
    d_sa = sa.should_dispatch(state, now=1.0)
    assert d_gp.shed_indices == (0,)
    assert d_sa.shed_indices == ()


def test_online_correction_adapts_to_sustained_shift_and_ignores_single_spike() -> None:
    p = GoodputAwarePolicy(
        max_batch=16,
        intercept_ms=10.0,
        slope_ms=0.5,
        stage_overhead_ms=1.0,
        response_overhead_ms=1.0,
        safety_margin_ms=1.0,
        ewma_alpha=0.5,
    )
    before = p.predict_batch_ms(4)
    # Single massive spike (> 4x base) must be ignored
    p.observe_stages(
        4, h2d_ms=1.0, gpu_ms=200.0, postprocess_ms=1.0, server_batch_ms=202.0, e2e_ms=[210.0]
    )
    assert p.residual_ewma_ms == 0.0

    # Sustained moderate thermal shift (+15 ms) must raise prediction
    for _ in range(5):
        p.observe_stages(
            4, h2d_ms=2.0, gpu_ms=24.0, postprocess_ms=2.0, server_batch_ms=28.0, e2e_ms=[32.0]
        )
    after = p.predict_batch_ms(4)
    assert after > before + 5.0


def test_ablation_toggles_change_behavior(tmp_path: Path) -> None:
    prof = _write_profile(tmp_path)
    gpu_only = GoodputAwarePolicy(
        max_batch=32, profile_path=str(prof), use_e2e_estimate=False, response_overhead_ms=5.0
    )
    e2e = GoodputAwarePolicy(
        max_batch=32, profile_path=str(prof), use_e2e_estimate=True, response_overhead_ms=5.0
    )
    assert e2e.predict_finish_ms(16) > gpu_only.predict_finish_ms(16)

    no_corr = GoodputAwarePolicy(max_batch=16, use_online_correction=False)
    for _ in range(5):
        no_corr.observe_stages(
            4, h2d_ms=1.0, gpu_ms=40.0, postprocess_ms=1.0, server_batch_ms=42.0, e2e_ms=[50.0]
        )
    assert no_corr.residual_ewma_ms == 0.0


def test_admission_controller_bounds_and_disable() -> None:
    adm = AdmissionController(max_outstanding=2, max_preprocess_inflight=1, enabled=True)
    assert adm.try_acquire() is True
    assert adm.try_acquire() is True
    assert adm.try_acquire() is False
    assert adm.rejected_total == 1
    assert adm.try_acquire_preprocess() is True
    assert adm.try_acquire_preprocess() is False
    adm.release_preprocess()
    adm.release()
    assert adm.try_acquire() is True

    disabled = AdmissionController(max_outstanding=1, enabled=False)
    assert disabled.try_acquire() is True
    assert disabled.try_acquire() is True


@pytest.mark.asyncio
async def test_scheduler_goodput_deadline_includes_ingress_preprocess_time() -> None:
    clock = FakeClock(100.0)

    class IdentityModel:
        model_name = "resnet18"
        precision = "fp32"
        device = "cpu"

        def infer_timed(self, tensors: list[Any]) -> tuple[list[dict[str, Any]], dict[str, float]]:
            return (
                [{"class_id": int(t), "label": f"c_{t}"} for t in tensors],
                {"h2d_ms": 0.5, "gpu_ms": 5.0, "postprocess_ms": 0.5, "server_batch_ms": 6.0},
            )

    policy = GoodputAwarePolicy(
        max_batch=8,
        slo_ms=50.0,
        intercept_ms=5.0,
        slope_ms=1.0,
        stage_overhead_ms=1.0,
        response_overhead_ms=2.0,
        safety_margin_ms=2.0,
    )
    s = Scheduler(IdentityModel(), mode="goodput_aware", policy=policy, clock=clock, slo_ms=50.0)
    await s.start()
    try:
        # Simulate request whose preprocessing already consumed 45 ms since ingress
        ingress_ts = clock() - 0.045
        with pytest.raises(LoadShedError):
            await s.submit(99, preprocess_ms=45.0, arrival_ts=ingress_ts)
        assert s.shed_total == 1
        assert s.deadline_missed_total == 1

        # Fresh request recovers cleanly (overload recovery)
        res = await s.submit(7, preprocess_ms=2.0, arrival_ts=clock() - 0.002)
        assert res["class_id"] == 7
        assert s.deadline_met_total == 1
    finally:
        await s.stop()


@pytest.mark.asyncio
async def test_scheduler_goodput_traffic_patterns_and_order() -> None:
    class FastModel:
        def infer_timed(self, tensors: list[Any]) -> tuple[list[dict[str, Any]], dict[str, float]]:
            time.sleep(0.005)
            return (
                [{"class_id": int(t), "label": f"c_{t}"} for t in tensors],
                {"h2d_ms": 0.5, "gpu_ms": 4.0, "postprocess_ms": 0.5, "server_batch_ms": 5.0},
            )

    s = Scheduler(FastModel(), mode="goodput_aware", max_batch=8, max_wait_ms=10.0, slo_ms=80.0)
    await s.start()
    try:
        # Low traffic singleton
        r0 = await s.submit(0)
        assert r0["class_id"] == 0

        # Bursty traffic (12 concurrent)
        burst = await asyncio.gather(*(s.submit(i) for i in range(1, 13)))
        assert [r["class_id"] for r in burst] == list(range(1, 13))
    finally:
        await s.stop()


def test_goodput_config_loads() -> None:
    cfg = load_settings(config_path="configs/goodput_aware.yaml")
    assert cfg.mode == "goodput_aware"
    assert cfg.max_batch_size == 32
    assert cfg.slo_ms == 80.0
    assert cfg.enable_admission_control is True


@given(
    queue_len=st.integers(min_value=1, max_value=40),
    max_batch=st.integers(min_value=1, max_value=32),
    max_wait_ms=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    slo_ms=st.floats(min_value=5.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    base_age=st.floats(min_value=0.0, max_value=250.0, allow_nan=False, allow_infinity=False),
    use_e2e=st.booleans(),
    use_adaptive=st.booleans(),
    use_corr=st.booleans(),
)
@settings(max_examples=120, deadline=None)
def test_hypothesis_goodput_aware_invariants(
    queue_len: int,
    max_batch: int,
    max_wait_ms: float,
    slo_ms: float,
    base_age: float,
    use_e2e: bool,
    use_adaptive: bool,
    use_corr: bool,
) -> None:
    p = GoodputAwarePolicy(
        max_batch=max_batch,
        max_wait_ms=max_wait_ms,
        slo_ms=slo_ms,
        use_e2e_estimate=use_e2e,
        use_adaptive_batch=use_adaptive,
        use_online_correction=use_corr,
    )
    ages = tuple(max(0.0, base_age - i * 1.5) for i in range(queue_len))
    deadlines: tuple[float | None, ...] = (slo_ms,) * queue_len
    state = QueueState(
        queue_len=queue_len,
        oldest_age_ms=ages[0],
        earliest_deadline_ms=slo_ms,
        ewma_arrival_rps=60.0,
        request_ages_ms=ages,
        request_deadlines_ms=deadlines,
    )
    d = p.should_dispatch(state, now=1.0)
    assert 0 <= d.target_batch_size <= max_batch
    assert d.wait_timeout_ms >= 0.0
    assert len(set(d.shed_indices)) == len(d.shed_indices)
    for idx in d.shed_indices:
        assert 0 <= idx < queue_len
    if len(d.shed_indices) == queue_len:
        assert not d.dispatch_now
        assert d.target_batch_size == 0
    elif d.dispatch_now:
        assert 1 <= d.target_batch_size <= (queue_len - len(d.shed_indices))
    else:
        assert d.wait_timeout_ms <= max_wait_ms + 1e-6
