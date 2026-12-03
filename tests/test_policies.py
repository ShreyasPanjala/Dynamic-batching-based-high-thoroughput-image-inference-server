from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from dbserve.scheduling.adaptive import AdaptivePolicy
from dbserve.scheduling.base import QueueState
from dbserve.scheduling.engine import LoadShedError, Scheduler
from dbserve.scheduling.fixed import FixedPolicy
from dbserve.scheduling.none import NonePolicy
from dbserve.scheduling.slo_aware import SLOAwarePolicy


class DeterministicFakeModel:
    def __init__(self, delay_per_item_ms: float = 1.0, base_ms: float = 2.0) -> None:
        self.delay_per_item_ms = delay_per_item_ms
        self.base_ms = base_ms
        self.dispatched_batches: list[list[int]] = []

    def infer(self, tensors: list[int]) -> tuple[list[dict[str, object]], float]:
        self.dispatched_batches.append(list(tensors))
        sim_ms = self.base_ms + self.delay_per_item_ms * len(tensors)
        time.sleep(sim_ms / 1000.0)
        return ([{"class_id": i, "label": f"item_{i}"} for i in tensors], round(sim_ms, 3))


def test_none_policy_always_one() -> None:
    p = NonePolicy()
    d = p.should_dispatch(QueueState(10, 5.0, 50.0, 100.0), now=1.0)
    assert d.dispatch_now is True
    assert d.target_batch_size == 1


def test_fixed_policy_invariants() -> None:
    p = FixedPolicy(fixed_size=8, max_batch=6, max_wait_ms=20.0)
    # Below target and below wait -> waits remaining time
    d1 = p.should_dispatch(QueueState(3, 5.0, 50.0, 10.0), now=1.0)
    assert d1.dispatch_now is False
    assert pytest.approx(d1.wait_timeout_ms, rel=1e-3) == 15.0

    # At capped target (6) -> dispatches immediately
    d2 = p.should_dispatch(QueueState(6, 1.0, 50.0, 10.0), now=1.0)
    assert d2.dispatch_now is True
    assert d2.target_batch_size == 6

    # Timeout expired -> dispatches partial batch
    d3 = p.should_dispatch(QueueState(2, 20.0, 50.0, 10.0), now=1.0)
    assert d3.dispatch_now is True
    assert d3.target_batch_size == 2


def test_adaptive_policy_ewma_prevents_staggered_collapse() -> None:
    p = AdaptivePolicy(max_batch=16, max_wait_ms=20.0, arrival_threshold_rps=25.0)
    # Cold isolated request: dispatches immediately as BS=1
    cold = p.should_dispatch(QueueState(1, 0.0, 50.0, ewma_arrival_rps=2.0), now=1.0)
    assert cold.dispatch_now is True
    assert cold.target_batch_size == 1

    # Active staggered stream (qsize=1 at dequeue, ewma=200 rps): waits to coalesce!
    warm = p.should_dispatch(QueueState(1, 0.0, 50.0, ewma_arrival_rps=200.0), now=1.0)
    assert warm.dispatch_now is False
    assert warm.target_batch_size == 8
    assert warm.wait_timeout_ms > 0.0


def test_slo_aware_policy_dispatch_and_load_shed(tmp_path: Path) -> None:
    prof = tmp_path / "profile.json"
    prof.write_text(
        json.dumps({"linear_fit": {"intercept_ms": 2.0, "slope_ms": 1.0}}),
        encoding="utf-8",
    )
    p = SLOAwarePolicy(
        max_batch=8,
        slo_ms=20.0,
        safety_margin_ms=2.0,
        profile_path=str(prof),
    )
    # b=1 pred = 3.0 + 2.0 = 5.0 ms; b=2 pred = 4.0 + 2.0 = 6.0 ms -> can wait
    d_wait = p.should_dispatch(
        QueueState(
            queue_len=1,
            oldest_age_ms=1.0,
            earliest_deadline_ms=20.0,
            ewma_arrival_rps=50.0,
            request_ages_ms=(1.0,),
            request_deadlines_ms=(20.0,),
        ),
        now=1.0,
    )
    assert d_wait.dispatch_now is False
    assert not d_wait.shed_indices

    # Oldest request already aged 18 ms: 18 + (3 + 2) = 23 > 20 -> must shed index 0!
    d_shed = p.should_dispatch(
        QueueState(
            queue_len=2,
            oldest_age_ms=18.0,
            earliest_deadline_ms=20.0,
            ewma_arrival_rps=50.0,
            request_ages_ms=(18.0, 1.0),
            request_deadlines_ms=(20.0, 20.0),
        ),
        now=1.0,
    )
    assert d_shed.shed_indices == (0,)

    # Online EWMA refinement adjusts predicted GPU latency
    before = p.predict_gpu_ms(4)
    p.observe(batch_size=4, gpu_ms=12.0, e2e_ms=[14.0] * 4)
    assert p.predict_gpu_ms(4) > before

    # Cold-start outlier (> 3x baseline) must not trigger permanent shed lockout
    p.observe(batch_size=1, gpu_ms=500.0, e2e_ms=[505.0])
    assert p.predict_gpu_ms(1) < 10.0


@pytest.mark.asyncio
async def test_property_fifo_and_exact_once_across_all_modes() -> None:
    for mode in ("none", "fixed", "adaptive", "slo_aware"):
        model = DeterministicFakeModel(delay_per_item_ms=0.5, base_ms=1.0)
        s = Scheduler(
            model,
            mode=mode,
            fixed_size=4,
            max_batch=6,
            max_wait_ms=15.0,
            slo_ms=200.0,
        )
        await s.start()
        try:
            tasks = [asyncio.create_task(s.submit(i)) for i in range(18)]
            results = await asyncio.gather(*tasks)
        finally:
            await s.stop()

        # Every request gets its exact matching prediction and never exceeds max_batch
        assert len(results) == 18
        for idx, res in enumerate(results):
            assert res["class_id"] == idx
            assert 1 <= res["batch_size"] <= 6

        # FIFO preserved across dispatched batches
        flat = [item for batch in model.dispatched_batches for item in batch]
        assert flat == list(range(18))


@pytest.mark.asyncio
async def test_regression_adaptive_staggered_arrivals_coalesce() -> None:
    model = DeterministicFakeModel(delay_per_item_ms=1.0, base_ms=5.0)
    s = Scheduler(model, mode="adaptive", max_batch=16, max_wait_ms=30.0)
    await s.start()
    try:
        tasks = []
        for i in range(12):
            tasks.append(asyncio.create_task(s.submit(i)))
            await asyncio.sleep(0.002)
        results = await asyncio.gather(*tasks)
    finally:
        await s.stop()

    batch_sizes = [r["batch_size"] for r in results]
    assert max(batch_sizes) > 1
    assert s.batches < 12


@pytest.mark.asyncio
async def test_slo_aware_overload_sheds_expired_requests(tmp_path: Path) -> None:
    prof = tmp_path / "slow_prof.json"
    prof.write_text(
        json.dumps({"linear_fit": {"intercept_ms": 15.0, "slope_ms": 2.0}}),
        encoding="utf-8",
    )
    model = DeterministicFakeModel(delay_per_item_ms=2.0, base_ms=15.0)
    s = Scheduler(
        model,
        mode="slo_aware",
        max_batch=4,
        slo_ms=25.0,
        slo_safety_margin_ms=2.0,
        profile_path=str(prof),
    )
    await s.start()
    try:
        # First request occupies GPU for ~17 ms; second has tight 10 ms deadline -> cannot meet SLO
        t1 = asyncio.create_task(s.submit(1, deadline_ms=50.0))
        t2 = asyncio.create_task(s.submit(2, deadline_ms=10.0))
        r1 = await t1
        assert r1["class_id"] == 1
        with pytest.raises(LoadShedError):
            await t2
        assert s.shed_total >= 1
    finally:
        await s.stop()


@pytest.mark.asyncio
async def test_scheduler_cancellation_and_idle_decay() -> None:
    fake_now = [100.0]

    def clock() -> float:
        return fake_now[0]

    model = DeterministicFakeModel(delay_per_item_ms=1.0, base_ms=10.0)
    s = Scheduler(model, mode="adaptive", max_batch=8, max_wait_ms=20.0, clock=clock)
    await s.start()
    try:
        # Rapid arrivals raise ewma_arrival_rps
        t1 = asyncio.create_task(s.submit(1))
        fake_now[0] += 0.005
        t2 = asyncio.create_task(s.submit(2))
        await asyncio.gather(t1, t2)
        assert s._effective_arrival_rps(fake_now[0]) > 0.0

        # After idle gap (> 200ms), arrival rate decays to 0
        fake_now[0] += 0.5
        assert s._effective_arrival_rps(fake_now[0]) == 0.0

        # Cancelled submit increments cancelled_total
        t3 = asyncio.create_task(s.submit(3))
        await asyncio.sleep(0)
        t3.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t3
    finally:
        await s.stop()
