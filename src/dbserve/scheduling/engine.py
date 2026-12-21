from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from dbserve.metrics import (
    BATCH_SIZE_HIST,
    DEADLINE_MET_TOTAL,
    DEADLINE_MISSED_TOTAL,
    GPU_BATCH_MS,
    QUEUE_WAIT_MS,
    SHED_TOTAL,
    TIMEOUT_TOTAL,
    read_sm_clock_mhz,
)
from dbserve.scheduling.adaptive import AdaptivePolicy
from dbserve.scheduling.base import BatchPolicy, QueueState
from dbserve.scheduling.fixed import FixedPolicy
from dbserve.scheduling.goodput_aware import GoodputAwarePolicy
from dbserve.scheduling.none import NonePolicy
from dbserve.scheduling.slo_aware import SLOAwarePolicy


class InferenceBackend(Protocol):
    def infer(
        self, tensors: list[Any]
    ) -> tuple[list[dict[str, Any]], float] | list[dict[str, Any]]: ...


class LoadShedError(RuntimeError):
    """Raised when a request is proactively shed because its SLO deadline cannot be met."""


@dataclass
class Request:
    tensor: Any
    future: asyncio.Future[dict[str, Any]]
    enqueued: float
    arrival_ts: float = 0.0
    preprocess_ms: float = 0.0
    request_id: str | None = None
    deadline_ms: float | None = None
    cancelled: bool = False


def build_policy(
    mode: str,
    *,
    fixed_size: int = 8,
    max_batch: int = 16,
    max_wait_ms: float = 20.0,
    slo_ms: float = 50.0,
    slo_safety_margin_ms: float = 2.0,
    response_overhead_ms: float = 2.0,
    profile_path: str | None = None,
    expected_model: str | None = None,
    expected_precision: str | None = None,
    expected_device: str | None = None,
    expected_driver: str | None = None,
    expected_torch: str | None = None,
    strict_profile: bool = False,
    goodput_use_e2e_estimate: bool = True,
    goodput_use_adaptive_batch: bool = True,
    goodput_use_online_correction: bool = True,
    goodput_use_edf: bool = True,
    goodput_use_online_curve: bool = False,
    goodput_use_clock_regime: bool = False,
    goodput_use_exploration: bool = False,
    goodput_uncertainty_z: float = 0.0,
) -> BatchPolicy:
    """Instantiate a BatchPolicy from configuration parameters."""
    if mode == "none":
        return NonePolicy()
    if mode == "fixed":
        return FixedPolicy(fixed_size=fixed_size, max_batch=max_batch, max_wait_ms=max_wait_ms)
    if mode == "adaptive":
        return AdaptivePolicy(max_batch=max_batch, max_wait_ms=max_wait_ms)
    if mode == "slo_aware":
        return SLOAwarePolicy(
            max_batch=max_batch,
            slo_ms=slo_ms,
            safety_margin_ms=slo_safety_margin_ms,
            profile_path=profile_path,
        )
    if mode == "goodput_aware":
        return GoodputAwarePolicy(
            max_batch=max_batch,
            max_wait_ms=max_wait_ms,
            slo_ms=slo_ms,
            safety_margin_ms=slo_safety_margin_ms,
            response_overhead_ms=response_overhead_ms,
            profile_path=profile_path,
            expected_model=expected_model,
            expected_precision=expected_precision,
            expected_device=expected_device,
            expected_driver=expected_driver,
            expected_torch=expected_torch,
            strict_profile=strict_profile,
            use_e2e_estimate=goodput_use_e2e_estimate,
            use_adaptive_batch=goodput_use_adaptive_batch,
            use_online_correction=goodput_use_online_correction,
            use_edf=goodput_use_edf,
            use_online_curve=goodput_use_online_curve,
            use_clock_regime=goodput_use_clock_regime,
            use_exploration=goodput_use_exploration,
            uncertainty_z=goodput_uncertainty_z,
            clock_mhz_fn=read_sm_clock_mhz if goodput_use_clock_regime else None,
        )
    raise ValueError(
        "mode must be one of: 'none', 'fixed', 'adaptive', 'slo_aware', 'goodput_aware'"
    )


class Scheduler:
    """Asynchronous Dynamic Batching Scheduler with pluggable BatchPolicy."""

    def __init__(
        self,
        model: Any,
        mode: str = "none",
        fixed_size: int = 8,
        max_batch: int = 16,
        max_wait_ms: float = 20.0,
        max_queue: int = 512,
        slo_ms: float = 50.0,
        slo_safety_margin_ms: float = 2.0,
        response_overhead_ms: float = 2.0,
        profile_path: str | None = None,
        policy: BatchPolicy | None = None,
        clock: Callable[[], float] | None = None,
        strict_profile: bool = False,
        expected_driver: str | None = None,
        expected_torch: str | None = None,
        goodput_use_e2e_estimate: bool = True,
        goodput_use_adaptive_batch: bool = True,
        goodput_use_online_correction: bool = True,
        goodput_use_edf: bool = True,
        goodput_use_online_curve: bool = False,
        goodput_use_clock_regime: bool = False,
        goodput_use_exploration: bool = False,
        goodput_uncertainty_z: float = 0.0,
    ) -> None:
        resolved_profile = profile_path
        if resolved_profile is None and mode in ("slo_aware", "goodput_aware"):
            model_name = getattr(model, "model_name", None)
            if model_name:
                candidate = Path("configs") / "profiles" / f"{model_name}.json"
                if candidate.exists():
                    resolved_profile = str(candidate)

        self.policy: BatchPolicy = policy or build_policy(
            mode,
            fixed_size=fixed_size,
            max_batch=max_batch,
            max_wait_ms=max_wait_ms,
            slo_ms=slo_ms,
            slo_safety_margin_ms=slo_safety_margin_ms,
            response_overhead_ms=response_overhead_ms,
            profile_path=resolved_profile,
            expected_model=getattr(model, "model_name", None),
            expected_precision=getattr(model, "precision", None),
            expected_device=str(getattr(model, "device", "")) or None,
            expected_driver=expected_driver,
            expected_torch=expected_torch,
            strict_profile=strict_profile,
            goodput_use_e2e_estimate=goodput_use_e2e_estimate,
            goodput_use_adaptive_batch=goodput_use_adaptive_batch,
            goodput_use_online_correction=goodput_use_online_correction,
            goodput_use_edf=goodput_use_edf,
            goodput_use_online_curve=goodput_use_online_curve,
            goodput_use_clock_regime=goodput_use_clock_regime,
            goodput_use_exploration=goodput_use_exploration,
            goodput_uncertainty_z=goodput_uncertainty_z,
        )
        self.model = model
        self.mode = mode
        self.fixed_size = fixed_size
        self.max_batch = max(1, max_batch)
        self.max_queue = max(1, max_queue)
        self.wait = max_wait_ms / 1000.0
        self.slo_ms = slo_ms
        self.response_overhead_ms = response_overhead_ms
        self._clock: Callable[[], float] = clock or time.perf_counter
        self.queue: asyncio.Queue[Request] = asyncio.Queue(maxsize=self.max_queue)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.task: asyncio.Task[None] | None = None
        self.total = 0
        self.batches = 0
        self.batch_hist: dict[int, int] = {}
        self.shed_total = 0
        self.timeout_total = 0
        self.cancelled_total = 0
        self.deadline_met_total = 0
        self.deadline_missed_total = 0
        self.closed = False
        self._pending: deque[Request] = deque()
        self._in_flight: asyncio.Future[Any] | None = None
        self._last_arrival: float | None = None
        self.ewma_arrival_rps: float = 0.0
        self.ewma_gpu_ms: float = 0.0

    async def start(self) -> None:
        """Start the background batching worker."""
        self.task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        """Gracefully stop the worker, drain in-flight batches, and reject pending requests."""
        self.closed = True
        if self._in_flight is not None and not self._in_flight.done():
            with contextlib.suppress(Exception):
                await self._in_flight

        if self.task:
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task

        while self._pending:
            item = self._pending.popleft()
            if not item.future.done():
                item.future.set_exception(RuntimeError("Server shutting down"))

        while not self.queue.empty():
            item = self.queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(RuntimeError("Server shutting down"))
        self.executor.shutdown(wait=True)

    def _effective_arrival_rps(self, now: float) -> float:
        """Decay EWMA arrival rate during idle periods so cold singletons do not wait."""
        if self._last_arrival is None:
            return 0.0
        idle_s = now - self._last_arrival
        if idle_s > max(0.2, 5.0 * self.wait):
            return 0.0
        return self.ewma_arrival_rps

    async def submit(
        self,
        tensor: Any,
        *,
        preprocess_ms: float = 0.0,
        request_id: str | None = None,
        timeout_ms: float | None = None,
        deadline_ms: float | None = None,
        arrival_ts: float | None = None,
    ) -> dict[str, Any]:
        """Submit a preprocessed tensor to the inference queue with optional timeout/deadline."""
        if self.closed:
            raise RuntimeError("Server is shutting down")
        loop = asyncio.get_running_loop()
        now = self._clock()
        eff_arrival = arrival_ts if arrival_ts is not None else now

        if self._last_arrival is not None:
            dt = max(now - self._last_arrival, 1e-4)
            if dt > 1.0:
                self.ewma_arrival_rps = 1.0 / dt
            else:
                inst_rps = 1.0 / dt
                self.ewma_arrival_rps = 0.25 * inst_rps + 0.75 * self.ewma_arrival_rps
        self._last_arrival = now

        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        item = Request(
            tensor=tensor,
            future=fut,
            enqueued=now,
            arrival_ts=eff_arrival,
            preprocess_ms=preprocess_ms,
            request_id=request_id,
            deadline_ms=deadline_ms,
        )
        self.queue.put_nowait(item)

        try:
            if timeout_ms is not None and timeout_ms > 0:
                return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_ms / 1000.0)
            return await fut
        except TimeoutError:
            item.cancelled = True
            self.timeout_total += 1
            TIMEOUT_TOTAL.inc()
            if not fut.done():
                fut.cancel()
            raise
        except asyncio.CancelledError:
            item.cancelled = True
            self.cancelled_total += 1
            if not fut.done():
                fut.cancel()
            raise

    def _target(self, pending: int) -> int:
        """Compatibility helper exposing instantaneous target batch size."""
        if self.mode == "none":
            return 1
        if self.mode == "fixed":
            return min(self.fixed_size, self.max_batch)
        if pending <= 2:
            return 1
        if pending <= 8:
            return min(8, self.max_batch)
        return self.max_batch

    async def _next_active(self, timeout: float | None = None) -> Request | None:
        """Pop the next non-cancelled request, optionally waiting up to `timeout` seconds."""
        while True:
            if timeout is None:
                item = await self.queue.get()
            else:
                if timeout <= 0:
                    return None
                try:
                    item = await asyncio.wait_for(self.queue.get(), timeout=timeout)
                except TimeoutError:
                    return None
            if not item.cancelled and not item.future.done():
                return item

    def _pop_nowait_active(self) -> Request | None:
        while not self.queue.empty():
            try:
                item = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                return None
            if not item.cancelled and not item.future.done():
                return item
        return None

    async def _execute_batch(self, batch: list[Request]) -> None:
        """Execute a gathered batch on the single worker thread and resolve futures."""
        active_batch = [r for r in batch if not r.cancelled and not r.future.done()]
        if not active_batch:
            return

        loop = asyncio.get_running_loop()
        start = self._clock()
        try:
            if hasattr(self.model, "infer_timed"):
                exec_fut = loop.run_in_executor(
                    self.executor,
                    self.model.infer_timed,
                    [r.tensor for r in active_batch],
                )
                self._in_flight = exec_fut
                results, timings = await exec_fut
                self._in_flight = None
                end = self._clock()
                server_batch_ms = timings.get("server_batch_ms", round((end - start) * 1000.0, 3))
                gpu_time_ms = timings.get("gpu_ms", server_batch_ms)
                h2d_ms = timings.get("h2d_ms", 0.0)
                post_ms = timings.get("postprocess_ms", 0.0)
            else:
                exec_fut = loop.run_in_executor(
                    self.executor,
                    self.model.infer,
                    [r.tensor for r in active_batch],
                )
                self._in_flight = exec_fut
                infer_out = await exec_fut
                self._in_flight = None
                end = self._clock()
                server_batch_ms = round((end - start) * 1000.0, 3)
                h2d_ms = 0.0
                post_ms = 0.0
                if isinstance(infer_out, tuple) and len(infer_out) == 2:
                    results, gpu_time_ms = infer_out
                else:
                    results = infer_out
                    gpu_time_ms = server_batch_ms

            self.total += len(active_batch)
            self.batches += 1
            self.batch_hist[len(active_batch)] = self.batch_hist.get(len(active_batch), 0) + 1
            BATCH_SIZE_HIST.observe(len(active_batch))
            GPU_BATCH_MS.observe(gpu_time_ms)
            self.ewma_gpu_ms = (
                gpu_time_ms
                if self.ewma_gpu_ms == 0.0
                else (0.2 * gpu_time_ms + 0.8 * self.ewma_gpu_ms)
            )
            e2e_ms = [(end - r.arrival_ts) * 1000.0 for r in active_batch]
            if isinstance(self.policy, GoodputAwarePolicy):
                self.policy.observe_stages(
                    len(active_batch),
                    h2d_ms=h2d_ms,
                    gpu_ms=gpu_time_ms,
                    postprocess_ms=post_ms,
                    server_batch_ms=server_batch_ms,
                    e2e_ms=e2e_ms,
                    now=end,
                )
            elif hasattr(self.policy, "observe_stages"):
                self.policy.observe_stages(
                    len(active_batch),
                    h2d_ms=h2d_ms,
                    gpu_ms=gpu_time_ms,
                    postprocess_ms=post_ms,
                    server_batch_ms=server_batch_ms,
                    e2e_ms=e2e_ms,
                )
            else:
                self.policy.observe(len(active_batch), gpu_time_ms, e2e_ms)

            for r, pred in zip(active_batch, results, strict=True):
                if not r.future.done() and not r.cancelled:
                    queue_ms = round((start - r.enqueued) * 1000.0, 3)
                    QUEUE_WAIT_MS.observe(queue_ms)
                    server_total_ms = round(r.preprocess_ms + queue_ms + server_batch_ms, 3)
                    eff_dl = r.deadline_ms if r.deadline_ms is not None else self.slo_ms
                    if server_total_ms <= eff_dl:
                        self.deadline_met_total += 1
                        DEADLINE_MET_TOTAL.inc()
                    else:
                        self.deadline_missed_total += 1
                        DEADLINE_MISSED_TOTAL.inc()
                    r.future.set_result(
                        {
                            **pred,
                            "batch_size": len(active_batch),
                            "preprocess_ms": round(r.preprocess_ms, 3),
                            "queue_ms": queue_ms,
                            "h2d_ms": h2d_ms,
                            "gpu_batch_ms": gpu_time_ms,
                            "postprocess_ms": post_ms,
                            "server_batch_ms": server_batch_ms,
                            "server_total_ms": server_total_ms,
                            "request_id": r.request_id,
                        }
                    )
        except Exception as exc:
            self._in_flight = None
            for r in active_batch:
                if not r.future.done():
                    r.future.set_exception(exc)

    async def _worker(self) -> None:
        """Core policy-driven batch aggregation and dispatch loop."""
        pending = self._pending
        while not self.closed:
            if not pending:
                first = await self._next_active()
                if first is None:
                    continue
                pending.append(first)

            # Greedily drain any immediately available items from the queue
            while (nxt := self._pop_nowait_active()) is not None:
                pending.append(nxt)

            # Drop any items cancelled while waiting
            kept_active = deque(r for r in pending if not r.cancelled and not r.future.done())
            pending.clear()
            pending.extend(kept_active)
            if not pending:
                continue

            now = self._clock()
            if isinstance(self.policy, GoodputAwarePolicy) or self.mode == "goodput_aware":
                ages_ms = tuple(
                    max(0.0, (now - (r.arrival_ts or r.enqueued)) * 1000.0) for r in pending
                )
            else:
                ages_ms = tuple(max(0.0, (now - r.enqueued) * 1000.0) for r in pending)
            deadlines_ms = tuple(r.deadline_ms for r in pending)
            earliest_dl = min(
                (dl if (dl is not None and dl > 0.0) else self.slo_ms) for dl in deadlines_ms
            )
            state = QueueState(
                queue_len=len(pending),
                oldest_age_ms=ages_ms[0],
                earliest_deadline_ms=earliest_dl,
                ewma_arrival_rps=self._effective_arrival_rps(now),
                request_ages_ms=ages_ms,
                request_deadlines_ms=deadlines_ms,
            )

            decision = self.policy.should_dispatch(state, now)

            pending_list = list(pending)
            shed_set = set(decision.shed_indices)
            selected_batch: list[Request] = []
            selected_set: set[int] = set()

            if decision.dispatch_now and decision.selected_indices:
                cap = max(1, min(decision.target_batch_size, self.max_batch))
                for orig_idx in decision.selected_indices[:cap]:
                    if (
                        0 <= orig_idx < len(pending_list)
                        and orig_idx not in shed_set
                        and orig_idx not in selected_set
                    ):
                        selected_batch.append(pending_list[orig_idx])
                        selected_set.add(orig_idx)

            kept: deque[Request] = deque()
            for idx, req in enumerate(pending_list):
                if idx in shed_set and idx not in selected_set:
                    self.shed_total += 1
                    self.deadline_missed_total += 1
                    SHED_TOTAL.inc()
                    DEADLINE_MISSED_TOTAL.inc()
                    if not req.future.done():
                        req.future.set_exception(
                            LoadShedError("Request shed: SLO deadline cannot be met")
                        )
                elif idx not in selected_set:
                    kept.append(req)
            pending.clear()
            pending.extend(kept)

            if selected_batch:
                await self._execute_batch(selected_batch)
                continue

            if not pending:
                continue

            if decision.dispatch_now:
                take = min(len(pending), max(1, min(decision.target_batch_size, self.max_batch)))
                batch = [pending.popleft() for _ in range(take)]
                await self._execute_batch(batch)
                continue

            # Wait up to policy wait_timeout_ms for another arrival
            wait_s = max(0.0, decision.wait_timeout_ms / 1000.0)
            if wait_s <= 0.0:
                take = min(len(pending), max(1, min(decision.target_batch_size, self.max_batch)))
                batch = [pending.popleft() for _ in range(take)]
                await self._execute_batch(batch)
                continue

            arrived = await self._next_active(timeout=wait_s)
            if arrived is not None:
                pending.append(arrived)
            elif pending:
                # Timeout reached while waiting: dispatch current pending batch immediately
                take = min(len(pending), max(1, min(decision.target_batch_size, self.max_batch)))
                batch = [pending.popleft() for _ in range(take)]
                await self._execute_batch(batch)
