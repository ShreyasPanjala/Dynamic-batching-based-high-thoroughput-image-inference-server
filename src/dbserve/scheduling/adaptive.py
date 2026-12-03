from __future__ import annotations

from dbserve.scheduling.base import DispatchDecision, QueueState


class AdaptivePolicy:
    """Queue-pressure + arrival-rate EWMA dynamic batching policy."""

    name = "adaptive"

    def __init__(
        self,
        max_batch: int = 16,
        max_wait_ms: float = 20.0,
        arrival_threshold_rps: float = 25.0,
    ) -> None:
        self.max_batch = max(1, max_batch)
        self.max_wait_ms = max(0.0, max_wait_ms)
        self.arrival_threshold_rps = arrival_threshold_rps

    def target_for_queue(self, pending: int, ewma_arrival_rps: float = 0.0) -> int:
        """Determine target batch size from instantaneous queue depth and arrival rate EWMA.

        Fix for historical staggered-arrival collapse: previously, `_target(1 + qsize)`
        returned 1 whenever `qsize == 0` at dequeue time, causing staggered arrivals
        (e.g., 1 request every 2 ms) to dispatch immediately as batch size 1 instead of
        waiting up to `max_wait_ms`. Using the recent arrival-rate EWMA predicts active
        traffic and elevates the target above 1 so concurrent streams coalesce cleanly.
        """
        if pending > 8:
            return self.max_batch
        if pending > 2:
            return min(8, self.max_batch)
        if ewma_arrival_rps >= self.arrival_threshold_rps and self.max_wait_ms > 0:
            return min(8, self.max_batch)
        return 1

    def should_dispatch(self, state: QueueState, now: float) -> DispatchDecision:
        if state.queue_len <= 0:
            return DispatchDecision(dispatch_now=False, target_batch_size=1, wait_timeout_ms=0.0)

        target = self.target_for_queue(state.queue_len, state.ewma_arrival_rps)
        if state.queue_len >= target:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=target,
                reason="adaptive_target_reached",
            )
        if state.oldest_age_ms >= self.max_wait_ms:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=min(state.queue_len, target),
                reason="adaptive_timeout",
            )
        remaining_ms = max(0.0, self.max_wait_ms - state.oldest_age_ms)
        return DispatchDecision(
            dispatch_now=False,
            target_batch_size=target,
            wait_timeout_ms=remaining_ms,
            reason="adaptive_wait",
        )

    def observe(self, batch_size: int, gpu_ms: float, e2e_ms: list[float]) -> None:
        return None
