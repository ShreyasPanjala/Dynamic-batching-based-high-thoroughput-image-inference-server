from __future__ import annotations

from dbserve.scheduling.base import DispatchDecision, QueueState


class FixedPolicy:
    """Static dynamic batching: accumulates up to fixed_size (capped by max_batch) or max_wait_ms."""

    name = "fixed"

    def __init__(self, fixed_size: int = 8, max_batch: int = 16, max_wait_ms: float = 20.0) -> None:
        self.fixed_size = max(1, fixed_size)
        self.max_batch = max(1, max_batch)
        self.max_wait_ms = max(0.0, max_wait_ms)

    def should_dispatch(self, state: QueueState, now: float) -> DispatchDecision:
        if state.queue_len <= 0:
            return DispatchDecision(dispatch_now=False, target_batch_size=1, wait_timeout_ms=0.0)

        target = min(self.fixed_size, self.max_batch)
        if state.queue_len >= target:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=target,
                reason="fixed_full",
            )
        if state.oldest_age_ms >= self.max_wait_ms:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=min(state.queue_len, target),
                reason="fixed_timeout",
            )
        remaining_ms = max(0.0, self.max_wait_ms - state.oldest_age_ms)
        return DispatchDecision(
            dispatch_now=False,
            target_batch_size=target,
            wait_timeout_ms=remaining_ms,
            reason="fixed_wait",
        )

    def observe(self, batch_size: int, gpu_ms: float, e2e_ms: list[float]) -> None:
        return None
