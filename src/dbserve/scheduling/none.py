from __future__ import annotations

from dbserve.scheduling.base import DispatchDecision, QueueState


class NonePolicy:
    """Baseline sequential policy: always dispatches a single request immediately."""

    name = "none"

    def should_dispatch(self, state: QueueState, now: float) -> DispatchDecision:
        return DispatchDecision(
            dispatch_now=state.queue_len >= 1,
            target_batch_size=1,
            wait_timeout_ms=0.0,
            reason="none_single",
        )

    def observe(self, batch_size: int, gpu_ms: float, e2e_ms: list[float]) -> None:
        return None
