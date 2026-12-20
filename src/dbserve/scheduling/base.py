from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class QueueState:
    """Snapshot of the scheduler queue passed to a BatchPolicy."""

    queue_len: int
    oldest_age_ms: float
    earliest_deadline_ms: float | None
    ewma_arrival_rps: float
    request_ages_ms: tuple[float, ...] = ()
    request_deadlines_ms: tuple[float | None, ...] = ()


@dataclass(frozen=True)
class DispatchDecision:
    """Decision returned by BatchPolicy.should_dispatch."""

    dispatch_now: bool
    target_batch_size: int
    wait_timeout_ms: float = 0.0
    shed_indices: tuple[int, ...] = ()
    selected_indices: tuple[int, ...] = ()
    reason: str = ""


class BatchPolicy(Protocol):
    """Protocol implemented by all batch scheduling policies."""

    name: str

    def should_dispatch(self, state: QueueState, now: float) -> DispatchDecision:
        """Decide whether to dispatch a batch immediately, wait, or shed overloaded items."""
        ...

    def observe(self, batch_size: int, gpu_ms: float, e2e_ms: list[float]) -> None:
        """Feed back observed batch execution time and end-to-end latencies."""
        ...
