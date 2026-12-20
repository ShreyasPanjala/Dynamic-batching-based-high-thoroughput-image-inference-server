from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AdmissionSnapshot:
    """Point-in-time snapshot of admission controller counters."""

    inflight: int
    preprocess_inflight: int
    max_outstanding: int
    max_preprocess_inflight: int
    accepted_total: int
    rejected_total: int


class AdmissionController:
    """Cooperative bounded admission controller across ingress, preprocess, queue, and inference.

    Single-threaded asyncio executes synchronous acquire/release calls atomically without
    locks. Callers must always pair a successful `try_acquire()` with `release()` in a
    `finally` block.
    """

    def __init__(
        self,
        max_outstanding: int,
        max_preprocess_inflight: int | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.max_outstanding = max(1, max_outstanding)
        self.max_preprocess_inflight = max(
            1, max_preprocess_inflight if max_preprocess_inflight is not None else max_outstanding
        )
        self.inflight = 0
        self.preprocess_inflight = 0
        self.accepted_total = 0
        self.rejected_total = 0

    def try_acquire(self) -> bool:
        """Reserve one global outstanding slot before preprocessing or queueing."""
        if not self.enabled:
            self.inflight += 1
            self.accepted_total += 1
            return True
        if self.inflight >= self.max_outstanding:
            self.rejected_total += 1
            return False
        self.inflight += 1
        self.accepted_total += 1
        return True

    def release(self) -> None:
        """Release a previously reserved global outstanding slot."""
        if self.inflight > 0:
            self.inflight -= 1

    def try_acquire_preprocess(self) -> bool:
        """Reserve a preprocessing slot so CPU decoding cannot pile up unbounded memory."""
        if not self.enabled:
            self.preprocess_inflight += 1
            return True
        if self.preprocess_inflight >= self.max_preprocess_inflight:
            self.rejected_total += 1
            return False
        self.preprocess_inflight += 1
        return True

    def release_preprocess(self) -> None:
        """Release a previously reserved preprocessing slot."""
        if self.preprocess_inflight > 0:
            self.preprocess_inflight -= 1

    def snapshot(self) -> AdmissionSnapshot:
        return AdmissionSnapshot(
            inflight=self.inflight,
            preprocess_inflight=self.preprocess_inflight,
            max_outstanding=self.max_outstanding,
            max_preprocess_inflight=self.max_preprocess_inflight,
            accepted_total=self.accepted_total,
            rejected_total=self.rejected_total,
        )
