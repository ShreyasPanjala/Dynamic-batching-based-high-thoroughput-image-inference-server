from __future__ import annotations

import json
from pathlib import Path

from dbserve.scheduling.base import DispatchDecision, QueueState


class SLOAwarePolicy:
    """Latency-model-driven, deadline-aware dynamic batching policy with load shedding.

    Models batch GPU execution latency as `gpu_ms(b) ≈ a + c * b`, calibrated from
    `benchmarks/profile_model.py` JSON output and refined online via an EWMA residual.
    """

    name = "slo_aware"

    def __init__(
        self,
        max_batch: int = 16,
        slo_ms: float = 50.0,
        safety_margin_ms: float = 2.0,
        intercept_ms: float = 1.5,
        slope_ms: float = 0.5,
        ewma_alpha: float = 0.15,
        profile_path: str | None = None,
    ) -> None:
        self.max_batch = max(1, max_batch)
        self.slo_ms = max(1.0, slo_ms)
        self.safety_margin_ms = max(0.0, safety_margin_ms)
        self.intercept_ms = intercept_ms
        self.slope_ms = slope_ms
        self.ewma_alpha = ewma_alpha
        self.residual_ewma_ms = 0.0
        self.ewma_gpu_ms = 0.0

        if profile_path:
            self.load_profile(profile_path)

    def load_profile(self, profile_path: str | Path) -> None:
        """Load linear latency model coefficients (a, c) from a profiled JSON file."""
        path = Path(profile_path)
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        fit = data.get("linear_fit", {})
        if "intercept_ms" in fit and "slope_ms" in fit:
            self.intercept_ms = float(fit["intercept_ms"])
            self.slope_ms = float(fit["slope_ms"])

    def predict_gpu_ms(self, batch_size: int) -> float:
        """Predict GPU execution time in milliseconds for a given batch size."""
        base = self.intercept_ms + self.slope_ms * max(1, batch_size)
        return max(0.1, base + self.residual_ewma_ms)

    def should_dispatch(self, state: QueueState, now: float) -> DispatchDecision:
        if state.queue_len <= 0:
            return DispatchDecision(dispatch_now=False, target_batch_size=1, wait_timeout_ms=0.0)

        # 1. Identify requests that already cannot meet their deadline even at batch_size=1
        shed_indices: list[int] = []
        viable_ages: list[float] = []
        viable_deadlines: list[float] = []
        min_exec_ms = self.predict_gpu_ms(1) + self.safety_margin_ms

        ages = state.request_ages_ms or (state.oldest_age_ms,) * state.queue_len
        deadlines = state.request_deadlines_ms or (state.earliest_deadline_ms,) * state.queue_len

        for idx, (age_ms, req_dl) in enumerate(zip(ages, deadlines, strict=True)):
            dl = req_dl if req_dl is not None else self.slo_ms
            if age_ms + min_exec_ms > dl:
                shed_indices.append(idx)
            else:
                viable_ages.append(age_ms)
                viable_deadlines.append(dl)

        if not viable_ages:
            return DispatchDecision(
                dispatch_now=False,
                target_batch_size=0,
                wait_timeout_ms=0.0,
                shed_indices=tuple(shed_indices),
                reason="slo_shed_all",
            )

        b = min(len(viable_ages), self.max_batch)
        # Earliest remaining slack = min(deadline_i - age_i) across the candidate batch
        slacks = [dl - age for age, dl in zip(viable_ages[:b], viable_deadlines[:b], strict=True)]
        min_slack_ms = min(slacks)

        # Rule (i): Batch reached maximum capacity
        if b >= self.max_batch:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=self.max_batch,
                shed_indices=tuple(shed_indices),
                reason="slo_max_batch",
            )

        pred_cur = self.predict_gpu_ms(b) + self.safety_margin_ms
        pred_next = self.predict_gpu_ms(b + 1) + self.safety_margin_ms

        # Rule (ii): Dispatching current batch now is at or past the earliest slack budget
        if pred_cur >= min_slack_ms:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=b,
                shed_indices=tuple(shed_indices),
                reason="slo_deadline_imminent",
            )

        # Rule (iii): Adding one more item would exceed the earliest slack budget
        if pred_next > min_slack_ms:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=b,
                shed_indices=tuple(shed_indices),
                reason="slo_next_would_violate",
            )

        # Otherwise wait up to the slack headroom remaining before pred_next would violate SLO
        headroom_ms = max(0.0, min_slack_ms - pred_next)
        return DispatchDecision(
            dispatch_now=False,
            target_batch_size=min(self.max_batch, b + 1),
            wait_timeout_ms=headroom_ms,
            shed_indices=tuple(shed_indices),
            reason="slo_wait",
        )

    def observe(self, batch_size: int, gpu_ms: float, e2e_ms: list[float]) -> None:
        """Refine online GPU time prediction using bounded EWMA of prediction residuals.

        Outliers (> 3x profiled baseline, e.g. cold-start jitter) are ignored and the
        residual is clamped relative to the offline profile so transient spikes cannot
        push predict_gpu_ms(1) above slo_ms and trigger a permanent load-shedding lockout.
        """
        base = max(0.5, self.intercept_ms + self.slope_ms * max(1, batch_size))
        if gpu_ms > 3.0 * base:
            return
        residual = max(-0.35 * base, min(gpu_ms - base, 0.5 * base))
        updated = self.ewma_alpha * residual + (1.0 - self.ewma_alpha) * self.residual_ewma_ms
        self.residual_ewma_ms = max(-0.35 * base, min(updated, 0.5 * base))
        self.ewma_gpu_ms = (
            gpu_ms
            if self.ewma_gpu_ms == 0.0
            else (self.ewma_alpha * gpu_ms + (1.0 - self.ewma_alpha) * self.ewma_gpu_ms)
        )
