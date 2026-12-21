from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dbserve.scheduling.base import DispatchDecision, QueueState

logger = logging.getLogger("dbserve")


@dataclass
class _BatchStat:
    count: int = 0
    ewma_ms: float = 0.0
    ewma_var_ms: float = 0.0


def _clock_regime(sm_clock_mhz: float | None) -> str:
    """Bucket observed SM clock into coarse operating regimes."""
    if sm_clock_mhz is None or sm_clock_mhz <= 0.0:
        return "unknown"
    if sm_clock_mhz < 900.0:
        return "low"
    if sm_clock_mhz < 1800.0:
        return "mid"
    return "boost"


class GoodputAwarePolicy:
    """End-to-end goodput-aware dynamic batching policy.

    Unlike GPU-only SLO heuristics, `goodput_aware` models full remaining server latency:
        est_batch_ms(b) = h2d_ms(b) + gpu_ms(b) + postprocess_ms(b)
        est_finish_ms(b) = est_batch_ms(b) + response_overhead_ms + safety_margin_ms

    Request ages are tracked from API ingress (including preprocessing and queue wait)
    using a monotonic clock. The policy:
      1. Sheds requests that cannot meet their deadline even at batch_size=1.
      2. Selects the largest feasible batch size `b` within remaining deadlines of all
         included requests (reducing `b` when a larger batch would cause violations).
      3. Optionally orders viable candidates by Earliest Deadline First (EDF) to avoid
         head-of-line blocking under heterogeneous per-request deadlines.
      4. Uses piecewise linear interpolation of measured model/precision/hardware profiles
         and warns (or raises in strict mode) when profile metadata does not match.
      5. Adapts to sustained GPU performance drift via bounded EWMA residual correction
         with sustained-shift detection, time-based decay during stalls, and controlled
         single-request recovery probes so it can never enter a permanent shedding lockout.
    """

    name = "goodput_aware"

    def __init__(
        self,
        max_batch: int = 32,
        max_wait_ms: float = 20.0,
        slo_ms: float = 80.0,
        safety_margin_ms: float = 2.0,
        response_overhead_ms: float = 2.0,
        intercept_ms: float = 1.5,
        slope_ms: float = 0.5,
        stage_overhead_ms: float = 1.5,
        ewma_alpha: float = 0.2,
        profile_path: str | None = None,
        *,
        expected_model: str | None = None,
        expected_precision: str | None = None,
        expected_device: str | None = None,
        expected_driver: str | None = None,
        expected_torch: str | None = None,
        strict_profile: bool = False,
        use_e2e_estimate: bool = True,
        use_adaptive_batch: bool = True,
        use_online_correction: bool = True,
        use_edf: bool = True,
        use_online_curve: bool = False,
        use_clock_regime: bool = False,
        use_exploration: bool = False,
        uncertainty_z: float = 0.0,
        explore_min_samples: int = 3,
        explore_interval_ms: float = 150.0,
        explore_headroom_ms: float = 6.0,
        clock_mhz_fn: Callable[[], float | None] | None = None,
        probe_interval_ms: float = 500.0,
        residual_decay_half_life_ms: float = 2000.0,
    ) -> None:
        self.max_batch = max(1, max_batch)
        self.max_wait_ms = max(0.0, max_wait_ms)
        self.slo_ms = max(1.0, slo_ms)
        self.safety_margin_ms = max(0.0, safety_margin_ms)
        self.response_overhead_ms = max(0.0, response_overhead_ms)
        self.intercept_ms = max(0.0, intercept_ms)
        self.slope_ms = max(0.0, slope_ms)
        self.stage_overhead_ms = max(0.0, stage_overhead_ms)
        self.ewma_alpha = max(0.01, min(1.0, ewma_alpha))
        self.strict_profile = strict_profile

        # Ablation & scheduling flags (v2 features default False to preserve v1 baseline exactly)
        self.use_e2e_estimate = use_e2e_estimate
        self.use_adaptive_batch = use_adaptive_batch
        self.use_online_correction = use_online_correction
        self.use_edf = use_edf
        self.use_online_curve = use_online_curve
        self.use_clock_regime = use_clock_regime
        self.use_exploration = use_exploration
        self.uncertainty_z = max(0.0, uncertainty_z)
        self.explore_min_samples = max(1, explore_min_samples)
        self.explore_interval_ms = max(10.0, explore_interval_ms)
        self.explore_headroom_ms = max(0.0, explore_headroom_ms)
        self._clock_mhz_fn = clock_mhz_fn
        self._cached_regime: str = "unknown"
        self._cached_regime_ts: float = -1.0

        # Online per-batch & clock-regime statistics (v2)
        self._global_batch_stats: dict[int, _BatchStat] = {}
        self._regime_batch_stats: dict[tuple[str, int], _BatchStat] = {}
        self.explore_total: int = 0
        self._last_explore_ts: float | None = None

        # Recovery probe & time-based decay controls (prevents permanent load-shedding lockout)
        self.probe_interval_ms = max(50.0, probe_interval_ms)
        self.residual_decay_half_life_ms = max(100.0, residual_decay_half_life_ms)
        self.probe_total: int = 0
        self._last_observe_ts: float | None = None
        self._last_probe_ts: float | None = None

        # Measured profile curves: sorted (batch_size, ms)
        self._gpu_curve: list[tuple[int, float]] = []
        self._server_batch_curve: list[tuple[int, float]] = []
        self.profile_metadata: dict[str, Any] = {}
        self.profile_matched: bool = False
        self.profile_mismatch_reasons: list[str] = []

        # Online drift tracking
        self.residual_ewma_ms: float = 0.0
        self.observed_overhead_ewma_ms: float = stage_overhead_ms
        self.ewma_gpu_ms: float = 0.0
        self._consecutive_high_shifts: int = 0
        self._drift_threshold_count: int = 3

        if profile_path:
            self.load_profile(
                profile_path,
                expected_model=expected_model,
                expected_precision=expected_precision,
                expected_device=expected_device,
                expected_driver=expected_driver,
                expected_torch=expected_torch,
                strict=strict_profile,
            )

    def load_profile(
        self,
        profile_path: str | Path,
        *,
        expected_model: str | None = None,
        expected_precision: str | None = None,
        expected_device: str | None = None,
        expected_driver: str | None = None,
        expected_torch: str | None = None,
        strict: bool = False,
    ) -> None:
        """Load model/precision/hardware-specific latency profile JSON with mismatch checks."""
        path = Path(profile_path)
        if not path.exists():
            self.profile_matched = False
            msg = f"Latency profile not found: {path}"
            self.profile_mismatch_reasons = [msg]
            if strict:
                raise FileNotFoundError(msg)
            logger.warning(msg)
            return

        data = json.loads(path.read_text(encoding="utf-8"))
        self.profile_metadata = {
            "model_name": data.get("model_name"),
            "precision": data.get("precision"),
            "device": data.get("device"),
            "driver_version": data.get("driver_version"),
            "torch_version": data.get("torch_version"),
            "gpu_name": data.get("gpu_name"),
            "power_limit_w": data.get("power_limit_w"),
            "profiled_at": data.get("profiled_at"),
            "path": str(path),
        }

        mismatches: list[str] = []
        if expected_model and data.get("model_name") != expected_model:
            mismatches.append(
                f"model mismatch (profile={data.get('model_name')!r}, expected={expected_model!r})"
            )
        if expected_precision and data.get("precision") != expected_precision:
            mismatches.append(
                f"precision mismatch (profile={data.get('precision')!r}, expected={expected_precision!r})"
            )
        if expected_device and data.get("device") != expected_device:
            mismatches.append(
                f"device mismatch (profile={data.get('device')!r}, expected={expected_device!r})"
            )
        if expected_driver:
            p_drv = data.get("driver_version")
            if p_drv is None:
                mismatches.append("missing driver_version metadata in profile")
            elif str(p_drv) != str(expected_driver):
                mismatches.append(
                    f"driver mismatch (profile={p_drv!r}, expected={expected_driver!r})"
                )
        if expected_torch:
            p_torch = data.get("torch_version")
            if p_torch is None:
                mismatches.append("missing torch_version metadata in profile")
            elif str(p_torch) != str(expected_torch):
                mismatches.append(
                    f"torch mismatch (profile={p_torch!r}, expected={expected_torch!r})"
                )

        self.profile_mismatch_reasons = mismatches
        self.profile_matched = len(mismatches) == 0

        if mismatches:
            summary = f"Incompatible latency profile {path}: " + "; ".join(mismatches)
            if strict:
                raise ValueError(summary)
            # Refuse to silently apply incompatible curves; keep conservative linear defaults.
            logger.warning("%s — ignoring profile curves.", summary)
            return

        fit = data.get("linear_fit", {})
        if "intercept_ms" in fit and "slope_ms" in fit:
            self.intercept_ms = max(0.0, float(fit["intercept_ms"]))
            self.slope_ms = max(0.0, float(fit["slope_ms"]))

        measurements = data.get("measurements", [])
        gpu_pts: list[tuple[int, float]] = []
        srv_pts: list[tuple[int, float]] = []
        overheads: list[float] = []
        for m in measurements:
            bs = int(m["batch_size"])
            g_ms = float(m["mean_gpu_ms"])
            gpu_pts.append((bs, g_ms))
            if "mean_server_batch_ms" in m:
                s_ms = float(m["mean_server_batch_ms"])
                srv_pts.append((bs, s_ms))
                overheads.append(max(0.0, s_ms - g_ms))
        gpu_pts.sort(key=lambda pair: pair[0])
        srv_pts.sort(key=lambda pair: pair[0])
        self._gpu_curve = gpu_pts
        self._server_batch_curve = srv_pts
        if overheads:
            avg_oh = sum(overheads) / len(overheads)
            self.stage_overhead_ms = avg_oh
            self.observed_overhead_ewma_ms = avg_oh

    @staticmethod
    def _interpolate_curve(curve: list[tuple[int, float]], batch_size: int) -> float | None:
        if not curve:
            return None
        b = max(1, batch_size)
        if b <= curve[0][0]:
            return curve[0][1]
        if b >= curve[-1][0]:
            if len(curve) == 1:
                return curve[-1][1]
            b0, y0 = curve[-2]
            b1, y1 = curve[-1]
            slope = max(0.0, (y1 - y0) / max(1, b1 - b0))
            return y1 + slope * (b - b1)
        for idx in range(len(curve) - 1):
            b0, y0 = curve[idx]
            b1, y1 = curve[idx + 1]
            if b0 <= b <= b1:
                frac = (b - b0) / max(1, b1 - b0)
                return y0 + frac * (y1 - y0)
        return curve[-1][1]

    def _base_batch_cost_ms(self, batch_size: int) -> float:
        b = max(1, batch_size)
        if self.use_e2e_estimate:
            srv = self._interpolate_curve(self._server_batch_curve, b)
            if srv is not None:
                return srv
            gpu = self._interpolate_curve(self._gpu_curve, b)
            if gpu is not None:
                return gpu + self.observed_overhead_ewma_ms
            return self.intercept_ms + self.slope_ms * b + self.observed_overhead_ewma_ms

        # Ablation mode: GPU kernel time only
        gpu = self._interpolate_curve(self._gpu_curve, b)
        if gpu is not None:
            return gpu
        return self.intercept_ms + self.slope_ms * b

    def _current_regime(self, now: float | None) -> str:
        """Read GPU SM-clock regime lazily (at most once per second) without blocking."""
        if not self.use_clock_regime or self._clock_mhz_fn is None:
            return "unknown"
        if (
            now is not None
            and self._cached_regime_ts >= 0.0
            and (now - self._cached_regime_ts) < 1.0
        ):
            return self._cached_regime
        try:
            clk = self._clock_mhz_fn()
        except Exception:
            clk = None
        self._cached_regime = _clock_regime(clk)
        if now is not None:
            self._cached_regime_ts = now
        return self._cached_regime

    def _lookup_online_stat(self, batch_size: int, regime: str) -> _BatchStat | None:
        if self.use_clock_regime and regime != "unknown":
            rs = self._regime_batch_stats.get((regime, batch_size))
            if rs is not None and rs.count >= 3:
                return rs
        gs = self._global_batch_stats.get(batch_size)
        if gs is not None and gs.count >= 1:
            return gs
        return None

    def _batch_obs_count(self, batch_size: int, regime: str) -> int:
        if self.use_clock_regime and regime != "unknown":
            rs = self._regime_batch_stats.get((regime, batch_size))
            if rs is not None:
                return rs.count
        gs = self._global_batch_stats.get(batch_size)
        return gs.count if gs is not None else 0

    def _update_stat(self, stat: _BatchStat, observed: float) -> None:
        if stat.count == 0:
            stat.ewma_ms = observed
            stat.ewma_var_ms = 0.0
            stat.count = 1
            return
        # Cap extreme single-sample outliers (> 4x current mean) during learning unless sustained
        diff = observed - stat.ewma_ms
        if stat.count >= 2 and observed > 4.0 * max(1.0, stat.ewma_ms):
            stat.count += 1
            return
        alpha = self.ewma_alpha
        stat.ewma_ms = alpha * observed + (1.0 - alpha) * stat.ewma_ms
        stat.ewma_var_ms = (1.0 - alpha) * (stat.ewma_var_ms + alpha * diff * diff)
        stat.count += 1

    def predict_batch_ms(self, batch_size: int, *, regime: str | None = None) -> float:
        """Predict execution cost using online per-batch/regime curve (v2) or offline curve (v1)."""
        b = max(1, batch_size)
        if self.use_online_curve:
            eff_regime = regime if regime is not None else self._cached_regime
            stat = self._lookup_online_stat(b, eff_regime)
            if stat is not None:
                std_ms = (
                    math.sqrt(max(0.0, stat.ewma_var_ms))
                    if stat.count >= 2
                    else (0.15 * stat.ewma_ms)
                )
                return max(0.1, stat.ewma_ms + self.uncertainty_z * std_ms)
        base = self._base_batch_cost_ms(b)
        corr = self.residual_ewma_ms if self.use_online_correction else 0.0
        return max(0.1, base + corr)

    def predict_finish_ms(self, batch_size: int, *, regime: str | None = None) -> float:
        """Predict remaining end-to-end time until response completion."""
        extra = self.response_overhead_ms if self.use_e2e_estimate else 0.0
        return self.predict_batch_ms(batch_size, regime=regime) + extra + self.safety_margin_ms

    def _apply_idle_decay(self, now: float) -> None:
        """Decay stale positive drift residual & online batch stats during prolonged stalls.

        Prevents both v1 residual lockout and v2 per-batch cold-start lockout when no
        batches complete for longer than `grace_ms`, without altering active estimates.
        """
        if self._last_observe_ts is None:
            return
        idle_ms = (now - self._last_observe_ts) * 1000.0
        grace_ms = max(250.0, self.probe_interval_ms)
        if idle_ms <= grace_ms:
            return
        decay_ms = idle_ms - grace_ms
        factor = math.pow(0.5, decay_ms / self.residual_decay_half_life_ms)

        if self.use_online_correction and self.residual_ewma_ms > 0.0:
            self.residual_ewma_ms *= factor
            if self.residual_ewma_ms < 0.05:
                self.residual_ewma_ms = 0.0
                self._consecutive_high_shifts = 0

        if self.use_online_curve:
            for b, st in self._global_batch_stats.items():
                base = self._base_batch_cost_ms(b)
                if st.ewma_ms > base:
                    st.ewma_ms = base + (st.ewma_ms - base) * factor
                    st.ewma_var_ms *= factor
            for (_, b), st in self._regime_batch_stats.items():
                base = self._base_batch_cost_ms(b)
                if st.ewma_ms > base:
                    st.ewma_ms = base + (st.ewma_ms - base) * factor
                    st.ewma_var_ms *= factor

    def _should_admit_recovery_probe(self, now: float) -> bool:
        """Allow at most one controlled batch_size=1 probe per probe_interval_ms during lockout."""
        has_v1_drift = self.use_online_correction and self.residual_ewma_ms > 0.0
        has_v2_curve = self.use_online_curve and bool(self._global_batch_stats)
        if not (has_v1_drift or has_v2_curve):
            return False
        ref_ts = self._last_probe_ts if self._last_probe_ts is not None else self._last_observe_ts
        if ref_ts is None:
            return False
        elapsed_ms = (now - ref_ts) * 1000.0
        return elapsed_ms >= self.probe_interval_ms

    def should_dispatch(self, state: QueueState, now: float) -> DispatchDecision:
        if state.queue_len <= 0:
            return DispatchDecision(dispatch_now=False, target_batch_size=1, wait_timeout_ms=0.0)

        self._apply_idle_decay(now)
        regime = self._current_regime(now)

        ages = state.request_ages_ms or (state.oldest_age_ms,) * state.queue_len
        deadlines = state.request_deadlines_ms or (state.earliest_deadline_ms,) * state.queue_len

        min_finish_ms = self.predict_finish_ms(1, regime=regime)
        shed_indices: list[int] = []
        viable_items: list[tuple[int, float]] = []  # (orig_idx, slack_ms)
        all_slacks: list[tuple[int, float]] = []

        # 1. Compute remaining slack from ingress deadline; sanitize non-finite/invalid deadlines.
        for idx, (age_ms, req_dl) in enumerate(zip(ages, deadlines, strict=True)):
            if req_dl is None or not math.isfinite(req_dl) or req_dl <= 0.0:
                dl = self.slo_ms
            else:
                dl = req_dl
            eff_age = age_ms if math.isfinite(age_ms) and age_ms >= 0.0 else 0.0
            slack = dl - eff_age
            all_slacks.append((idx, slack))
            if slack < min_finish_ms:
                shed_indices.append(idx)
            else:
                viable_items.append((idx, slack))

        if not viable_items:
            # Recovery probe: do NOT lower predicted latency; admit 1 freshest request periodically
            # to re-measure real hardware performance and exit lockout if overload has subsided.
            if self._should_admit_recovery_probe(now):
                probe_orig_idx, _ = max(all_slacks, key=lambda pair: pair[1])
                probe_shed = tuple(i for i in range(state.queue_len) if i != probe_orig_idx)
                self._last_probe_ts = now
                self.probe_total += 1
                return DispatchDecision(
                    dispatch_now=True,
                    target_batch_size=1,
                    wait_timeout_ms=0.0,
                    shed_indices=probe_shed,
                    selected_indices=(probe_orig_idx,),
                    reason="goodput_recovery_probe",
                )
            return DispatchDecision(
                dispatch_now=False,
                target_batch_size=0,
                wait_timeout_ms=0.0,
                shed_indices=tuple(shed_indices),
                reason="goodput_shed_all",
            )

        # Optional Earliest Deadline First ordering across viable candidates (breaks ties FIFO).
        if self.use_edf:
            ordered_viable = sorted(viable_items, key=lambda pair: (pair[1], pair[0]))
        else:
            ordered_viable = viable_items

        viable_slacks = [s for _, s in ordered_viable]
        viable_orig_indices = [i for i, _ in ordered_viable]
        max_cand = min(len(viable_slacks), self.max_batch)

        if not self.use_adaptive_batch:
            min_slack = min(viable_slacks[:max_cand])
            sel = tuple(viable_orig_indices[:max_cand]) if self.use_edf else ()
            if max_cand >= self.max_batch or self.predict_finish_ms(max_cand) >= min_slack:
                return DispatchDecision(
                    dispatch_now=True,
                    target_batch_size=max_cand,
                    shed_indices=tuple(shed_indices),
                    selected_indices=sel,
                    reason="goodput_fixed_ablation",
                )
            wait_ms = max(0.0, min(self.max_wait_ms, min_slack - self.predict_finish_ms(max_cand)))
            return DispatchDecision(
                dispatch_now=False,
                target_batch_size=self.max_batch,
                wait_timeout_ms=wait_ms,
                shed_indices=tuple(shed_indices),
                selected_indices=sel,
                reason="goodput_wait_ablation",
            )

        # 2. Largest feasible batch b where every included request meets its deadline.
        best_b = 1
        running_min_slack = viable_slacks[0]
        for b in range(1, max_cand + 1):
            running_min_slack = min(running_min_slack, viable_slacks[b - 1])
            if self.predict_finish_ms(b, regime=regime) <= running_min_slack:
                best_b = b
            else:
                break

        # v2 bounded slack-safe exploration: when offline estimate blocks b_next that has
        # few live observations in the current regime, probe b_next once slack safely exceeds
        # bs=1 + explore_headroom_ms so stale low-clock curves cannot pin us at batch_size=1.
        if (
            self.use_exploration
            and best_b < max_cand
            and (
                self._last_explore_ts is None
                or (now - self._last_explore_ts) * 1000.0 >= self.explore_interval_ms
            )
        ):
            b_next = best_b + 1
            if self._batch_obs_count(b_next, regime) < self.explore_min_samples:
                next_min_slack = min(viable_slacks[:b_next])
                if next_min_slack >= (min_finish_ms + self.explore_headroom_ms):
                    self._last_explore_ts = now
                    self.explore_total += 1
                    exp_sel = tuple(viable_orig_indices[:b_next]) if self.use_edf else ()
                    return DispatchDecision(
                        dispatch_now=True,
                        target_batch_size=b_next,
                        shed_indices=tuple(shed_indices),
                        selected_indices=exp_sel,
                        reason="goodput_explore_batch",
                    )

        selected_min_slack = min(viable_slacks[:best_b])
        selected = tuple(viable_orig_indices[:best_b]) if self.use_edf else ()

        # Rule (a): Reached max batch capacity
        if best_b >= self.max_batch:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=self.max_batch,
                shed_indices=tuple(shed_indices),
                selected_indices=selected,
                reason="goodput_max_batch",
            )

        # Rule (b): Larger pending batch would violate deadline(s) -> shrink and dispatch now
        if best_b < max_cand:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=best_b,
                shed_indices=tuple(shed_indices),
                selected_indices=selected,
                reason="goodput_deadline_shrink",
            )

        # Rule (c): All pending items fit; wait if b+1 safely fits headroom
        pred_next = self.predict_finish_ms(best_b + 1, regime=regime)
        headroom_ms = selected_min_slack - pred_next
        if headroom_ms <= 0.0:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=best_b,
                shed_indices=tuple(shed_indices),
                selected_indices=selected,
                reason="goodput_next_would_violate",
            )

        wait_ms = max(0.0, min(self.max_wait_ms, headroom_ms))
        if wait_ms <= 0.0:
            return DispatchDecision(
                dispatch_now=True,
                target_batch_size=best_b,
                shed_indices=tuple(shed_indices),
                selected_indices=selected,
                reason="goodput_wait_exhausted",
            )

        return DispatchDecision(
            dispatch_now=False,
            target_batch_size=min(self.max_batch, best_b + 1),
            wait_timeout_ms=wait_ms,
            shed_indices=tuple(shed_indices),
            selected_indices=selected,
            reason="goodput_wait",
        )

    def observe_stages(
        self,
        batch_size: int,
        *,
        h2d_ms: float,
        gpu_ms: float,
        postprocess_ms: float,
        server_batch_ms: float,
        e2e_ms: list[float],
        now: float | None = None,
    ) -> None:
        """Update online end-to-end latency residual and H2D+postprocess overhead estimates."""
        del e2e_ms
        # Always record recovery probes so v2's bs=1 cold-start lockout exits cleanly.
        if now is not None:
            self._last_observe_ts = now
        self.ewma_gpu_ms = (
            gpu_ms
            if self.ewma_gpu_ms == 0.0
            else (self.ewma_alpha * gpu_ms + (1.0 - self.ewma_alpha) * self.ewma_gpu_ms)
        )
        if not self.use_online_correction:
            return

        measured_overhead = max(0.0, h2d_ms + postprocess_ms)
        if measured_overhead > 0.0:
            self.observed_overhead_ewma_ms = (
                self.ewma_alpha * measured_overhead
                + (1.0 - self.ewma_alpha) * self.observed_overhead_ewma_ms
            )

        observed = server_batch_ms if self.use_e2e_estimate else gpu_ms
        if self.use_online_curve:
            gstat = self._global_batch_stats.setdefault(max(1, batch_size), _BatchStat())
            self._update_stat(gstat, observed)
            if self.use_clock_regime:
                regime = self._current_regime(now)
                if regime != "unknown":
                    rstat = self._regime_batch_stats.setdefault(
                        (regime, max(1, batch_size)), _BatchStat()
                    )
                    self._update_stat(rstat, observed)

        base = max(0.5, self._base_batch_cost_ms(batch_size))
        raw_residual = observed - base

        # Detect sustained upward shift (e.g., thermal throttling) vs one-off spike
        if raw_residual > 0.5 * base:
            self._consecutive_high_shifts += 1
            if (
                observed > 4.0 * base
                and self._consecutive_high_shifts < self._drift_threshold_count
            ):
                return
        else:
            self._consecutive_high_shifts = 0

        cap_high = (
            2.0 * base
            if self._consecutive_high_shifts >= self._drift_threshold_count
            else 0.75 * base
        )
        cap_low = -0.4 * base
        clamped = max(cap_low, min(raw_residual, cap_high))
        updated = self.ewma_alpha * clamped + (1.0 - self.ewma_alpha) * self.residual_ewma_ms
        self.residual_ewma_ms = max(cap_low, min(updated, cap_high))

    def observe(self, batch_size: int, gpu_ms: float, e2e_ms: list[float]) -> None:
        """Fallback observation interface matching BatchPolicy protocol."""
        srv = gpu_ms + (self.observed_overhead_ewma_ms if self.use_e2e_estimate else 0.0)
        self.observe_stages(
            batch_size,
            h2d_ms=0.0,
            gpu_ms=gpu_ms,
            postprocess_ms=0.0,
            server_batch_ms=srv,
            e2e_ms=e2e_ms,
        )
