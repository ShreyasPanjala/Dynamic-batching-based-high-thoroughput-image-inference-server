from __future__ import annotations

import numpy as np
from benchmarks.analyze import compute_pooled_percentiles, mean_ci95
from benchmarks.loadgen import generate_mmpp_offsets, generate_poisson_offsets


def test_pooled_percentiles_vs_trial_mean_synthetic() -> None:
    # Construct two trials with skewed sizes to verify pooling differs from averaging percentiles
    trial_a = [10.0] * 95 + [100.0] * 5  # p95 ~ 10.0
    trial_b = [20.0] * 50 + [200.0] * 50  # p95 = 200.0
    pooled = compute_pooled_percentiles(trial_a + trial_b)
    mean_of_trial_p95 = (
        float(np.percentile(trial_a, 95)) + float(np.percentile(trial_b, 95))
    ) / 2.0

    assert pooled["p95"] is not None
    assert pooled["p95"] != round(mean_of_trial_p95, 3)
    assert pooled["p50"] == round(float(np.percentile(trial_a + trial_b, 50)), 3)
    assert pooled["p99"] == round(float(np.percentile(trial_a + trial_b, 99)), 3)

    mean_val, ci = mean_ci95([100.0, 110.0, 105.0])
    assert mean_val == 105.0
    assert ci > 0.0


def test_poisson_arrival_rate_statistical_mean() -> None:
    rate = 100.0
    duration = 30.0
    offsets = generate_poisson_offsets(rate_rps=rate, duration_sec=duration, seed=123)
    observed_rate = len(offsets) / duration
    # Over 3000 expected events (std ~ sqrt(3000)/30 ~ 1.83 rps), +/- 10% is > 5 sigma
    assert 90.0 <= observed_rate <= 110.0
    assert offsets == sorted(offsets)


def test_mmpp_bursty_arrival_rate_within_bounds() -> None:
    offsets = generate_mmpp_offsets(
        low_rate_rps=20.0,
        high_rate_rps=150.0,
        mean_low_sec=2.0,
        mean_high_sec=1.0,
        duration_sec=30.0,
        seed=7,
    )
    observed_rate = len(offsets) / 30.0
    assert 20.0 <= observed_rate <= 150.0
    assert offsets == sorted(offsets)
