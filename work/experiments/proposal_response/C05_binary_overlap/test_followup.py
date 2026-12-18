"""Regression checks for static noise scaling and follow-up summaries."""

import numpy as np
import pytest

from analyze_followup import add_relative_uncertainty, aggregate_trials
from run_study import draw_static_average, static_average_variance


def test_static_compound_average_matches_count_and_noise_budget():
    mu = np.full(100_000, 11.0)
    for frames in (1, 36_000):
        expected = static_average_variance(mu, frames, 2.0)
        assert expected[0] == pytest.approx(15 / frames)
        drawn = draw_static_average(mu, frames, 2.0, np.random.default_rng(94))
        assert drawn.mean() == pytest.approx(11, abs=5 * np.sqrt(expected[0] / mu.size))
        assert drawn.var(ddof=1) == pytest.approx(expected[0], rel=.02)


def test_relative_uses_reference_with_same_angle_and_active_set():
    rows = [
        {"pa_deg": 90, "separation_as": 16, "set": "A4", "marginal_static_uas": 4},
        {"pa_deg": 90, "separation_as": 4, "set": "A4", "marginal_static_uas": 2},
        {"pa_deg": 0, "separation_as": 16, "set": "A4", "marginal_static_uas": 8},
        {"pa_deg": 0, "separation_as": 4, "set": "A4", "marginal_static_uas": 2},
        {"pa_deg": 90, "separation_as": 4, "set": "A2", "marginal_static_uas": 2},
    ]
    assert [r["relative_to_16as"] for r in add_relative_uncertainty(rows)] == [1, .5, 1, .25, None]


def test_trial_metrics_retain_failures_and_nonconvergence():
    base = {"target": "ALPHA_CEN", "registry_geometry": False, "separation_as": 4.69, "pa_deg": 90}
    ok = {**base, "status": "ok", "convergence_criterion_met": True, "final_sep_error_uas": 1.0,
          "predicted_sigma_uas": 2.0, "retrieval_s": 10.0}
    rows = [ok, {**ok, "convergence_criterion_met": False, "final_sep_error_uas": 3.0},
            {**base, "status": "failed"}, {**base, "status": "missing"}]
    stats, = aggregate_trials(rows)
    assert [stats[k] for k in ("planned", "completed", "converged", "nonconverged", "failed", "missing")] == [4, 2, 1, 1, 1, 1]
    assert stats["bias_uas"] == 2
    assert stats["empirical_sd_uas"] == pytest.approx(np.sqrt(2))
    assert stats["rmse_uas"] == pytest.approx(np.sqrt(5))
