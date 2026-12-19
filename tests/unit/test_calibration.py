"""Calibration and scoring metrics.

The most important test in the file is `test_refuses_to_fit_on_tiny_sample`:
a calibration model fitted on 20 observations would be worse than none, because
it would flip `is_calibrated` to True and let the decision layer treat noise as
a validated probability.
"""

from __future__ import annotations

import random

import pytest

from mirofish.backtest.calibration import (
    Calibrator,
    fit_best,
    fit_isotonic,
    fit_platt,
    identity_calibrator,
)
from mirofish.backtest.metrics import (
    brier_score,
    brier_skill_score,
    directional_accuracy,
    expected_calibration_error,
    log_loss,
    reliability_curve,
    summarise_forecasts,
)


@pytest.fixture
def overconfident_sample():
    """States 0.9 confidence but is only right ~60% of the time."""
    rng = random.Random(42)
    confidences = [0.9] * 200
    outcomes = [1 if rng.random() < 0.6 else 0 for _ in range(200)]
    return confidences, outcomes


@pytest.fixture
def well_calibrated_sample():
    rng = random.Random(7)
    confidences, outcomes = [], []
    for _ in range(400):
        p = rng.choice([0.5, 0.6, 0.7, 0.8, 0.9])
        confidences.append(p)
        outcomes.append(1 if rng.random() < p else 0)
    return confidences, outcomes


class TestBrier:
    def test_perfect_forecast_scores_zero(self):
        assert brier_score([1.0, 0.0, 1.0], [1, 0, 1]) == 0.0

    def test_always_half_scores_quarter(self):
        assert brier_score([0.5] * 4, [1, 0, 1, 0]) == 0.25

    def test_confidently_wrong_scores_one(self):
        assert brier_score([1.0, 0.0], [0, 1]) == 1.0

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            brier_score([0.5], [1, 0])

    def test_skill_score_positive_when_informative(self, well_calibrated_sample):
        c, o = well_calibrated_sample
        assert brier_skill_score(c, o) > 0

    def test_skill_score_negative_when_overconfident(self, overconfident_sample):
        c, o = overconfident_sample
        assert brier_skill_score(c, o) < 0


class TestLogLoss:
    def test_punishes_confident_errors(self):
        mild = log_loss([0.6], [0])
        severe = log_loss([0.99], [0])
        assert severe > mild * 3

    def test_does_not_return_infinity(self):
        assert log_loss([1.0], [0]) < 100


class TestReliability:
    def test_detects_overconfidence(self, overconfident_sample):
        c, o = overconfident_sample
        curve = reliability_curve(c, o)
        assert curve
        assert all(b["gap"] > 0.15 for b in curve)   # stated far above realised

    def test_ece_near_zero_when_calibrated(self, well_calibrated_sample):
        c, o = well_calibrated_sample
        assert expected_calibration_error(c, o) < 0.12

    def test_ece_large_when_overconfident(self, overconfident_sample):
        c, o = overconfident_sample
        assert expected_calibration_error(c, o) > 0.2


class TestFitting:
    def test_platt_corrects_overconfidence(self, overconfident_sample):
        c, o = overconfident_sample
        cal = fit_platt(c, o)
        # 0.9 stated should map towards the ~0.6 realised rate.
        assert cal.transform(0.9) < 0.8

    def test_isotonic_is_monotone(self, well_calibrated_sample):
        c, o = well_calibrated_sample
        cal = fit_isotonic(c, o)
        values = [cal.transform(x / 20) for x in range(21)]
        assert all(values[i] <= values[i + 1] + 1e-9 for i in range(len(values) - 1))

    def test_output_always_in_unit_interval(self, overconfident_sample):
        c, o = overconfident_sample
        for cal in (fit_platt(c, o), fit_isotonic(c, o)):
            for x in (0.0, 0.25, 0.5, 0.75, 1.0):
                assert 0.0 <= cal.transform(x) <= 1.0

    def test_refuses_to_fit_on_tiny_sample(self):
        assert fit_best([0.7] * 20, [1] * 12 + [0] * 8, min_samples=60) is None

    def test_fit_best_improves_brier(self, overconfident_sample):
        c, o = overconfident_sample
        cal = fit_best(c, o, min_samples=50)
        assert cal is not None
        mapped = [cal.transform(x) for x in c]
        assert brier_score(mapped, o) < brier_score(c, o)

    def test_identity_is_a_noop(self):
        cal = identity_calibrator()
        assert cal.transform(0.42) == pytest.approx(0.42)


class TestRoundTrip:
    def test_serialises(self, overconfident_sample):
        c, o = overconfident_sample
        original = fit_platt(c, o)
        restored = Calibrator.from_dict(original.to_dict())
        assert restored.transform(0.8) == pytest.approx(original.transform(0.8))


class TestSummary:
    def test_reports_overconfidence_gap(self, overconfident_sample):
        c, o = overconfident_sample
        summary = summarise_forecasts(c, o)
        assert summary["overconfidence_gap"] > 0.2
        assert summary["n"] == 200

    def test_directional_accuracy_ignores_flat(self):
        assert directional_accuracy([1.0, -1.0, 1.0], [2.0, -2.0, 0.0]) == 1.0
