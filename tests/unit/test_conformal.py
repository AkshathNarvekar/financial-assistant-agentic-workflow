"""Conformal adjustment: point-in-time use, correction direction and coverage restoration (docs/conformal_plan.md)."""

from __future__ import annotations

import numpy as np
import pytest

from mirofish.forecast import conformal as cf

Z = np.array([-1.645, -0.674, 0.0, 0.674, 1.645])


def _fans(n, sigma_fan, sigma_true, bias=0.0, seed=0):
    rng = np.random.default_rng(seed)
    q = np.tile(Z * sigma_fan, (n, 1))
    y = bias + rng.normal(0, sigma_true, n)
    return q, y


def test_too_narrow_fan_is_widened_and_coverage_restored():
    q, y = _fans(400, 0.5, 1.0, seed=1)
    adj, used = cf.walk_forward(np.arange(400), q, y, h=1)
    m = np.flatnonzero(used)[100:]
    cov = lambda qq: np.mean((y[m] >= qq[m, 0]) & (y[m] <= qq[m, 4]))
    assert cov(q) < 0.65 and 0.84 < cov(adj) < 0.96
    assert np.mean(adj[m, 4] - adj[m, 0]) > 1.6 * np.mean(q[m, 4] - q[m, 0])


def test_too_wide_fan_is_narrowed():
    q, y = _fans(400, 2.0, 1.0, seed=2)
    adj, used = cf.walk_forward(np.arange(400), q, y, h=1)
    assert np.mean(adj[used, 4] - adj[used, 0]) < 0.7 * np.mean(q[used, 4] - q[used, 0])


def test_bias_shifts_the_median_toward_outcomes():
    q, y = _fans(300, 1.0, 1.0, bias=0.8, seed=3)
    adj, used = cf.walk_forward(np.arange(300), q, y, h=1)
    assert np.mean(adj[used, 2]) == pytest.approx(0.8, abs=0.2)


def test_only_resolved_forecasts_are_used_point_in_time():
    n, h = 120, 21
    pos = np.arange(n)
    q, y = _fans(n, 1.0, 1.0, seed=4)
    poisoned = y.copy()
    poisoned[60:] += 50.0                  # outcomes of later forecasts must not leak into earlier adjustments
    a1, _ = cf.walk_forward(pos, q, y, h)
    a2, _ = cf.walk_forward(pos, q, poisoned, h)
    # forecast j uses positions with pos + 21 <= j, so for j <= 80 only positions up to 59 are used: unaffected by changes from 60 on
    assert np.allclose(a1[:81], a2[:81])
    assert not np.allclose(a1[100:], a2[100:])


def test_too_few_resolved_forecasts_means_no_adjustment():
    q, y = _fans(20, 1.0, 1.0)
    out, used = cf.walk_forward(np.arange(20), q, y, h=1)
    assert not used.any() and np.allclose(out, q)


def test_adjusted_quantiles_never_cross():
    q, y = _fans(300, 1.0, 3.0, bias=-1.0, seed=5)
    adj, _ = cf.walk_forward(np.arange(300), q, y, h=5)
    assert np.all(np.diff(adj, axis=1) >= 0)
