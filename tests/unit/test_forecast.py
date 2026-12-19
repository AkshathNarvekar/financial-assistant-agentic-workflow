"""Scenario simulation: volatility path, fans for the index and for members, event multipliers, panel adapters, calibration helpers."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mirofish.events import situations as sit
from mirofish.forecast import calibration as cal, events as fev, panel as fpanel, simulate as sm

DATES = pd.bdate_range("2019-01-01", periods=1400)


def closes(seed=1, drift=0.0004, vol=0.01, n=len(DATES), start=100.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(start * np.exp(np.cumsum(drift + vol * rng.standard_normal(n))), index=DATES[:n])


FAST = sm.SimParams(n_paths=400)


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------

def test_ewma_variance_tracks_the_return_variance():
    rng = np.random.default_rng(0)
    r = 0.02 * rng.standard_normal(3000)
    s2 = sm.ewma_variance(r, 0.94)
    assert len(s2) == len(r) + 1 and s2[-1] == pytest.approx(0.02 ** 2, rel=0.5)
    assert s2[1] == pytest.approx(0.94 * s2[0] + 0.06 * r[0] ** 2)


def test_standardized_returns_have_mean_zero_and_unit_variance():
    rng = np.random.default_rng(0)
    r = 0.01 * rng.standard_t(4, 2000)
    z = sm.standardized(r, sm.ewma_variance(r, 0.94))
    assert z.mean() == pytest.approx(0.0, abs=1e-9) and z.std() == pytest.approx(1.0)


def test_variance_path_starts_at_today_and_decays_to_the_long_run_level():
    v = sm.variance_path(4e-4, 1e-4, 0.97, 200)
    assert v[0] == pytest.approx(4e-4) and v[-1] == pytest.approx(1e-4, rel=0.01) and (np.diff(v) < 0).all()
    assert np.allclose(sm.variance_path(4e-4, 1e-4, 1.0, 5), 4e-4)


# ---------------------------------------------------------------------------
# index fan
# ---------------------------------------------------------------------------

def test_fan_shape_order_and_widening():
    c = closes()
    res = sm.simulate_index(c, DATES[1000], 63, FAST)
    assert res.quantiles.shape == (63, 5) and res.sigma.shape == (63,) and res.logr.shape == (400, 63)
    assert (np.diff(res.quantiles, axis=1) >= 0).all()                        # p05 <= p25 <= p50 <= p75 <= p95
    width = res.quantiles[:, 4] - res.quantiles[:, 0]
    assert width[62] > width[20] > width[0]
    assert ((res.prob_up >= 0) & (res.prob_up <= 1)).all()
    assert res.q(21, 0.5) == res.quantiles[20, 2] and list(res.frame().columns)[:5] == ["p05", "p25", "p50", "p75", "p95"]


def test_the_same_seed_repeats_and_a_different_seed_differs():
    c = closes()
    a, b = sm.simulate_index(c, DATES[1000], 21, FAST), sm.simulate_index(c, DATES[1000], 21, FAST)
    other = sm.simulate_index(c, DATES[1000], 21, sm.SimParams(n_paths=400, seed=99))
    assert np.array_equal(a.quantiles, b.quantiles) and not np.array_equal(a.quantiles, other.quantiles)


def test_nothing_after_as_of_is_used():
    c = closes()
    changed = c.copy()
    changed.iloc[1001:] *= 3.0
    a = sm.simulate_index(c, DATES[1000], 21, FAST)
    b = sm.simulate_index(changed, DATES[1000], 21, FAST)
    assert np.array_equal(a.quantiles, b.quantiles) and a.last_date == DATES[1000] and a.last_close == pytest.approx(c.iloc[1000])


def test_short_history_is_refused():
    with pytest.raises(sm.InsufficientHistory):
        sm.simulate_index(closes(), DATES[100], 21, FAST)


def test_event_multiplier_scales_that_days_volatility_and_default_scales_the_rest():
    c = closes()
    base = sm.simulate_index(c, DATES[1000], 10, FAST)
    ev = sm.simulate_index(c, DATES[1000], 10, FAST, {3: 2.0}, default_mult=0.9)
    assert ev.sigma[2] == pytest.approx(2.0 * base.sigma[2]) and ev.sigma[0] == pytest.approx(0.9 * base.sigma[0])
    assert ev.meta["event_mult"] == {3: 2.0}
    assert (ev.quantiles[2:, 4] - ev.quantiles[2:, 0]).mean() > (base.quantiles[2:, 4] - base.quantiles[2:, 0]).mean() * 0.9


def test_offsets_outside_the_horizon_are_ignored():
    c = closes()
    a = sm.simulate_index(c, DATES[1000], 5, FAST, {9: 3.0, 0: 3.0})
    assert np.array_equal(a.quantiles, sm.simulate_index(c, DATES[1000], 5, FAST).quantiles)


def test_block_one_is_the_independent_draw_and_blocks_keep_runs_together():
    z = np.arange(1000, dtype=float)                                            # shock k has value k, so runs are visible
    rng = np.random.default_rng(0)
    a = sm.draw_shocks(z, (50, 12), 1, np.random.default_rng(0))
    assert a.shape == (50, 12) and np.array_equal(a, z[np.random.default_rng(0).integers(0, 1000, size=(50, 12))])
    b = sm.draw_shocks(z, (50, 12), 4, rng)
    assert b.shape == (50, 12)
    d = np.diff(b, axis=1)
    inside = np.ones(11, dtype=bool)
    inside[[3, 7]] = False                                                       # the two block boundaries
    assert (d[:, inside] == 1).all()                                             # within a block the shocks run consecutively
    assert (d[:, ~inside] != 1).any()


def test_a_block_longer_than_the_history_is_cut_back_and_a_ragged_horizon_is_trimmed():
    z = np.arange(30, dtype=float)
    out = sm.draw_shocks(z, (5, 7), 500, np.random.default_rng(1))
    assert out.shape == (5, 7) and (np.diff(out, axis=1) == 1).all()


def test_blocks_widen_the_fan_when_the_history_trends():
    rng = np.random.default_rng(5)
    shock = rng.standard_normal(len(DATES))
    r = 0.01 * np.convolve(shock, np.ones(10) / math.sqrt(10), mode="same")      # strongly autocorrelated returns
    c = pd.Series(100 * np.exp(np.cumsum(r)), index=DATES)
    plain = sm.simulate_index(c, DATES[1200], 63, sm.SimParams(n_paths=3000))
    blocked = sm.simulate_index(c, DATES[1200], 63, sm.SimParams(n_paths=3000, index_block=10))
    w = lambda res: res.quantiles[62, 4] - res.quantiles[62, 0]                  # noqa: E731
    assert w(blocked) > w(plain) * 1.15
    assert np.array_equal(sm.simulate_index(c, DATES[1200], 5, sm.SimParams(n_paths=200)).quantiles,
                          sm.simulate_index(c, DATES[1200], 5, sm.SimParams(n_paths=200, index_block=1)).quantiles)


def test_fat_tails_are_kept():
    rng = np.random.default_rng(3)
    c = pd.Series(100 * np.exp(np.cumsum(0.008 * rng.standard_t(3, len(DATES)))), index=DATES)
    res = sm.simulate_index(c, DATES[1200], 1, sm.SimParams(n_paths=20000))
    x = res.logr[:, 0]
    kurt = float(((x - x.mean()) ** 4).mean() / x.var() ** 2)
    assert kurt > 3.8                                                            # a normal fan would sit at 3


# ---------------------------------------------------------------------------
# stock or sector tied to the market
# ---------------------------------------------------------------------------

def member_of(market: pd.Series, beta=1.5, idio=0.012, seed=5) -> pd.Series:
    rng = np.random.default_rng(seed)
    rm = np.log(market).diff().fillna(0.0).to_numpy()
    return pd.Series(50 * np.exp(np.cumsum(beta * rm + idio * rng.standard_normal(len(rm)))), index=market.index)


def test_beta_is_estimated_and_shrunk_and_member_uses_the_market_paths():
    m = closes(seed=2)
    s = member_of(m, beta=1.5)
    mk = sm.simulate_index(m, DATES[1000], 21, FAST)
    res = sm.simulate_member(mk, s, m, DATES[1000], FAST)
    assert res.meta["beta_raw"] == pytest.approx(1.5, abs=0.15)
    assert res.meta["beta"] == pytest.approx(0.67 * res.meta["beta_raw"] + 0.33)
    corr = np.corrcoef(res.logr[:, 20], mk.logr[:, 20])[0, 1]
    assert corr > 0.5
    assert (res.quantiles[20, 4] - res.quantiles[20, 0]) > (mk.quantiles[20, 4] - mk.quantiles[20, 0])      # beta above 1 and own noise: wider
    assert res.relative is not None and res.relative.quantiles.shape == (21, 5)


def test_relative_drift_shifts_the_relative_median_and_nothing_else_by_default():
    m = closes(seed=2)
    s = member_of(m)
    mk = sm.simulate_index(m, DATES[1000], 21, FAST)
    none = sm.simulate_member(mk, s, m, DATES[1000], FAST)
    up = sm.simulate_member(mk, s, m, DATES[1000], FAST, relative_drift=0.001)
    assert up.relative.quantiles[20, 2] - none.relative.quantiles[20, 2] == pytest.approx(0.021, abs=0.006)
    assert none.meta["relative_drift_daily"] == 0.0


def test_member_with_too_little_overlap_is_refused():
    m = closes(seed=2)
    s = member_of(m).iloc[-100:]
    with pytest.raises(sm.InsufficientHistory):
        sm.simulate_member(sm.simulate_index(m, DATES[1000], 5, FAST), s, m, DATES[1000], FAST)


def test_member_ignores_the_future_too():
    m = closes(seed=2)
    s = member_of(m)
    s2 = s.copy()
    s2.iloc[1001:] *= 2.0
    mk = sm.simulate_index(m, DATES[1000], 21, FAST)
    a = sm.simulate_member(mk, s, m, DATES[1000], FAST)
    b = sm.simulate_member(mk, s2, m, DATES[1000], FAST)
    assert np.array_equal(a.quantiles, b.quantiles)


# ---------------------------------------------------------------------------
# panel adapters
# ---------------------------------------------------------------------------

def fake_panel(n=60):
    rng = np.random.default_rng(4)
    dates = list(pd.bdate_range("2024-01-01", periods=n).date)
    close = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal((n, 7)), axis=0))
    close[30, 0] *= 1.8                                                         # a data break in stock 0
    close[10, 6] = np.nan
    return SimpleNamespace(dates=dates, close=close, bench=100 * np.exp(np.cumsum(0.005 * rng.standard_normal(n))),
                           symbols=[f"S{i}" for i in range(7)], sectors=["Tech", "Bank"], sector_idx=np.array([0, 0, 0, 0, 0, 1, 1]),
                           column=lambda s: int(s[1:]))


def test_stock_and_index_series_drop_missing_prices():
    p = fake_panel()
    assert len(fpanel.stock_close(p, "S6")) == 59 and len(fpanel.index_close(p)) == 60
    assert fpanel.stock_close(p, "S0").index[0] == pd.Timestamp("2024-01-01")


def test_sector_basket_is_the_mean_of_member_returns_and_skips_breaks():
    p = fake_panel()
    s = fpanel.sector_close(p, "Tech")
    ret = p.close[1:, :5] / p.close[:-1, :5] - 1
    ret[np.abs(ret) > 0.4] = np.nan                                              # the break in stock 0, up and back, is left out those days
    expect = np.nanmean(ret, axis=1)
    got = s.pct_change().to_numpy()[1:]
    assert got == pytest.approx(expect[1:], rel=1e-6)
    assert s.iloc[0] == pytest.approx(100.0 * (1 + expect[0]))


def test_unknown_or_tiny_sectors_are_refused():
    p = fake_panel()
    with pytest.raises(ValueError, match="unknown"):
        fpanel.sector_close(p, "Mining")
    with pytest.raises(ValueError, match="priced stocks"):
        fpanel.sector_close(p, "Bank")


# ---------------------------------------------------------------------------
# event multipliers
# ---------------------------------------------------------------------------

def ev_row(date, family, event_id=None):
    return {"star3": True, "family": family, "india_reaction_date": pd.Timestamp(date), "event_id": event_id or f"{family}-{date}",
            "forecast": math.nan, "previous": math.nan, "surprise_z": math.nan, "direction": "", "rate_move": math.nan, "released": True}


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(11)
    ev_days = list(DATES[250:1300:6])
    r = 0.008 * rng.standard_normal(len(DATES))
    for d in ev_days:
        r[DATES.get_loc(d)] *= 3.0                                              # event days are three times as volatile
    nifty = pd.Series(10000 * np.exp(np.cumsum(r)), index=DATES)
    rows = [ev_row(d, "cpi") for d in ev_days]
    table = sit.build_situations(pd.DataFrame(rows), nifty)
    idx = sit.SituationIndex(table)
    return nifty, idx, table


def test_base_ratio_uses_only_data_up_to_the_date(world):
    nifty, idx, _ = world
    base = fev.BaseRatio(nifty, pd.DatetimeIndex(idx.df["date"]))
    shocked = nifty.copy()
    shocked.iloc[1100:] *= np.exp(np.cumsum(np.full(len(shocked) - 1100, 0.2)))
    base2 = fev.BaseRatio(shocked, pd.DatetimeIndex(idx.df["date"]))
    assert base.at(DATES[1000]) == base2.at(DATES[1000]) and base.ordinary_multiplier(DATES[1000]) == base2.ordinary_multiplier(DATES[1000])
    assert base.ordinary_multiplier(DATES[1000]) < 1.0 and base.at(DATES[1000]) > 0
    assert base.at(DATES[5]) == 1.0 and base.ordinary_multiplier(DATES[5]) == 1.0


def test_an_event_day_gets_a_multiplier_above_one_and_it_is_bounded(world):
    nifty, idx, _ = world
    base = fev.BaseRatio(nifty, pd.DatetimeIndex(idx.df["date"]))
    regime_at = fev.regime_lookup(nifty)
    m, facts = fev.event_multiplier(idx, {"cpi": 3.0}, regime_at(DATES[1000]), DATES[1000], base.at(DATES[1000]))
    assert 1.2 < m <= 3.0 and facts["neighbors"] > 5
    m_hi, _ = fev.event_multiplier(idx, {"cpi": 3.0}, regime_at(DATES[1000]), DATES[1000], 0.01)       # absurdly small base: clipped
    assert m_hi == 3.0


def test_a_missing_neighbour_table_gives_no_widening(world):
    nifty, idx, _ = world
    m, facts = fev.event_multiplier(idx, {"cpi": 3.0}, {}, DATES[0], 1.0)
    assert m == 1.0 and facts["weak"]


def test_events_in_the_horizon_are_found_by_session_offset(world):
    nifty, idx, table = world
    base = fev.BaseRatio(nifty, pd.DatetimeIndex(idx.df["date"]))
    as_of = DATES[1000]
    found = fev.events_in_horizon(idx, nifty, as_of, 12, base, fev.regime_lookup(nifty))
    expected = {int(DATES.get_loc(d) - 1000) for d in table["date"] if 1000 < DATES.get_loc(d) <= 1012}
    assert set(found) == expected and expected
    assert all(v["families"] == "cpi" and 0.8 <= v["mult"] <= 3.0 for v in found.values())


# ---------------------------------------------------------------------------
# calibration helpers and an end-to-end check on data the model fits
# ---------------------------------------------------------------------------

def test_pinball_loss_matches_the_closed_form():
    qs = (0.25, 0.5, 0.75)
    loss = cal.pinball(qs, np.array([[0.0, 1.0, 2.0]]), np.array([3.0]))
    assert loss[0] == pytest.approx((0.25 * 3 + 0.5 * 2 + 0.75 * 1) / 3)
    assert cal.pinball(qs, np.array([[1.0, 1.0, 1.0]]), np.array([1.0]))[0] == 0.0


def test_ks_is_small_for_even_values_and_large_for_clumped_ones():
    rng = np.random.default_rng(0)
    assert cal.ks_uniform(rng.uniform(size=2000)) < 0.05 and cal.ks_uniform(np.full(200, 0.5)) > 0.45


def test_a_fan_fitted_to_the_data_it_was_simulated_from_is_calibrated():
    rng = np.random.default_rng(21)
    c = pd.Series(100 * np.exp(np.cumsum(0.0003 + 0.01 * rng.standard_normal(len(DATES)))), index=DATES)
    out = cal.calibrate_index(c, DATES[600::7], horizons=(1, 5), params=sm.SimParams(n_paths=400))
    for h in (1, 5):
        row = out["horizons"][h]["fan"]
        assert 0.38 < row["coverage_50"] < 0.62 and 0.82 < row["coverage_90"] < 0.98 and row["pit_ks"] < 0.12
    assert out["n_dates"] > 80 and "overlapping" in out["caveat"].lower()


def test_calibration_scores_the_fan_without_events_when_event_widening_is_given():
    c = closes(seed=8)
    out = cal.calibrate_index(c, DATES[600:1200:20], horizons=(5,), params=sm.SimParams(n_paths=200), event_fn=lambda a, h: ({2: 1.5}, 0.95))
    row = out["horizons"][5]
    assert "fan" in row and "fan_no_events" in row and "event_widening_gain" in row


# ---------------------------------------------------------------------------
# the previous-US-session cue
# ---------------------------------------------------------------------------

def _us_world(beta=0.4, n=900, seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-01", periods=n)
    spx_ret = 0.01 * rng.standard_normal(n)
    spx = pd.Series(4000 * np.exp(np.cumsum(spx_ret)), index=days)                 # one US close per calendar day, dated that day
    # The Nifty on day t reacts to the US close dated t-1 (the previous business day here), plus its own noise.
    r = np.zeros(n)
    r[1:] = beta * spx_ret[:-1] + 0.006 * rng.standard_normal(n - 1)
    nifty = pd.Series(10000 * np.exp(np.cumsum(r)), index=days)
    return nifty, spx, spx_ret, days


def test_the_shift_is_beta_times_the_us_move_of_the_day_just_ended():
    from mirofish.forecast import overnight

    nifty, spx, spx_ret, days = _us_world()
    i = 700
    as_of = days[i]
    shift = overnight.us_overnight_shift(nifty, spx, as_of)
    assert shift == pytest.approx(0.4 * spx_ret[i], abs=0.4 * 0.01 * 0.5)          # beta is recovered from the data, so the shift follows the US move
    assert overnight.us_overnight_shift(nifty, spx, as_of, shrink=0.5) == pytest.approx(0.5 * shift)
    assert abs(overnight.describe(nifty, spx, as_of)["spx_return"] - (math.exp(spx_ret[i]) - 1)) < 1e-9


def test_the_shift_is_zero_when_the_us_close_is_missing_or_history_is_short():
    from mirofish.forecast import overnight

    nifty, spx, _, days = _us_world()
    assert overnight.us_overnight_shift(nifty, None, days[700]) == 0.0
    assert overnight.us_overnight_shift(nifty, spx.iloc[:600], days[700]) == 0.0           # the data stop before the as-of date
    assert overnight.us_overnight_shift(nifty, spx, days[100]) == 0.0                      # fewer than 250 sessions to estimate a beta
    assert overnight.describe(nifty, None, days[700]) == {"available": False, "shift": 0.0}


def test_the_shift_uses_nothing_after_the_as_of_date():
    from mirofish.forecast import overnight

    nifty, spx, _, days = _us_world()
    changed_spx = spx.copy()
    changed_spx.iloc[701:] *= 3.0
    changed_nifty = nifty.copy()
    changed_nifty.iloc[701:] *= 0.5
    assert overnight.us_overnight_shift(nifty, spx, days[700]) == overnight.us_overnight_shift(changed_nifty, changed_spx, days[700])


def test_the_shift_moves_only_the_first_session_of_the_fan_and_members_inherit_it():
    nifty = closes(seed=9)
    base = sm.simulate_index(nifty, DATES[1000], 10, FAST)
    up = sm.simulate_index(nifty, DATES[1000], 10, FAST, mu_day1_shift=0.01)
    assert up.meta["overnight_shift"] == 0.01 and base.meta["overnight_shift"] == 0.0
    assert np.allclose(up.logr[:, 0] - base.logr[:, 0], 0.01, atol=1e-6) and np.allclose(up.logr[:, 1:], base.logr[:, 1:])
    assert up.q(1, 0.5) - base.q(1, 0.5) == pytest.approx(0.01, abs=1e-4)
    member = member_of(nifty, beta=1.5)
    res = sm.simulate_member(up, member, nifty, DATES[1000], FAST)
    ref = sm.simulate_member(base, member, nifty, DATES[1000], FAST)
    assert res.q(1, 0.5) - ref.q(1, 0.5) == pytest.approx(res.meta["beta"] * 0.01, abs=2e-3)


def test_calibration_scores_the_shift_against_the_same_fan_without_it():
    from mirofish.forecast import calibration as cal

    nifty = closes(seed=8)
    out = cal.calibrate_index(nifty, DATES[600:1200:20], horizons=(1,), params=sm.SimParams(n_paths=200), shift_fn=lambda a: 0.002)
    row = out["horizons"][1]
    assert {"fan", "fan_no_shift", "overnight_gain"} <= set(row) and 0.0 <= row["fan"]["sign_hit"] <= 1.0 and 0.0 <= row["fan"]["always_up_hit"] <= 1.0

def test_stochastic_volatility_widens_the_far_fan_but_not_the_first_day_and_keeps_mean_variance():
    import numpy as np
    from dataclasses import replace

    params = replace(FAST, n_paths=4000)
    rng = np.random.default_rng(1)
    s2 = 1e-4 * np.exp(0.4 * np.cumsum(rng.normal(0, 0.1, 1200)) / 5)
    rho, eta = sm.svol_params(s2)
    assert 0.9 <= rho <= 0.999 and eta > 0
    f = sm.svol_factors(rho, eta, (20000, 63), np.random.default_rng(2))
    assert abs(f[:, 0].std()) < 0.1 * f[:, 62].std() + 0.05           # almost no dispersion at day 1, a lot by day 63
    assert abs(np.mean(f[:, 62] ** 2) - 1.0) < 0.05                    # mean variance unchanged
    m = DATES[1000]
    off = sm.simulate_index(closes(), m, 63, params)
    on = sm.simulate_index(closes(), m, 63, replace(params, stoch_vol=True))
    w = lambda r, h: r.quantiles[h - 1, 4] - r.quantiles[h - 1, 0]
    assert w(on, 63) > w(off, 63) * 0.99 and abs(w(on, 1) / w(off, 1) - 1) < 0.1
