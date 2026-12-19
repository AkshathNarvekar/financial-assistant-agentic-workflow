"""Phase 3 validation code: rank correlation, relative returns, the event-effect test (including a planted effect it must find), calibration."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mirofish.events import situations as sit
from mirofish.forecast import simulate as sm, validation as val

DATES = pd.bdate_range("2018-01-01", periods=1800)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def test_spearman_perfect_inverse_and_too_few():
    a = np.arange(300, dtype=float)
    assert val.spearman(a, a * 2 + 1) == pytest.approx(1.0) and val.spearman(a, -a) == pytest.approx(-1.0)
    assert math.isnan(val.spearman(a[:50], a[:50])) and math.isnan(val.spearman(np.ones(300), a))
    b = a.copy()
    b[:100] = np.nan
    assert val.spearman(a, b) == pytest.approx(1.0)                              # missing values are left out, not counted


def test_decile_spread_is_top_minus_bottom():
    pred = np.arange(1000, dtype=float)
    y = np.where(pred >= 900, 0.05, np.where(pred <= 100, -0.03, 0.0))
    assert val.decile_spread(pred, y) == pytest.approx(0.08)
    assert math.isnan(val.decile_spread(pred[:50], y[:50]))


def test_thinning_keeps_situations_far_enough_apart():
    sessions = pd.DatetimeIndex(DATES)
    dates = pd.Series(DATES[[0, 2, 5, 6, 12, 13, 30]])
    keep = val.thin(dates, sessions, 5)
    assert list(keep) == [True, False, True, False, True, False, True]


def test_t_statistic_and_holm_adjustment():
    t, p = val._t(np.array([1.0, 1.2, 0.9, 1.1, 1.0, 1.3, 0.8]))
    assert t > 5 and p < 0.001
    assert all(math.isnan(x) for x in val._t(np.array([1.0, 2.0])))


def test_verdict_needs_both_periods():
    ok = {"d_ic_mean": 0.01, "d_ic_t_non_overlapping": 2.5, "d_spread_mean_pct": 0.1}
    bad = {"d_ic_mean": 0.01, "d_ic_t_non_overlapping": 1.2, "d_spread_mean_pct": 0.1}
    assert val.verdict({"periods": {"2019-2022": ok, "2023-now": ok}})["supported"]
    out = val.verdict({"periods": {"2019-2022": ok, "2023-now": bad}})
    assert not out["supported"] and out["per_period"] == {"2019-2022": True, "2023-now": False} and "No evidence" in out["text"]
    assert not val.verdict({"periods": {"2019-2022": ok, "2023-now": dict(ok, d_spread_mean_pct=-0.2)}})["supported"]


# ---------------------------------------------------------------------------
# synthetic market
# ---------------------------------------------------------------------------

def ev_row(date, family):
    return {"star3": True, "family": family, "india_reaction_date": pd.Timestamp(date), "event_id": f"{family}-{date}", "forecast": math.nan,
            "previous": math.nan, "surprise_z": math.nan, "direction": "", "rate_move": math.nan, "released": True}


def make_world(planted: float, n_stocks=300, seed=0):
    """A Nifty, 300 stocks and situations of two kinds, A and B. After an A day the first 100 stocks gain `planted` over the
    Nifty on that day, after a B day the next 100 do."""
    rng = np.random.default_rng(seed)
    n = len(DATES)
    bench_r = 0.008 * rng.standard_normal(n)
    sit_days = list(range(300, 1700, 8))                                          # further apart than any horizon used below
    kind = {d: ("A" if k % 2 == 0 else "B") for k, d in enumerate(sit_days)}
    stock_r = bench_r[:, None] + 0.012 * rng.standard_normal((n, n_stocks))
    for d, k in kind.items():
        grp = slice(0, 100) if k == "A" else slice(100, 200)
        stock_r[d, grp] += planted
    nifty = pd.Series(10000 * np.exp(np.cumsum(bench_r)), index=DATES)
    close = 50 * np.exp(np.cumsum(stock_r, axis=0))
    panel = SimpleNamespace(dates=list(DATES.date), close=close, bench=nifty.to_numpy(), jump_cum=np.zeros_like(close, dtype=np.int32),
                            symbols=[f"S{i}" for i in range(n_stocks)], column=lambda s: int(s[1:]), sectors=["Tech", "Bank"],
                            sector_idx=np.array([0] * 150 + [1] * 150), meta={})
    rows = [ev_row(DATES[d], k) for d, k in kind.items()]
    situations = sit.build_situations(pd.DataFrame(rows), nifty)
    return panel, nifty, situations


@pytest.fixture(scope="module")
def planted():
    return make_world(0.03)


@pytest.fixture(scope="module")
def null():
    return make_world(0.0, seed=1)


def test_relative_returns_match_a_hand_calculation_and_mask_breaks(planted):
    panel, nifty, situations = planted
    jump_panel = SimpleNamespace(**{**panel.__dict__, "jump_cum": panel.jump_cum.copy()})
    row = situations.iloc[10]
    p0 = DATES.get_loc(row["regime_date"])
    jump_panel.jump_cum[p0 + 3:, 7] += 1                                         # a data break inside stock 7's 5-session window
    rr, base = val.relative_returns(jump_panel, situations, horizons=(1, 5))
    s = panel.close[p0 + 5, 3] / panel.close[p0, 3] - 1 - (nifty.iloc[p0 + 5] / nifty.iloc[p0] - 1)
    assert rr[5][10, 3] == pytest.approx(s, abs=1e-5) and np.isnan(rr[5][10, 7]) and np.isfinite(rr[1][10, 7])
    assert base[10] == p0


def test_future_situations_have_no_relative_returns(planted):
    panel, nifty, situations = planted
    fut = situations.copy()
    fut.loc[fut.index[-1], "future"] = True
    rr, _ = val.relative_returns(panel, fut, horizons=(5,))
    assert np.isnan(rr[5][len(fut) - 1]).all()


def test_momentum_is_twelve_minus_one_month_at_the_base_close(planted):
    panel, _, situations = planted
    _, p0 = val.relative_returns(panel, situations.iloc[:3], horizons=(1,))
    m = val.momentum_scores(panel, p0)
    assert m[0, 5] == pytest.approx(panel.close[p0[0] - 21, 5] / panel.close[p0[0] - 252, 5] - 1, rel=1e-5)


# ---------------------------------------------------------------------------
# the event-effect test: it must find a planted effect and find nothing in noise
# ---------------------------------------------------------------------------

def run_effect(world, h=5):
    panel, nifty, situations = world
    idx = sit.SituationIndex(situations)
    rrs, p0 = val.relative_returns(panel, situations, horizons=(h,))
    mom = val.momentum_scores(panel, p0)
    fr = val.event_effect_frame(idx, rrs[h], h, mom, min_stocks=200)
    sessions = pd.DatetimeIndex(pd.to_datetime(panel.dates))
    return fr, val.summarize_effect(fr, sessions, h), sessions


def test_a_planted_event_effect_is_found_in_both_periods(planted):
    fr, summ, _ = run_effect(planted)
    assert len(fr) > 150
    for name in ("2019-2022", "2023-now"):
        p = summ["periods"][name]
        assert p["ic_event"] > p["ic_base"] + 0.05 and p["d_ic_t_non_overlapping"] > 4 and p["d_spread_mean_pct"] > 1.0
    assert val.verdict(summ)["supported"]


def test_noise_gives_no_event_effect(null):
    _, summ, _ = run_effect(null)
    assert not val.verdict(summ)["supported"]
    assert abs(summ["periods"]["all"]["d_ic_mean"]) < 0.03


def test_only_earlier_finished_situations_feed_a_forecast(planted):
    """Changing the realised returns of the last situations must not change any earlier row of the result."""
    panel, nifty, situations = planted
    idx = sit.SituationIndex(situations)
    rrs, p0 = val.relative_returns(panel, situations, horizons=(5,))
    mom = val.momentum_scores(panel, p0)
    a = val.event_effect_frame(idx, rrs[5], 5, mom)
    changed = rrs[5].copy()
    changed[-20:] = np.float32(0.5) * np.sign(np.random.default_rng(2).standard_normal(changed[-20:].shape))
    b = val.event_effect_frame(idx, changed, 5, mom)
    n = len(a) - 25
    pd.testing.assert_series_equal(a["ic_event"].iloc[:n].reset_index(drop=True), b["ic_event"].iloc[:n].reset_index(drop=True))
    pd.testing.assert_series_equal(a["ic_base"].iloc[:n].reset_index(drop=True), b["ic_base"].iloc[:n].reset_index(drop=True))


def test_family_table_applies_holm_and_never_reports_a_smaller_p(planted):
    fr, _, sessions = run_effect(planted)
    out = val.family_effects(fr, sessions, 5, min_n=10)
    assert out["tested"] == 2 and out["significant_holm"] <= out["significant_uncorrected"]
    assert all(r["p_holm"] >= r["p"] for r in out["top"]) and {r["family"] for r in out["top"]} == {"A", "B"}


# ---------------------------------------------------------------------------
# calibration of stock fans
# ---------------------------------------------------------------------------

def test_stock_fans_are_scored_with_coverage_skill_and_a_pass_flag(null):
    panel, nifty, _ = null
    symbols = [f"S{i}" for i in range(0, 60, 6)]
    as_ofs = DATES[800:1500:35]
    out = val.calibrate_members(panel, nifty, as_ofs, symbols, [], horizons=(5, 21), params=sm.SimParams(n_paths=300), group_of={s: "G" for s in symbols})
    st = out["by_horizon"]["5"]["stock"]
    assert st["n"] >= 150 and 0.3 < st["coverage_50"] < 0.7 and "skill_vs_normal" in st and "skill_vs_history" in st and isinstance(st["pass"], bool)
    assert "G" in out["by_group"]


def test_calibration_pass_rule_uses_the_registered_bands():
    good = {"coverage_50": 0.50, "coverage_90": 0.90, "skill_vs_normal": 0.01, "skill_vs_history": 0.02}
    assert val.passes_calibration(good)["pass"]
    assert not val.passes_calibration(dict(good, coverage_50=0.40))["pass"]
    assert not val.passes_calibration(dict(good, coverage_90=0.99))["pass"]
    assert not val.passes_calibration(dict(good, skill_vs_history=-0.001))["pass"]
