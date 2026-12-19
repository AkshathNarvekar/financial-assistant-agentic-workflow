"""Event effects on the size of the Nifty's move: planted effects, the weekday trap, and the honest interval."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from mirofish.events import effects, situations as sit

DATES = pd.bdate_range("2018-01-01", periods=1500)


def make(planted_family="cpi", factor=2.0, weekday=None, n_events=60, seed=5, vol=0.008):
    rng = np.random.default_rng(seed)
    r = vol * rng.standard_normal(len(DATES))
    if weekday is not None:
        r = np.where(DATES.dayofweek == weekday, r * 1.5, r)                          # a naturally busy weekday
    days = [d for d in DATES[300::18]][:n_events] if weekday is None else [d for d in DATES[300:] if d.dayofweek == weekday][::2]      # every other Monday
    if planted_family == "cpi" and weekday is None:
        for d in days:
            r[DATES.get_loc(d)] *= factor
    nifty = pd.Series(10000 * np.exp(np.cumsum(r)), index=DATES)
    rows = [{"star3": True, "family": planted_family, "india_reaction_date": d, "event_id": f"{planted_family}-{d}", "forecast": math.nan, "previous": math.nan,
             "surprise_z": math.nan, "direction": "", "rate_move": math.nan, "released": True} for d in days]
    return nifty, sit.build_situations(pd.DataFrame(rows), nifty)


def test_a_planted_effect_is_found_with_an_interval_around_it():
    nifty, situations = make(factor=2.0)
    t = effects.family_effects(situations, nifty, n_boot=300)
    row = t[t["key"] == "cpi"].iloc[0]
    assert 1.5 < row["ratio"] < 2.6 and row["ci_low"] < row["ratio"] < row["ci_high"] and row["distinct"] and row["t"] > 3 and not row["below_normal"]
    assert row["n"] > 40 and row["label"] == "US CPI inflation" and row["origin"] == "US"


def test_no_effect_gives_an_interval_that_includes_normal():
    nifty, situations = make(factor=1.0)
    row = effects.family_effects(situations, nifty, n_boot=300).query("key == 'cpi'").iloc[0]
    assert row["ci_low"] <= 1.0 <= row["ci_high"] and not row["distinct"]


def test_a_release_that_always_falls_on_a_busy_weekday_is_not_credited_with_the_weekday():
    nifty, situations = make(planted_family="in_iip", weekday=0)                        # every release on a Monday, Mondays are 1.5x busier
    row = effects.family_effects(situations, nifty, n_boot=300).query("key == 'in_iip'").iloc[0]
    assert 0.75 < row["ratio"] < 1.3                                                    # a raw comparison would say about 1.5


def test_small_families_are_left_out_and_groups_get_a_pooled_row():
    nifty, situations = make()
    t = effects.family_effects(situations, nifty, min_n=100, n_boot=100)
    assert t.empty or "cpi" not in set(t["key"])
    t = effects.family_effects(situations, nifty, n_boot=100)
    pool = t[t["pool"]]
    assert list(pool["group"]) == ["us_spillover"] and pool.iloc[0]["n"] == t[t["key"] == "cpi"].iloc[0]["n"]


def test_the_next_day_ratio_is_reported_and_normal_when_only_the_event_day_is_bigger():
    nifty, situations = make(factor=2.0)
    row = effects.family_effects(situations, nifty, n_boot=300).query("key == 'cpi'").iloc[0]
    assert 0.6 < row["next_day_ratio"] < 1.5 and row["next_ci_low"] <= row["next_day_ratio"] <= row["next_ci_high"]


def test_the_result_is_repeatable():
    nifty, situations = make()
    a = effects.family_effects(situations, nifty, n_boot=100, seed=3)
    b = effects.family_effects(situations, nifty, n_boot=100, seed=3)
    pd.testing.assert_frame_equal(a, b)
