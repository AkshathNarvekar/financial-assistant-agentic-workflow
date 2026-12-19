"""Baselines, scoring rules and the Diebold-Mariano test (docs/baselines_plan.md)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from mirofish.forecast import baselines as bl


def _returns(n=2000, sigma=0.01, seed=1):
    return np.random.default_rng(seed).normal(0, sigma, n)


def test_normal_quantiles_symmetric_and_ordered():
    q = bl.normal_quantiles(0.05)
    assert np.all(np.diff(q) > 0) and abs(q[bl.QS19.index(0.5)]) < 1e-12 and len(q) == 19


def test_t_quantiles_unit_variance_scaling():
    t = bl.t_unit_quantiles(5.0)
    assert np.all(np.diff(t) > 0) and abs(t[9]) < 1e-3
    assert t[bl.I95] < bl.normal_quantiles(1.0)[bl.I95] + 1.0   # sanity: finite and moderate
    assert abs(t[bl.I95] + t[bl.I05]) < 1e-3                    # symmetric


def test_pinball_is_zero_for_a_perfect_degenerate_forecast():
    y = np.array([0.01, -0.02])
    q = np.repeat(y[:, None], 19, axis=1)
    assert np.allclose(bl.pinball19(q, y), 0.0)


def test_pinball_matches_closed_form_for_one_point():
    q = np.full((1, 19), 0.0)
    y = np.array([0.02])
    expected = np.mean([max(p * 0.02, (p - 1) * 0.02) for p in bl.QS19])
    assert math.isclose(float(bl.pinball19(q, y)[0]), expected)


def test_ewma_and_har_scale_with_volatility():
    lo, hi = _returns(sigma=0.005), _returns(sigma=0.02)
    for fn in (bl.ewma_normal, bl.har_normal):
        a, b = fn(lo, 5), fn(hi, 5)
        assert (b[bl.I95] - b[bl.I05]) > 2.5 * (a[bl.I95] - a[bl.I05])


def test_garch_recovers_persistent_volatility_and_widens_after_a_shock():
    r = _returns(1500)
    g = bl.GarchFit(r)
    assert 0.0 < g.alpha + g.beta < 0.999 and 4.5 <= g.nu <= 30
    calm = g.quantiles(r, 5)
    shocked = g.quantiles(np.append(r, 0.08), 5)
    assert shocked[bl.I95] - shocked[bl.I05] > calm[bl.I95] - calm[bl.I05]


def test_india_vix_normal_is_the_implied_one_day_move():
    q = bl.india_vix_normal(16.0, 1)
    sigma = 0.16 / math.sqrt(252)
    assert math.isclose(q[bl.I95], math.expm1(1.6448536 * sigma), rel_tol=1e-4)


def test_dm_test_detects_a_better_forecast_and_not_noise():
    rng = np.random.default_rng(3)
    base = rng.normal(1.0, 0.2, 400)
    stat, p = bl.dm_test(base, base - 0.15 + rng.normal(0, 0.05, 400), 1)
    assert stat > 5 and p < 0.01
    noise = rng.normal(1.0, 0.2, 400)
    _, p2 = bl.dm_test(base, noise, 1)
    assert p2 > 0.01


def test_dm_test_lag_makes_overlapping_windows_more_conservative():
    rng = np.random.default_rng(4)
    e = rng.normal(0, 1, 500)
    d_loss = np.convolve(e, np.ones(13) / 13, mode="same") + 0.05      # strongly autocorrelated differences
    _, p_short = bl.dm_test(d_loss + 1.0, np.full(500, 1.0), 1)
    _, p_long = bl.dm_test(d_loss + 1.0, np.full(500, 1.0), 63)
    assert p_long >= p_short


def test_compare_runs_end_to_end_on_a_small_synthetic_series():
    from mirofish.forecast import simulate as sm
    from dataclasses import replace

    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2015-01-01", periods=1700)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates)))), index=dates)
    vix = pd.Series(16.0, index=dates)
    res = bl.compare(close, dates[1300:1600:20], vix, horizons=(1, 5), params=replace(sm.SimParams(), n_paths=200), refit_every=5)
    assert set(res["records"]) >= {"fan", "garch", "har", "india_vix", "ewma_normal"}
    out = bl.summarise(res, split=str(dates[1450].date()))
    assert "all" in out and "1" in out["all"] and "dm_p_fan_better" in out["all"]["1"]["fan_vs"]["garch"]


def test_baseline_rows_read_the_pack_numbers_and_handle_absence():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
    import mf_forecast_text as tx

    assert tx.baseline_rows({}) == []
    fv = lambda s: {"normal63": {"skill": s}, "garch": {"skill": -0.001}, "india_vix": {"skill": 0.02}}
    v = {"baselines": {"periods": {"all": {"1": fv(0.05)}, "2023_onward": {"1": fv(0.01)}}}}
    rows = tx.baseline_rows(v)
    assert rows[0]["vs a plain 63-day spread"] == "+5.0% (all dates), +1.0% (since 2023)"
    assert rows[0]["vs GARCH"].startswith("-0.1%")


def test_trust_charts_build_from_pack_numbers_and_degrade_without_them():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
    import mf_trust_charts as tc

    assert tc.skill_chart({}) is None and tc.coverage_chart({}) is None
    fv = lambda s: {"normal63": {"skill": s}, "garch": {"skill": 0.0}, "india_vix": {"skill": -0.01}}
    v = {"baselines": {"periods": {"all": {"1": fv(0.05), "5": fv(0.02)}, "2023_onward": {"1": fv(0.01)}}},
         "index_by_period": {"all dates": {"1": {"coverage_50": 0.5, "coverage_90": 0.9}}},
         "calibration": {"1": {"stock": {"coverage_50": 0.47, "coverage_90": 0.84}}}}
    assert len(tc.skill_frame(v)) == 9
    assert set(tc.coverage_frame(v)["Series"]) == {"Nifty 50, all dates", "Stocks"}
    tc.skill_chart(v).to_dict(), tc.coverage_chart(v, "coverage_50").to_dict()


def test_trust_verdict_reads_numbers_from_the_pack_and_counts_wins():
    from mirofish.forecast import baselines as _b  # noqa: F401
    import mf_forecast_text as tx

    v = {"baselines": {"verdict": {"1": {"a": "beats", "b": "does not beat"}, "5": {"a": "does not beat", "b": "does not beat"}}},
         "index_by_period": {"all dates": {"1": {"coverage_90": 0.89}, "5": {"coverage_90": 0.88}, "21": {"coverage_90": 0.91}},
                             "2019-2022": {"63": {"coverage_50": 0.42, "coverage_90": 0.86}}, "2023-now": {"63": {"coverage_50": 0.56, "coverage_90": 0.96}}}}
    rows = tx.trust_verdict(v, {"entries": 62, "stamps": ["x"], "resolved": 0, "min_cell": 30}, 5, 30)
    text = " ".join(h + d for _, h, d in rows)
    assert "1 of 4 comparisons" in text and "5 of 30" in text and "62 forecasts frozen" in text and "42% in 2019-22" in text
    assert [r[0] for r in rows] == ["mixed", "none", "none", "wait"]


def test_forest_chart_builds_and_skips_pooled_rows():
    import pandas as pd
    import mf_trust_charts as tc

    e = pd.DataFrame({"label": ["A", "B", "Pool"], "pool": [False, False, True], "n": [10, 12, 22], "ratio": [1.5, 0.9, 1.1],
                      "ci_low": [1.1, 0.6, 1.0], "ci_high": [2.0, 1.3, 1.2], "distinct": [True, False, True]})
    ch = tc.forest_chart(e)
    assert ch is not None and "Pool" not in str(ch.to_dict())
    assert tc.forest_chart(e.iloc[0:0]) is None


def test_reaction_chart_and_calendar_helpers():
    import pandas as pd
    import mf_forecast_home as home
    import mf_trust_charts as tc

    r = pd.DataFrame({"date": ["2024-01-02", "2024-02-01"], "nifty_ret_1": [0.004, -0.01], "surprise_dir": ["above", None]})
    assert tc.reaction_chart(r) is not None and tc.reaction_chart(r.iloc[0:0]) is None
    assert home._val(4.0, "%") == "4%" and home._val(3.75, None) == "3.75" and home._val(float("nan"), None) == ""
    cal = pd.DataFrame({"family": ["us_gdp", "us_gdp", "rbi_policy"], "reaction_date": ["2026-11-17", "2026-11-25", "2026-12-04"], "event_ist": ["a", "b", "c"]})
    out = home._upcoming(cal, "2026-11-17", limit=None)
    assert "2026-11-17" not in set(out["reaction_date"].astype(str)) and len(out) == 2


def _scenario_inputs(n=1400):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(3)
    close = 10000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    state = pd.DataFrame({"date": pd.bdate_range(end="2026-11-17", periods=n), "close": close})
    ev = pd.DataFrame({"offset": [3, 10], "date": pd.to_datetime(["2026-11-20", "2026-12-01"]), "title": ["A", "B"], "mult": [2.0, 1.5]})
    return state, ev, {"params": {"n_paths": 500}, "ordinary_day_factor": 0.9, "overnight_shift": 0.0}


def test_scenarios_are_ordered_and_all_events_matches_the_engine_call():
    from mirofish.forecast import scenario as sc
    from mirofish.forecast import simulate as sm
    import pandas as pd

    state, ev, meta = _scenario_inputs()
    q = sc.compare(state, "2026-11-17", 21, ev, ["2026-11-20"], meta)
    w = {k: sc.width(v, 21) for k, v in q.items()}
    assert w["none"] < w["picked"] < w["all"]
    close = pd.Series(state["close"].to_numpy(), index=pd.DatetimeIndex(state["date"]))
    direct = sm.simulate_index(close, "2026-11-17", 21, sm.SimParams(n_paths=500, keep_paths=0), {3: 2.0, 10: 1.5}, 0.9, 0.0).frame().reset_index()
    assert abs(float(direct[direct.session == 21]["p95"].iloc[0]) - float(q["all"][q["all"].session == 21]["p95"].iloc[0])) < 1e-12
    eff = sc.event_effects(state, "2026-11-17", 21, ev, meta)
    assert list(eff["title"]) == ["A", "B"] and (eff["widening"] > 0).all()


def test_scenario_charts_build():
    import mf_event_charts as ec
    import pandas as pd
    from mirofish.forecast import scenario as sc

    state, ev, meta = _scenario_inputs()
    q = sc.compare(state, "2026-11-17", 21, ev, ["2026-11-20"], meta)
    dates = {i: d for i, d in enumerate(pd.bdate_range("2026-11-18", periods=21), start=1)}
    assert ec.scenario_chart(q["none"], q["picked"], dates, 25000.0, [pd.Timestamp("2026-11-20")]) is not None
    assert ec.effects_chart(sc.event_effects(state, "2026-11-17", 21, ev, meta)) is not None
    assert ec.effects_chart(pd.DataFrame()) is None


def test_backtest_uses_only_data_up_to_the_date_and_returns_the_realised_path():
    import numpy as np
    from mirofish.forecast import scenario

    rng = np.random.default_rng(3)
    d = pd.bdate_range("2018-01-01", periods=1200)
    state = pd.DataFrame({"date": d, "close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(d))))})
    meta = {"params": {"n_paths": 400}}
    lo, hi = scenario.origins(state)
    o = d[900]
    assert lo <= o <= hi
    a = scenario.backtest(state, o, 5, meta)
    b = scenario.backtest(state.assign(close=np.where(state["date"] > o, 1.0, state["close"])), o, 5, meta)
    assert np.allclose(a["quantiles"][["p05", "p95"]], b["quantiles"][["p05", "p95"]])      # nothing after the origin is used
    assert len(a["realized"]) == 5 and a["realized"]["date"].iloc[0] == d[901]
    assert scenario.where_it_fell(a["quantiles"], 5, 0.5) == "above the nine-in-ten range"
    assert scenario.where_it_fell(a["quantiles"], 5, 0.0) == "inside the middle half"


def test_forest_chart_keeps_every_reliably_bigger_type_and_caps_the_rows():
    import mf_trust_charts as tc

    n = 40
    e = pd.DataFrame({"label": [f"r{i}" for i in range(n)], "ratio": np.linspace(2.0, 0.8, n), "ci_low": np.linspace(1.5, 0.6, n), "ci_high": np.linspace(2.5, 1.0, n),
                      "n": 30, "pool": False, "distinct": [i in (30, 31) for i in range(n)]})
    ch = tc.forest_chart(e, top=16)
    labels = {r["label"] for rows in ch.to_dict()["datasets"].values() for r in rows if "label" in r}
    assert len(labels) == 16 and {"r30", "r31"} <= labels


def test_member_scenarios_widen_with_events_and_match_the_direct_run():
    from mirofish.forecast import scenario
    from mirofish.forecast import simulate as sm

    rng = np.random.default_rng(11)
    d = pd.bdate_range("2019-01-01", periods=1400)
    m = rng.normal(0.0003, 0.01, len(d))
    idx = pd.DataFrame({"date": d, "close": 100 * np.exp(np.cumsum(m))})
    stock = pd.Series(50 * np.exp(np.cumsum(1.1 * m + rng.normal(0, 0.008, len(d)))), index=d)
    members = scenario.member_state({"stock:X": stock}, d[-1])
    as_of = d[-1]
    ev = pd.DataFrame({"offset": [3, 7], "date": [as_of + pd.offsets.BDay(3), as_of + pd.offsets.BDay(7)], "title": ["a", "b"], "mult": [2.5, 2.0]})
    meta = {"params": {"n_paths": 500}, "ordinary_day_factor": 0.9, "overnight_shift": 0.0}
    q = scenario.compare(idx, as_of, 10, ev, [ev["date"].iloc[0]], meta, members, "stock:X")
    assert scenario.width(q["none"], 10) < scenario.width(q["picked"], 10) < scenario.width(q["all"], 10)
    params = scenario._params(meta["params"], 500)
    market = sm.simulate_index(pd.Series(idx["close"].to_numpy(), index=d), as_of, 10, params, {3: 2.5, 7: 2.0}, 0.9, 0.0)
    direct = sm.simulate_member(market, stock.rename("stock:X"), pd.Series(idx["close"].to_numpy(), index=d), as_of, params, 0.0, key="stock:X").frame()
    assert np.allclose(q["all"]["p95"].to_numpy(), direct["p95"].to_numpy())


def test_probability_of_crossing_a_level_falls_as_the_level_rises_and_events_do_not_move_the_centre():
    from mirofish.forecast import scenario

    rng = np.random.default_rng(5)
    d = pd.bdate_range("2019-01-01", periods=1300)
    idx = pd.DataFrame({"date": d, "close": 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(d))))})
    ev = pd.DataFrame({"offset": [2], "date": [d[-1] + pd.offsets.BDay(2)], "title": ["a"], "mult": [3.0]})
    meta = {"params": {"n_paths": 800}, "ordinary_day_factor": 0.9, "overnight_shift": 0.0}
    keep: list = []
    scenario.run(idx, d[-1], 5, ev, None, meta, None, keep)
    res = keep[0]
    lo, mid, hi = (scenario.prob_beyond(res, 5, c, True) for c in (-0.02, 0.0, 0.03))
    assert lo > mid > hi and 0.0 <= hi and lo <= 1.0
    assert abs(scenario.prob_beyond(res, 5, 0.01, True) + scenario.prob_beyond(res, 5, 0.01, False) - 1.0) < 0.01


def test_a_shorter_horizon_gives_the_same_numbers_as_slicing_a_longer_run():
    from mirofish.forecast import scenario as sc

    state, ev, meta = _scenario_inputs()
    meta = {**meta, "horizon": 21}
    short, long_ = sc.run(state, "2026-11-17", 5, ev, None, meta), sc.run(state, "2026-11-17", 21, ev, None, meta)
    assert len(short) == 5 and len(long_) == 21
    assert abs(float(short[short.session == 3]["p95"].iloc[0]) - float(long_[long_.session == 3]["p95"].iloc[0])) < 1e-12
