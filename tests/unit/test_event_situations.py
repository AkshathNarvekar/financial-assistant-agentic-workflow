"""Situations: grouping, regime and outcomes at a point in time, nearest past situations, and the diagnostic."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from mirofish.events import situations as sit

SESSIONS = pd.bdate_range("2023-01-02", periods=420)


def nifty(seed=1, drift=0.0003, vol=0.01) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(10000 * np.exp(np.cumsum(drift + vol * rng.standard_normal(len(SESSIONS)))), index=SESSIONS)


def ev(date, family, event_id=None, z=float("nan"), direction="", forecast=float("nan"), previous=float("nan"),
       rate_move=float("nan"), released=True):
    return {"star3": True, "family": family, "india_reaction_date": pd.Timestamp(date), "event_id": event_id or f"{family}-{date}",
            "forecast": forecast, "previous": previous, "surprise_z": z, "direction": direction, "rate_move": rate_move, "released": released}


def events(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


def weights(df, date):
    return json.loads(df[df["date"] == pd.Timestamp(date)].iloc[0]["feature_weights"])


# ---------------------------------------------------------------------------
# grouping and weights
# ---------------------------------------------------------------------------

def test_events_reacting_on_the_same_session_are_one_situation():
    d = SESSIONS[100]
    df = sit.build_situations(events([ev(d, "cpi"), ev(d, "fed_rate"), ev(SESSIONS[110], "nfp")]), nifty())
    assert len(df) == 2
    row = df[df["date"] == d].iloc[0]
    assert row["families"] == "cpi|fed_rate" and row["n_events"] == 2 and row["weight_sum"] == sit.family_weight("cpi") + sit.family_weight("fed_rate")


def test_holidays_and_non_star3_rows_are_left_out():
    rows = [ev(SESSIONS[50], "cpi"), dict(ev(SESSIONS[51], "holiday")), dict(ev(SESSIONS[52], "retail"), star3=False)]
    df = sit.build_situations(events(rows), nifty())
    assert list(df["families"]) == ["cpi"]


def test_earlier_sessions_are_carried_in_at_half_weight_never_above_own_weight():
    a, b = SESSIONS[100], SESSIONS[102]
    df = sit.build_situations(events([ev(a, "fed_rate"), ev(b, "cpi"), ev(SESSIONS[104], "fed_rate")]), nifty())
    w_cpi, w_fed = sit.family_weight("cpi"), sit.family_weight("fed_rate")
    assert weights(df, b) == {"cpi": w_cpi, "fed_rate": 0.5 * w_fed}
    assert weights(df, SESSIONS[104])["fed_rate"] == w_fed            # its own weight wins over the carried-in half weight
    assert "fed_rate" not in weights(df, SESSIONS[110]) if SESSIONS[110] in set(df["date"]) else True


def test_a_release_more_than_three_sessions_back_is_not_carried_in():
    df = sit.build_situations(events([ev(SESSIONS[100], "fed_rate"), ev(SESSIONS[104], "cpi")]), nifty())
    assert weights(df, SESSIONS[104]) == {"cpi": sit.family_weight("cpi")}


def test_surprise_signs_and_rate_direction():
    d = SESSIONS[100]
    rows = [ev(d, "cpi", z=1.2), ev(d, "nfp", z=-0.9), ev(d, "retail", z=0.1), ev(d, "fed_rate", direction="UP", rate_move=0.25),
            ev(SESSIONS[120], "cpi", released=False)]
    df = sit.build_situations(events(rows), nifty())
    assert json.loads(df.iloc[0]["surprise_signs"]) == {"cpi": 1, "nfp": -1, "retail": 0, "fed_rate": 1}
    assert df.iloc[1]["surprise_signs"] == "{}"                      # not released: no surprise known
    assert df.iloc[0]["rate_actual_bp"] == pytest.approx(25.0)


def test_catalogue_events_join_and_rate_decisions_are_skipped(tmp_path):
    cat = tmp_path / "events.yaml"
    d1, d2 = SESSIONS[60], SESSIONS[70]
    cat.write_text(f"""events:
  - {{id: crash, title: x, event_type: GLOBAL_SHOCK, event_date: {d1.date()}, after_close: true}}
  - {{id: budget, title: y, event_type: BUDGET, event_date: {d2.date()}}}
  - {{id: rbi, title: z, event_type: RATE_DECISION, event_date: {SESSIONS[80].date()}}}
""", encoding="utf-8")
    df = sit.build_situations(events([ev(SESSIONS[90], "cpi")]), nifty(), cat)
    got = dict(zip(df["date"], df["families"]))
    assert got[SESSIONS[61]] == "shock_global_shock"                  # after the close: reacts next session
    assert got[d2] == "shock_budget" and SESSIONS[80] not in got
    assert df[df["date"] == SESSIONS[61]].iloc[0]["n_shock"] == 1


# ---------------------------------------------------------------------------
# regime and outcomes at a point in time
# ---------------------------------------------------------------------------

def test_regime_uses_only_closes_before_the_session_and_outcomes_follow_it():
    n1 = nifty()
    d = SESSIONS[300]
    a = sit.build_situations(events([ev(d, "cpi")]), n1).iloc[0]
    n2 = n1.copy()
    n2.iloc[300:] *= 1.5                                              # the session itself and everything after changes
    b = sit.build_situations(events([ev(d, "cpi")]), n2).iloc[0]
    for col in ("vol63", "ret21", "ret252", "dist200"):
        assert a[col] == pytest.approx(b[col], nan_ok=True)
    assert a["regime_date"] == SESSIONS[299]
    assert a["ret_1"] == pytest.approx(n1.iloc[300] / n1.iloc[299] - 1) and a["end_1"] == d
    assert a["ret_5"] == pytest.approx(n1.iloc[304] / n1.iloc[299] - 1)
    assert b["ret_1"] != pytest.approx(a["ret_1"])


def test_outcomes_are_missing_when_the_window_is_not_finished():
    d = SESSIONS[-10]
    row = sit.build_situations(events([ev(d, "cpi")]), nifty()).iloc[0]
    assert not math.isnan(row["ret_5"]) and math.isnan(row["ret_21"]) and pd.isna(row["end_21"])


def test_a_future_session_has_no_outcomes_and_a_stale_regime():
    d = SESSIONS[-1] + pd.offsets.BDay(10)
    row = sit.build_situations(events([ev(d, "fed_rate", released=False)]), nifty()).iloc[0]
    assert bool(row["future"]) and math.isnan(row["ret_1"]) and row["regime_date"] == SESSIONS[-1]
    assert not math.isnan(row["vol63"])


# ---------------------------------------------------------------------------
# nearest past situations
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def table():
    rows = []
    for i, d in enumerate(SESSIONS[70:380:3]):
        fam = ["cpi", "nfp", "fed_rate", "retail"][i % 4]
        rows.append(ev(d, fam, z=(1.0 if i % 2 else -1.0)))
        if i % 5 == 0:
            rows.append(ev(d, "fed_rate"))
    return sit.build_situations(events(rows), nifty())


def test_identical_situation_is_the_closest_and_distance_is_zero(table):
    idx = sit.SituationIndex(table)
    target = table[(table["date"] > SESSIONS[200]) & (table["families"] == "cpi")].iloc[0]
    other_dates = table[(table["families"] == "cpi") & (table["date"] < target["date"])]
    nb = idx.query(json.loads(target["feature_weights"]), None, SESSIONS[-1], 5, exclude=target["date"])
    assert nb.table.iloc[0]["distance"] == pytest.approx(0.0) and len(other_dates) > 5
    assert target["date"] not in set(nb.table["date"])                # never its own neighbour
    assert (np.diff(nb.table["distance"].to_numpy()) >= -1e-12).all()
    assert nb.table["weight"].sum() == pytest.approx(1.0)


def test_only_situations_with_a_finished_outcome_window_are_candidates(table):
    idx = sit.SituationIndex(table)
    as_of = SESSIONS[200]
    nb = idx.query({"cpi": 3.0}, None, as_of, 21)
    ends = table.set_index("date").loc[nb.table["date"], "end_21"]
    assert (ends <= as_of).all() and nb.n_candidates == int((table["end_21"] <= as_of).sum())


def test_the_search_is_empty_when_nothing_has_finished(table):
    idx = sit.SituationIndex(table)
    nb = idx.query({"cpi": 3.0}, None, SESSIONS[0], 5)
    assert nb.weak and nb.n_candidates == 0 and nb.table.empty


def test_an_unseen_combination_is_flagged_weak(table):
    idx = sit.SituationIndex(table)
    nb = idx.query({"in_budget": 3.0, "shock_geopolitical": 3.0}, None, SESSIONS[-1], 5)
    assert nb.weak and "away" in nb.reason or "within" in nb.reason


def test_conditioning_on_a_surprise_keeps_only_matching_past_situations(table):
    idx = sit.SituationIndex(table)
    hot = idx.query({"cpi": 3.0}, None, SESSIONS[-1], 1, surprise_signs={"cpi": 1})
    cold = idx.query({"cpi": 3.0}, None, SESSIONS[-1], 1, surprise_signs={"cpi": -1})
    signs = {d: json.loads(s).get("cpi") for d, s in zip(table["date"], table["surprise_signs"])}
    assert all(signs[d] == 1 for d in hot.table["date"]) and all(signs[d] == -1 for d in cold.table["date"])
    assert hot.n_candidates + cold.n_candidates <= int(table["end_1"].notna().sum())


def test_regime_breaks_ties_between_equal_event_matches(table):
    idx = sit.SituationIndex(table)
    cpi_rows = table[table["families"] == "cpi"]
    calm = cpi_rows.iloc[len(cpi_rows) // 2]
    q = idx.regime_of(int(table.index[table["date"] == calm["date"]][0]))
    far = dict(q, vol63=q["vol63"] * 4, ret21=q["ret21"] + 0.5)
    near_nb = idx.query({"cpi": 3.0}, q, SESSIONS[-1], 1, exclude=calm["date"])
    far_nb = idx.query({"cpi": 3.0}, far, SESSIONS[-1], 1, exclude=calm["date"])
    assert near_nb.table["distance"].iloc[0] < far_nb.table["distance"].iloc[0]


def test_effective_n_is_between_one_and_k(table):
    nb = sit.SituationIndex(table).query({"cpi": 3.0}, None, SESSIONS[-1], 1)
    assert 1.0 <= nb.effective_n <= len(nb.table) + 1e-9


def test_upcoming_situations_are_described_from_finished_past_ones_only():
    rows = [ev(d, ["cpi", "nfp", "fed_rate"][i % 3]) for i, d in enumerate(SESSIONS[70:380:3])]
    rows.append(ev(SESSIONS[-1] + pd.offsets.BDay(3), "cpi", released=False))
    df = sit.build_situations(events(rows), nifty())
    out = sit.describe_upcoming(df, SESSIONS[-1], horizon=5)
    assert len(out) == 1 and out.iloc[0]["families"] == "cpi" and out.iloc[0]["n_candidates"] > 20
    assert out.iloc[0]["p25_5"] <= out.iloc[0]["median_5"] <= out.iloc[0]["p75_5"]
    assert out.iloc[0]["best_distance"] < 0.5


# ---------------------------------------------------------------------------
# diagnostic
# ---------------------------------------------------------------------------

def test_event_day_effect_sees_bigger_moves_on_reacting_days():
    n = nifty(vol=0.005)
    days = list(SESSIONS[50:400:7])
    for d in days:
        i = n.index.get_loc(d)
        n.iloc[i:] *= 1.03                                            # a 3% jump on every reacting day
    df = sit.build_situations(events([ev(d, "cpi") for d in days]), n)
    out = sit.event_day_effect(df, n, min_n=10)
    assert out["all"]["ratio"] > 2 and out["all"]["welch_t"] > 3 and "cpi" in out["by_family"]


def test_wilson_interval_contains_the_rate_and_shrinks_with_n():
    lo, hi = sit._wilson(55, 100)
    assert lo < 0.55 < hi
    lo2, hi2 = sit._wilson(550, 1000)
    assert (hi2 - lo2) < (hi - lo)


def test_walk_forward_runs_and_reports_its_caveat(table):
    out = sit.walk_forward(table, horizon=5, start=str(SESSIONS[150].date()))
    assert out["n"] > 20 and set(out["direction"]) == {"neighbors", "always_up", "momentum_12m"}
    assert "overlapping" in out["caveat"] and out["size"]["mae_vol_x_event_ratio_pct"] > 0
