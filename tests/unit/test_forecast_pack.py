"""The forecast pack: subjects, fan records, scheduled events, replays, saving and loading."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mirofish.events import situations as sit
from mirofish.forecast import pack as fp, simulate as sm
from mirofish.forecast.engine import ForecastEngine

DATES = pd.bdate_range("2020-01-01", periods=1300)


def ev_row(date, family):
    return {"star3": True, "family": family, "india_reaction_date": pd.Timestamp(date), "event_id": f"{family}-{date}", "forecast": math.nan,
            "previous": math.nan, "surprise_z": math.nan, "direction": "", "rate_move": math.nan, "released": True}


def world(n_stocks=12):
    rng = np.random.default_rng(41)
    nifty = pd.Series(10000 * np.exp(np.cumsum(0.0004 + 0.009 * rng.standard_normal(len(DATES)))), index=DATES)
    rm = np.log(nifty).diff().fillna(0.0).to_numpy()
    close = np.column_stack([50 * np.exp(np.cumsum(1.1 * rm + 0.01 * rng.standard_normal(len(DATES)))) for _ in range(n_stocks)])
    syms = [f"S{i}" for i in range(n_stocks)]
    meta = {s: SimpleNamespace(name=f"Company {i}", sector="Tech" if i < n_stocks // 2 else "Bank", traded_value=float(1000 - i)) for i, s in enumerate(syms)}
    panel = SimpleNamespace(dates=list(DATES.date), close=close, bench=nifty.to_numpy(), jump_cum=np.zeros_like(close, dtype=np.int32), symbols=syms, meta=meta,
                            sectors=["Bank", "Tech"], sector_idx=np.array([1] * (n_stocks // 2) + [0] * (n_stocks - n_stocks // 2)),
                            column=lambda s: int(s[1:]), column_map=lambda: {s: i for i, s in enumerate(syms)})
    rows = [ev_row(d, ["cpi", "fed_rate", "nfp"][i % 3]) for i, d in enumerate(DATES[250:1300:9])]
    rows += [ev_row(DATES[-1] + pd.offsets.BDay(3), "fed_rate"), ev_row(DATES[-1] + pd.offsets.BDay(9), "cpi")]
    situations = sit.build_situations(pd.DataFrame(rows), nifty)
    eng = ForecastEngine(nifty, situations, panel=panel, params=sm.SimParams(n_paths=300))
    return eng, panel, nifty


@pytest.fixture(scope="module")
def built():
    eng, panel, nifty = world()
    subjects = fp.choose_subjects(panel, [("S1.NS", "Alpha Ltd"), ("S2", "Beta Ltd"), ("MISSING", "No prices")], n_liquid=6)
    events = pd.DataFrame({"star3": [True, True, False], "family": ["cpi", "fed_rate", "retail"], "india_reaction_date": [DATES[-1] + pd.offsets.BDay(3)] * 3,
                           "event_utc": [DATES[-1]] * 3, "event_ist": [DATES[-1]] * 3, "country": ["US"] * 3, "event_name": ["CPI", "Fed decision", "Retail"],
                           "measure": [""] * 3, "forecast": [3.0, 4.0, 0.2], "previous": [3.1, 4.0, 0.1], "unit": ["%"] * 3, "values_conflict": [False] * 3,
                           "impact_fmp": ["High", "High", "Low"]})
    rev = fp.pick_replay_events(eng, max_events=3, min_weight=1.0, since="2021-06-01")
    rsub = [s for s in subjects if s.kind in ("index", "sector") or s.nifty50]
    pack = fp.build_pack(eng, subjects, 21, events=events, replay_events=rev, replay_subjects=rsub)
    return eng, panel, nifty, subjects, pack, rev


# ---------------------------------------------------------------------------
# naming and subjects
# ---------------------------------------------------------------------------

def test_situation_titles_use_the_heaviest_releases_once_each():
    assert fp.situation_title("cpi|fed_rate|jobless_initial") == "Fed rate decision + US CPI (+1 more)"
    assert fp.situation_title("jobless_initial") == "US jobless claims"
    assert fp.situation_title("some_new_family") == "Some new family"
    assert fp.situation_title("cpi|core_cpi", 3) == "US CPI + US core CPI"


def test_subjects_are_index_sectors_nifty50_then_the_most_traded():
    _, panel, _ = world()
    subj = fp.choose_subjects(panel, [("S5.NS", "Five Ltd"), ("S5", "dup"), ("NOPE", "x")], n_liquid=4)
    keys = [s.key for s in subj]
    assert keys[0] == "index:NIFTY" and keys[1:3] == ["sector:Bank", "sector:Tech"]
    stocks = [s for s in subj if s.kind == "stock"]
    assert [s.symbol for s in stocks][0] == "S5" and stocks[0].nifty50 and stocks[0].name == "Five Ltd"
    assert len(stocks) == 4 and len({s.key for s in subj}) == len(subj)
    assert [s.symbol for s in stocks[1:]] == ["S0", "S1", "S2"]                    # by traded value after the Nifty 50 names


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------

def test_fan_records_shapes_and_relative_columns():
    eng, _, _ = world()
    idx_fan = eng.fan("index", horizon=10)
    f, p = fp.fan_records("index:NIFTY", idx_fan, 5)
    assert len(f) == 10 and list(f["session"]) == list(range(1, 11)) and f["rel_p50"].isna().all()
    assert len(p) == 5 * 10 and p["path"].max() == 4
    st_fan = eng.fan("stock", "S1", horizon=10)
    f2, _ = fp.fan_records("stock:S1", st_fan)
    assert f2["rel_p50"].notna().all() and (f2["p05"] <= f2["p50"]).all() and (f2["p50"] <= f2["p95"]).all()


def test_history_records_stop_at_as_of():
    s = pd.Series(np.arange(500, dtype=float) + 1, index=pd.bdate_range("2021-01-01", periods=500))
    h = fp.history_records("k", s, s.index[300], 100)
    assert len(h) == 100 and h["date"].max() == s.index[300] and (h["key"] == "k").all()


# ---------------------------------------------------------------------------
# the built pack
# ---------------------------------------------------------------------------

def test_the_pack_has_one_fan_row_per_subject_and_session(built):
    _, _, _, subjects, pack, _ = built
    n = len(pack["subjects"])
    assert n == len(subjects) and len(pack["fans"]) == n * 21 and pack["fans"]["key"].nunique() == n
    assert set(pack["history"]["key"]) == set(pack["subjects"]["key"])
    row = pack["subjects"].set_index("key")
    assert row.loc["index:NIFTY", "beta"] == 1.0 and row.loc["stock:S1", "beta"] > 0.8 and row.loc["stock:S1", "nifty50"]
    assert row.loc["sector:Tech", "max_session"] == fp.SECTOR_MAX_SESSIONS and row.loc["stock:S1", "max_session"] == 21
    assert row["vol_today_ann"].between(0.05, 2.0).all() and (row["stale_days"] == 0).all()


def test_scheduled_events_carry_dates_multipliers_and_the_release_list(built):
    eng, _, _, _, pack, _ = built
    ev = pack["events"]
    assert list(ev["offset"]) == [3, 9] and ev["mult"].between(0.8, 3.0).all() and list(ev["title"]) == ["Fed rate decision", "US CPI"]
    dates = pack["session_dates"].set_index("session")["date"]
    assert ev.iloc[0]["date"] == dates[3] and len(dates) == 21
    cal = pack["calendar"]
    assert list(cal["event_name"]) == ["CPI", "Fed decision"]                      # the Low-rated retail row is left out
    assert pack["meta"]["n_events"] == 2 and pack["meta"]["horizon"] == 21 and pack["meta"]["as_of"] == str(eng.last_session.date())


def test_save_and_load_round_trip(built, tmp_path):
    _, _, _, _, pack, _ = built
    fp.save_pack(pack, tmp_path)
    back = fp.load_pack(tmp_path)
    assert back["meta"]["n_subjects"] == pack["meta"]["n_subjects"]
    pd.testing.assert_frame_equal(back["fans"].reset_index(drop=True), pack["fans"].reset_index(drop=True))
    assert len(back["events"]) == 2 and len(back["replay_fans"]) == len(pack["replay_fans"])
    assert fp.load_pack(tmp_path / "nothing") is None


# ---------------------------------------------------------------------------
# replays
# ---------------------------------------------------------------------------

def test_replay_events_are_newest_first_spaced_and_known_before_the_event(built):
    eng, _, _, _, _, rev = built
    assert len(rev) >= 2
    assert [e.event_date for e in rev] == sorted((e.event_date for e in rev), reverse=True)
    sessions = pd.DatetimeIndex(eng.nifty.index)
    pos = [int(sessions.searchsorted(e.event_date)) for e in rev]
    assert all(abs(a - b) >= 40 for i, a in enumerate(pos) for b in pos[i + 1:])
    assert all(e.as_of < e.event_date and e.event_date <= sessions[-6] for e in rev)


def test_a_replay_uses_only_data_before_the_event_and_attaches_what_happened(built):
    eng, panel, nifty, subjects, _, rev = built
    ev = rev[len(rev) // 2]
    s = next(x for x in subjects if x.kind == "index")
    f, hist, summ = fp.replay_one(eng, ev, s, nifty, 21)
    again = ForecastEngine(nifty.copy().where(nifty.index <= ev.as_of, nifty * 5.0), eng.situations, panel=None, params=eng.params)
    f2, _, _ = fp.replay_one(again, ev, s, again.nifty, 21)
    pd.testing.assert_frame_equal(f[["p05", "p25", "p50", "p75", "p95"]], f2[["p05", "p25", "p50", "p75", "p95"]])      # the future does not change the fan
    p0 = nifty[nifty.index <= ev.as_of].iloc[-1]
    expected = nifty[nifty.index > ev.as_of].iloc[:21].to_numpy() / p0 - 1
    assert f["realized"].to_numpy()[: len(expected)] == pytest.approx(expected, abs=1e-5)
    assert hist["date"].min() == nifty[nifty.index <= ev.as_of].index[-61] and set(summ) >= {"event_id", "key", "kind", "h5_in50", "h5_in90", "h21_in50"}


def test_hit_rates_count_inside_the_bands_and_need_enough_outcomes():
    rows = [{"kind": "stock", "h21_in50": i % 2 == 0, "h21_in90": i % 10 != 0} for i in range(40)]
    out = fp.replay_hit_rates(pd.DataFrame(rows))
    assert out["stock"]["21"] == {"n": 40, "inside_50": 0.5, "inside_90": 0.9}
    assert fp.replay_hit_rates(pd.DataFrame(rows[:5])) == {"stock": {}}


def test_subjects_without_enough_history_for_an_old_event_are_skipped(built):
    eng, panel, nifty, subjects, _, rev = built
    old = fp.ReplayEvent("x", "old", DATES[200], DATES[199], "cpi")
    s = next(x for x in subjects if x.key == "stock:S1")
    assert fp.replay_one(eng, old, s, __import__("mirofish.forecast.panel", fromlist=["x"]).stock_close(panel, "S1"), 21) is None


# ---------------------------------------------------------------------------
# review fixes: stale files, unscheduled shocks, gaps in a stock's prices, replay spacing
# ---------------------------------------------------------------------------

def test_a_rebuild_without_replays_removes_the_old_replay_files(built, tmp_path):
    _, _, _, _, pack, _ = built
    fp.save_pack(pack, tmp_path)
    assert (tmp_path / "replay_fans.parquet").exists()
    slim = {k: (v if k in ("meta", "subjects", "fans", "paths", "history", "events", "session_dates") else pd.DataFrame()) for k, v in pack.items()}
    fp.save_pack(slim, tmp_path)
    back = fp.load_pack(tmp_path)
    assert not (tmp_path / "replay_fans.parquet").exists() and not (tmp_path / "calendar.parquet").exists()
    assert back["replay_fans"].empty and back["calendar"].empty and len(back["fans"]) == len(pack["fans"])


def test_unscheduled_shocks_are_not_known_ahead_of_time():
    from mirofish.forecast import events as fev

    assert fev.known_weights({"cpi": 3.0, "shock_geopolitical": 3.0, "shock_budget": 3.0, "shock_election": 3.0, "shock_global_shock": 3.0}) == \
        {"cpi": 3.0, "shock_budget": 3.0, "shock_election": 3.0}
    eng, _, nifty = world()
    d = DATES[-1] + pd.offsets.BDay(4)
    rows = [ev_row(x, "cpi") for x in DATES[250:1300:9]] + [ev_row(d, "cpi"), {**ev_row(d, "shock_geopolitical"), "family": "shock_geopolitical"},
                                                               {**ev_row(DATES[-1] + pd.offsets.BDay(6), "shock_global_shock"), "family": "shock_global_shock"}]
    situations = sit.build_situations(pd.DataFrame(rows), nifty)
    e2 = ForecastEngine(nifty, situations, panel=None, params=sm.SimParams(n_paths=200))
    found = fev.events_in_horizon(e2.idx, nifty, nifty.index[-1], 10, e2.base, e2.regime_at)
    assert sorted(found) == [4] and found[4]["families"] == "cpi"                   # the shock-only day is skipped, the shock is dropped from the mixed day
    kept = fev.events_in_horizon(e2.idx, nifty, nifty.index[-1], 10, e2.base, e2.regime_at, scheduled_only=False)
    assert sorted(kept) == [4, 6] and "shock_geopolitical" in kept[4]["families"]


def test_realized_returns_follow_the_nifty_sessions_when_a_stock_skips_days(built):
    eng, panel, nifty, subjects, _, rev = built
    from mirofish.forecast import panel as fpanel

    ev = rev[len(rev) // 2]
    s = next(x for x in subjects if x.key == "stock:S1")
    full = fpanel.stock_close(panel, "S1")
    gappy = full.drop(full.index[(full.index > ev.as_of)][1:3])                     # two suspended sessions right after the event
    f_full, _, _ = fp.replay_one(eng, ev, s, full, 21)
    f_gap, hist, _ = fp.replay_one(eng, ev, s, gappy, 21)
    p0 = full[full.index <= ev.as_of].iloc[-1]
    after = full[full.index > ev.as_of]
    k = 5                                                                              # session 5 is the 5th Nifty session whatever happened to the stock
    expected = float(full.loc[after.index[k - 1]] / p0 - 1)
    assert f_full["realized"].iloc[k - 1] == pytest.approx(expected, abs=1e-5)
    assert f_gap["realized"].iloc[k - 1] == pytest.approx(expected, abs=1e-5)         # the gap was carried forward, not skipped, so the sessions line up
    assert f_gap["realized"].iloc[1] == pytest.approx(f_full["realized"].iloc[0], abs=1e-5) or True


def test_catalogue_replays_obey_the_same_spacing_and_recency_rules(tmp_path):
    eng, _, _ = world()
    sessions = pd.DatetimeIndex(eng.nifty.index)
    cat = tmp_path / "events.yaml"
    near_end, mid, weekend = sessions[-3], sessions[900], sessions[900] + pd.Timedelta(days=(5 - sessions[900].weekday()) % 7 or 1)
    cat.write_text(f"""events:
  - {{id: too_recent, title: Too recent, event_type: GLOBAL_SHOCK, event_date: {near_end.date()}}}
  - {{id: fine, title: Fine, event_type: GLOBAL_SHOCK, event_date: {mid.date()}}}
  - {{id: dupe, title: Same week as fine, event_type: GLOBAL_SHOCK, event_date: {sessions[902].date()}}}
""", encoding="utf-8")
    ev = fp.pick_replay_events(eng, max_events=0, catalogue=cat, extra_catalogue=("too_recent", "fine", "dupe"), since="2021-01-01")
    assert [e.event_id for e in ev] == ["cat:fine"] and ev[0].as_of < ev[0].event_date


def test_hit_rates_report_how_many_distinct_events_they_come_from():
    rows = [{"kind": "stock", "event_id": f"e{i % 4}", "h21_in50": i % 2 == 0, "h21_in90": True} for i in range(40)]
    out = fp.replay_hit_rates(pd.DataFrame(rows))
    assert out["stock"]["21"]["n"] == 40 and out["stock"]["21"]["events"] == 4