"""Impact engine: loader, event study, shrinkage, contract, agent, validation protocol.

All fixtures are small synthetic series written to tmp dirs; nothing depends on the
real archives. The two real-data tests skip when the archives are absent.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mirofish.agents.layer3_intelligence import event_analogue_agent as ea
from mirofish.agents.layer3_intelligence.event_impact_agent import (
    EventImpactAgent,
    evidence_level,
    validation_passed,
)
from mirofish.contracts.base import DataQuality
from mirofish.contracts.impact import EventImpactOutput
from mirofish.contracts.shock import EventShock
from mirofish.core.config import Config
from mirofish.core.context import RunContext
from mirofish.impact import loader, shrinkage, study, validation

START = date(2019, 1, 1)


# -- synthetic data ------------------------------------------------------------
def weekdays(n: int, start: date = START) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def series(dates: list[date], closes) -> pd.Series:
    return pd.Series(np.asarray(closes, float), index=pd.DatetimeIndex(pd.to_datetime(dates)))


def flat_panel(n=60, jump_at: dict[str, tuple[int, float]] | None = None, as_of=None):
    """Nifty flat at 100. Stocks S0..: flat at 50, with an optional one-off step
    (index, factor) applied from that session on."""
    dates = weekdays(n)
    bench = series(dates, np.full(n, 100.0))
    stocks = {}
    for name in ("S0", "S1", "S2", "S3"):
        px = np.full(n, 50.0)
        if jump_at and name in jump_at:
            i, f = jump_at[name]
            px[i:] *= f
        stocks[name] = series(dates, px)
    meta = {s: loader.SymbolMeta(s, sector="Alpha") for s in stocks}
    return dates, loader.build_panel(stocks, bench, meta, as_of=as_of)


def write_csv(path: Path, dates: list[date], closes) -> None:
    pd.DataFrame({"Date": [d.isoformat() for d in dates], "Close": closes}).to_csv(path, index=False)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Archive + panel cache + latest.csv on disk, 12 stocks in 2 sectors, 3 past
    RATE_DECISION events, and a catalogue file."""
    arch, panel_dir, cyc = tmp_path / "arch", tmp_path / "panel", tmp_path / "cycle"
    for d in (arch, panel_dir, cyc):
        d.mkdir()
    n = 900
    dates = weekdays(n)
    rng = np.random.default_rng(7)
    write_csv(arch / "_NSEI.csv", dates, 1000 * np.cumprod(1 + rng.normal(0.0003, 0.008, n)))
    rows = []
    for i in range(12):
        sector = "Banks" if i < 6 else "Tech"
        px = 100 * np.cumprod(1 + rng.normal(0.0003, 0.015, n))
        write_csv(arch / f"STK{i}.NS.csv", dates, px)
        rows.append(
            f"STK{i}.NS,Stock {i} Ltd,{sector},{dates[-1]},{px[-1]},EXPANSION,0.5,low,,,"
            f"0,0,0,0,0,,0,10,50,1,1,5,{(i + 1) * 10}.5,FMP"
        )
    header = ("ticker,company_name,sector,as_of_date,close,cycle_phase,cycle_confidence,"
              "transition_risk,pending_phase,dwell_progress,composite_score,zigzag_score,"
              "stc_score,trend_score,candlestick_score,harmonic_pattern,gann_score,pe_ratio,"
              "pe_percentile_vs_universe,pb_ratio,dividend_yield_percent,"
              "earnings_quarterly_growth_percent,avg_traded_value_cr,fundamentals_source")
    (cyc / "latest.csv").write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

    events = [
        {"id": f"rate_{k}", "title": f"Rate event {k}", "event_type": "RATE_DECISION",
         "event_date": dates[idx], "source_url": "https://example.org", "verified_on": date(2026, 1, 1)}
        for k, idx in enumerate((200, 400, 600))
    ]
    cat = tmp_path / "events.yaml"
    cat.write_text(yaml.safe_dump({"events": [
        {**e, "event_date": e["event_date"].isoformat(), "verified_on": "2026-01-01"} for e in events
    ]}), encoding="utf-8")

    monkeypatch.setenv("LOCAL_HISTORY_PATH", str(arch))
    monkeypatch.setenv("MIROFISH_PANEL_CACHE", str(panel_dir))
    monkeypatch.setenv("MARKET_CYCLE_DATA_DIR", str(cyc))
    return {"dates": dates, "catalogue": cat, "arch": arch, "panel": panel_dir, "cycle": cyc}


def make_ctx(world, event_date: date | None, as_of: date | None = None, event=True) -> RunContext:
    cfg = Config()
    ev = (
        EventShock(title="Shock now", event_type="RATE_DECISION", event_date=event_date)
        if event and event_date else None
    )
    return RunContext(as_of=as_of or world["dates"][-1], offline=True, config=cfg, event=ev)


def make_agent(world) -> EventImpactAgent:
    agent = EventImpactAgent(config=Config())
    agent.params["catalogue_path"] = str(world["catalogue"])
    return agent


def run(agent, ctx):
    return asyncio.run(agent.run(ctx))


# -- calendar helpers ----------------------------------------------------------
def test_helpers_match_event_analogue():
    dates = weekdays(300)
    for d in (dates[10], dates[10] - timedelta(days=1), dates[250], date(2018, 1, 1)):
        for ac in (False, True):
            assert study.base_index(dates, d, ac) == ea.base_index(dates, d, ac)
        assert study.is_realised(dates, d, 21) == ea.is_realised(dates, d, 21)
    vals = sorted([3.0, 1.0, 4.0, 1.5, 9.0])
    for q in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert study.quantile(vals, q) == ea.quantile(vals, q)


# -- loader --------------------------------------------------------------------
def test_point_in_time_panel_has_no_bars_after_as_of():
    dates, full = flat_panel(60)
    as_of = dates[30]
    _, cut = flat_panel(60, as_of=as_of)
    assert cut.dates[-1] == as_of and len(cut.dates) == 31
    assert cut.close.shape == (31, 4) and len(cut.bench) == 31


def test_future_prices_cannot_change_a_point_in_time_study():
    n = 80
    dates = weekdays(n)
    base = np.full(n, 50.0)
    junk = base.copy()
    junk[50:] = 5000.0                       # absurd values after as_of
    as_of = dates[45]
    cat = [{"id": "e", "title": "E", "event_type": "RATE_DECISION", "event_date": dates[10]}]

    def stats(px):
        stocks = {f"S{i}": series(dates, px) for i in range(12)}
        meta = {s: loader.SymbolMeta(s, sector="Alpha") for s in stocks}
        p = loader.build_panel(stocks, series(dates, np.full(n, 100.0)), meta, as_of=as_of)
        return study.run_impact_study(p, cat, "RATE_DECISION", as_of)

    a, b = stats(base), stats(junk)
    assert a.n_events == b.n_events == 1
    np.testing.assert_allclose(a.stock_stats[21].median, b.stock_stats[21].median)


def test_merge_series_dedupes_by_date_and_archive_wins():
    d = weekdays(5)
    arch = series(d[:3], [1, 2, 3])
    pan = series(d[2:], [99, 4, 5])           # d[2] duplicated with a different value
    m = loader.merge_series(arch, pan)
    assert list(m.values) == [1, 2, 3, 4, 5]
    assert loader.merge_series(None, None) is None


def test_loader_merges_archive_and_panel_cache(tmp_path):
    arch, pan = tmp_path / "a", tmp_path / "p"
    arch.mkdir(), pan.mkdir()
    d = weekdays(40)
    write_csv(arch / "_NSEI.csv", d, np.full(40, 100.0))
    write_csv(arch / "AAA.NS.csv", d[:25], np.full(25, 10.0))
    pd.DataFrame({"date": pd.to_datetime(d[20:]), "close": np.full(20, 10.0)}).to_parquet(
        pan / "AAA.NS.parquet")
    pd.DataFrame({"date": pd.to_datetime(d), "close": np.full(40, 7.0)}).to_parquet(
        pan / "BBB.NS.parquet")
    panel = loader.load_panel(None, Config(), archive=arch, panel_dir=pan,
                              universe_csv=tmp_path / "missing.csv")
    assert panel.symbols == ["AAA", "BBB"]
    assert np.isfinite(panel.close[:, 0]).all()           # archive + panel cover all 40
    assert panel.sources["symbols_both"] == 1 and panel.sources["symbols_panel_only"] == 1
    assert any("universe file" in n for n in panel.notes)  # missing latest.csv tolerated
    assert panel.sectors == []


def test_loader_empty_when_no_data(tmp_path):
    panel = loader.load_panel(None, Config(), archive=tmp_path / "x", panel_dir=tmp_path / "y",
                              universe_csv=tmp_path / "z.csv")
    assert panel.empty and panel.notes


def test_universe_conversion(world):
    meta = loader.read_universe(world["cycle"] / "latest.csv")
    assert meta["STK0"].sector == "Banks" and meta["STK0"].phase == "Expansion"
    assert meta["STK0"].traded_value == pytest.approx(10.5 * 1e7)


# -- event study maths ---------------------------------------------------------
def test_relative_return_maths_and_t0():
    dates, _ = flat_panel(60)
    n = 60
    ev_date = dates[20]
    # S0 steps up 10% from the event session itself; bench: +2% from session 22
    stocks = {}
    for k in range(12):
        px = np.full(n, 50.0)
        if k == 0:
            px[20:] *= 1.10
        stocks[f"S{k}"] = series(dates, px)
    bpx = np.full(n, 100.0)
    bpx[22:] *= 1.02
    meta = {s: loader.SymbolMeta(s, sector="Alpha") for s in stocks}
    panel = loader.build_panel(stocks, series(dates, bpx), meta)
    cat = [{"id": "e", "title": "E", "event_type": "RATE_DECISION", "event_date": ev_date}]
    st = study.run_impact_study(panel, cat, "RATE_DECISION", dates[-1])
    assert st.windows[0].base_idx == 19            # last close BEFORE the event date
    s0 = panel.symbols.index("S0")
    # h=1: S0 +10%, bench 0 -> +10 relative
    assert st.stock_stats[1].median[s0] == pytest.approx(10.0)
    # h=5: S0 still +10, bench +2 -> +8 relative
    assert st.stock_stats[5].median[s0] == pytest.approx(8.0)
    # other stocks: 0 - 2 = -2
    assert st.stock_stats[5].median[panel.symbols.index("S1")] == pytest.approx(-2.0)
    assert st.market[5]["median"] == pytest.approx(2.0)
    # sector average of 12 members: (10*1 + 0*11)/12 - 2
    assert st.sector_stats[5].median[0] == pytest.approx(8.0 / 12 * 1 + (-2.0) * 11 / 12, abs=1e-6)


def test_after_close_event_uses_event_day_close_as_t0():
    dates, _ = flat_panel(60)
    cat = [{"id": "e", "title": "E", "event_type": "RATE_DECISION",
            "event_date": dates[20], "after_close": True}]
    wins, _ = study.select_events(dates, cat, "RATE_DECISION")
    assert wins[0].base_idx == 20


def test_select_events_filters_type_shock_and_realisation():
    dates = weekdays(100)
    cat = [
        {"id": "a", "title": "A", "event_type": "RATE_DECISION", "event_date": dates[10]},
        {"id": "b", "title": "B", "event_type": "BUDGET", "event_date": dates[11]},
        {"id": "c", "title": "Shock", "event_type": "RATE_DECISION", "event_date": dates[30]},
        {"id": "d", "title": "D", "event_type": "RATE_DECISION", "event_date": dates[95]},   # not realised
        {"id": "e", "title": "E", "event_type": "RATE_DECISION", "event_date": date(2000, 1, 3)},
    ]
    wins, dropped = study.select_events(dates, cat, "RATE_DECISION", shock_title="shock")
    assert [w.event_id for w in wins] == ["a"]
    assert dropped == {"not_realised": 1, "no_benchmark_history": 1}


def test_single_day_jump_window_is_excluded():
    dates, panel = flat_panel(60, jump_at={"S1": (22, 0.5)})   # a split-like halving
    w = study.EventWindow("e", "E", dates[20], 19)
    ret = study.compute_event_returns(panel, [w], (1, 5, 21))
    s0, s1 = panel.symbols.index("S0"), panel.symbols.index("S1")
    assert np.isfinite(ret.stock_rel[0, 1, s0])               # clean stock kept
    assert np.isnan(ret.stock_rel[0, 1, s1])                  # window with the jump dropped
    assert np.isfinite(ret.stock_rel[0, 0, s1])               # h=1 window (19..20) has no jump


def test_hit_rate_and_summarise():
    v = np.array([1.0, 2.0, -1.0, 3.0, 4.0])
    s = study.summarise(v)
    assert s["median"] == 2.0 and s["n"] == 5
    assert s["hit_rate"] == pytest.approx(0.8)                # 4 of 5 share the median's sign
    assert s["p25"] == 1.0 and s["p75"] == 3.0
    assert study.summarise([np.nan]) is None
    assert study.hit_rate(np.array([1.0, -1.0]), 0.0) == 0.5
    cs = study.column_stats(np.array([[1.0, np.nan], [2.0, np.nan], [-1.0, np.nan]]))
    assert cs.n.tolist() == [3, 0] and cs.median[0] == 1.0
    assert cs.hit[0] == pytest.approx(2 / 3) and np.isnan(cs.hit[1])


def test_relative_paths_start_at_zero():
    dates, panel = flat_panel(60)
    w = study.EventWindow("e", "E", dates[20], 19)
    paths = study.relative_paths(panel, w, [0, 1], 21)
    assert len(paths[0]) == 22 and paths[0][0] == 0.0 and all(v == 0 for v in paths[0])


# -- shrinkage -----------------------------------------------------------------
def test_shrinkage_formula_and_labels():
    # one sector with median +2 over 5 events; stocks: n=20 (+10), n=0, n=1 (+6), no sector (+4, n=5)
    out = shrinkage.shrink_estimates(
        stock_median=np.array([10.0, np.nan, 6.0, 4.0]),
        stock_n=np.array([20, 0, 1, 5]),
        sector_idx=np.array([0, 0, 0, -1]),
        sector_median=np.array([2.0]), sector_n=np.array([5]), k=5.0,
    )
    sector_est = 0.5 * 2.0                                     # w(5)=0.5, prior 0
    assert out["sector_estimate"][0] == pytest.approx(sector_est)
    ws = 20 / 25
    assert out["estimate"][0] == pytest.approx(ws * 10 + (1 - ws) * sector_est)
    assert out["estimate"][1] == pytest.approx(sector_est)    # n = 0 -> pure sector prior
    ws = 1 / 6
    assert out["estimate"][2] == pytest.approx(ws * 6 + (1 - ws) * sector_est)
    assert out["estimate"][3] == pytest.approx(0.5 * 4.0)     # no sector -> market prior 0
    labels = [shrinkage.shrunk_to(out["w_stock"][i], out["w_sector"][i], out["w_market"][i])
              for i in range(4)]
    assert labels == ["stock", "sector", "sector", "stock"]
    total = out["w_stock"] + out["w_sector"] + out["w_market"]
    np.testing.assert_allclose(total, 1.0)
    # thin sector + thin stock -> market dominates
    thin = shrinkage.shrink_estimates(np.array([5.0]), np.array([1]), np.array([0]),
                                      np.array([3.0]), np.array([1]), 5.0)
    assert shrinkage.shrunk_to(thin["w_stock"][0], thin["w_sector"][0], thin["w_market"][0]) == "market"


# -- evidence rule -------------------------------------------------------------
def test_evidence_level_rule(tmp_path):
    assert evidence_level(0) == "NONE"
    assert evidence_level(1) == evidence_level(4) == "THIN"
    assert evidence_level(5) == evidence_level(40) == "SOME"
    assert evidence_level(40, validated=False) != "STRONG"
    assert evidence_level(3, validated=True) == "THIN"        # thin never upgraded
    assert evidence_level(5, validated=True) == "STRONG"
    assert validation_passed(tmp_path) is False
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "impact_validation.json").write_text(
        json.dumps({"verdict": {"headline_passed": False}}))
    assert validation_passed(tmp_path) is False
    # Passed by the pre-registered rule but not distinguishable from momentum: not STRONG.
    (tmp_path / "docs" / "impact_validation.json").write_text(json.dumps(
        {"verdict": {"headline_passed": True,
                     "headline": {"model_minus_momentum_ci": [-0.02, 0.03]}}}))
    assert validation_passed(tmp_path) is False
    (tmp_path / "docs" / "impact_validation.json").write_text(
        json.dumps({"verdict": {"headline_passed": True}}))
    assert validation_passed(tmp_path) is False               # no paired interval: not STRONG
    (tmp_path / "docs" / "impact_validation.json").write_text(json.dumps(
        {"verdict": {"headline_passed": True,
                     "headline": {"model_minus_momentum_ci": [0.004, 0.05]}}}))
    assert validation_passed(tmp_path) is True
    (tmp_path / "docs" / "impact_validation.json").write_text("not json")
    assert validation_passed(tmp_path) is False


# -- agent: contract shape and MISSING cases -----------------------------------
def test_agent_identity():
    assert EventImpactAgent.name == "event_impact"
    assert EventImpactAgent.agent_id == 21 and EventImpactAgent.layer == 3
    from mirofish.core.registry import get_agent_class
    assert get_agent_class("event_impact") is EventImpactAgent


def test_agent_output_matches_contract(world):
    dates = world["dates"]
    out = run(make_agent(world), make_ctx(world, dates[800]))
    assert out.quality == DataQuality.LOCAL_HISTORY
    assert out.n_events_used == 3 and out.evidence_level == "THIN"
    j = out.model_dump(mode="json")
    for key in ("agent_name", "agent_id", "quality", "warnings", "evidence", "limitations",
                "event_type", "as_of", "horizons", "n_events_used", "evidence_level",
                "market", "sectors", "stocks", "paths", "sector_paths", "validation_ref"):
        assert key in j
    assert j["agent_name"] == "event_impact" and j["agent_id"] == 21 and j["quality"] == "LOCAL"
    assert j["event_type"] == "RATE_DECISION" and j["horizons"] == [1, 5, 21]
    assert j["validation_ref"] == "docs/impact_validation.json"
    assert set(j["market"]) == {"1", "5", "21"}
    assert set(j["market"]["21"]) == {"median", "p25", "p75", "n", "hit_rate"}
    sec = j["sectors"][0]
    assert set(sec) == {"sector", "n_stocks", "evidence", "rel"}
    assert set(sec["rel"]["21"]) == {"median", "p25", "p75", "hit_rate", "n_events"}
    stock = j["stocks"][0]
    assert set(stock) == {"symbol", "name", "sector", "phase", "traded_value",
                          "n_events_stock", "rel"}
    assert set(stock["rel"]["21"]) == {"median", "p25", "p75", "hit_rate", "n_events", "shrunk_to"}
    assert stock["rel"]["21"]["shrunk_to"] in {"stock", "sector", "market"}
    assert stock["symbol"] == "STK11" and stock["traded_value"] == pytest.approx(120.5 * 1e7)  # most liquid first
    sym, entries = next(iter(j["paths"].items()))
    assert set(entries[0]) == {"event", "date", "path"} and len(entries[0]["path"]) == 22
    assert entries[0]["path"][0] == 0.0
    assert set(j["sector_paths"]) == {"Banks", "Tech"}
    text = " ".join(j["limitations"]).lower()
    for word in ("survivorship", "small samples", "overlapping", "index-relative"):
        assert word in text
    assert EventImpactOutput.model_validate(j).n_events_used == 3     # round trip


def test_agent_excludes_the_shock_itself_and_unrealised_events(world):
    dates = world["dates"]
    # shock on an existing catalogue date -> that event is excluded
    out = run(make_agent(world), make_ctx(world, dates[400]))
    assert out.n_events_used == 2
    # as_of right after the last event: its 21-session window is incomplete
    out = run(make_agent(world), make_ctx(world, dates[800], as_of=dates[610]))
    assert out.n_events_used == 2
    assert any("point-in-time" in w for w in out.warnings)


def test_agent_unknown_type_gives_no_events(world):
    ctx = make_ctx(world, world["dates"][800])
    ctx.event = EventShock(title="x", event_type="OTHER", event_date=world["dates"][800])
    out = run(make_agent(world), ctx)
    assert out.quality == DataQuality.LOCAL_HISTORY
    assert out.evidence_level == "NONE" and out.n_events_used == 0
    assert out.stocks == [] and out.market == {} and out.warnings


def test_agent_missing_without_event(world):
    out = run(make_agent(world), make_ctx(world, None, event=False))
    assert out.quality == DataQuality.MISSING
    assert any("no event supplied" in w for w in out.warnings)
    assert out.evidence_level == "NONE" and out.stocks == []


def test_agent_missing_offline_without_data(world, tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("LOCAL_HISTORY_PATH", str(empty))
    monkeypatch.setenv("MIROFISH_PANEL_CACHE", str(empty))
    out = run(make_agent(world), make_ctx(world, date(2022, 1, 3)))
    assert out.quality == DataQuality.MISSING
    assert any("no local price data" in w for w in out.warnings)
    assert out.stocks == [] and out.paths == {}                 # nothing fabricated
    assert out.evidence_level == "NONE"


def test_agent_works_without_universe_file(world):
    (world["cycle"] / "latest.csv").unlink()
    out = run(make_agent(world), make_ctx(world, world["dates"][800]))
    assert out.quality == DataQuality.LOCAL_HISTORY
    assert out.sectors == [] and out.stocks
    assert all(s.sector == "Unclassified" for s in out.stocks)
    assert all(s.rel["21"].shrunk_to in {"stock", "market"} for s in out.stocks)


# -- validation protocol -------------------------------------------------------
def test_purge_excludes_events_within_21_sessions():
    t0 = [100, 110, 121, 122, 400]
    types = ["A", "A", "A", "A", "A"]
    ok = [True] * 5
    train, tier = validation.training_set(0, t0, types, ok, purge=21, min_train=3)
    assert 1 not in train and 2 not in train                    # 10 and 21 sessions away: purged
    assert 0 not in train                                       # never trains on itself
    assert train == [3, 4] or tier == "market"
    # exactly 21 apart is purged; 22 apart is kept
    t0b = [0, 21, 22, 300, 301, 302]
    tr, tier = validation.training_set(0, t0b, ["A"] * 6, [True] * 6)
    assert 1 not in tr and 2 in tr and tier == "same_type"


def test_fallback_order_same_type_then_all_then_market():
    t0 = [0, 100, 200, 300, 400, 500]
    types = ["A", "A", "A", "A", "B", "C"]
    ok = [True] * 6
    tr, tier = validation.training_set(0, t0, types, ok)        # A has 3 others
    assert tier == "same_type" and tr == [1, 2, 3]
    tr, tier = validation.training_set(4, t0, types, ok)        # B has none -> all types
    assert tier == "all_types" and sorted(tr) == [0, 1, 2, 3, 5]
    tr, tier = validation.training_set(0, [0, 100], ["A", "B"], [True, True])
    assert tier == "market" and tr == []                        # too few events anywhere
    tr, _ = validation.training_set(0, t0, types, [True, False, True, True, True, True])
    assert 1 not in tr                                          # unusable events never train


def test_metric_helpers():
    assert validation.spearman(np.array([1, 2, 3, 4.0]), np.array([10, 20, 30, 40.0])) == pytest.approx(1.0)
    assert validation.spearman(np.array([1, 2, 3, 4.0]), np.array([4, 3, 2, 1.0])) == pytest.approx(-1.0)
    assert np.isnan(validation.spearman(np.ones(5), np.arange(5.0)))
    pred, real = np.arange(10.0), np.arange(10.0) * 2
    assert validation.quintile_spread(pred, real) == pytest.approx(np.mean(real[-2:]) - np.mean(real[:2]))
    assert validation.sign_hit_rate(np.array([1, -1, 1, 0.0]), np.array([1, 1, -1, 1.0])) == pytest.approx(1 / 3)
    vals = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert validation.bootstrap_ci(vals) == validation.bootstrap_ci(vals)       # fixed seed
    lo, hi = validation.bootstrap_ci(vals)
    assert 0.1 <= lo <= 0.3 <= hi <= 0.5
    assert validation.bootstrap_ci(np.array([0.1, 0.2])) is None                # < 3 events


def _validation_world(n_stocks=40, n=900):
    dates = weekdays(n)
    rng = np.random.default_rng(11)
    bench = series(dates, 1000 * np.cumprod(1 + rng.normal(0.0003, 0.008, n)))
    stocks = {f"V{i}": series(dates, 100 * np.cumprod(1 + rng.normal(0.0003, 0.015, n)))
              for i in range(n_stocks)}
    meta = {s: loader.SymbolMeta(s, sector=f"Sec{i % 6}") for i, s in enumerate(stocks)}
    panel = loader.build_panel(stocks, bench, meta)
    cat = []
    for k, idx in enumerate((300, 380, 460, 540, 620, 700)):
        cat.append({"id": f"e{k}", "title": f"E{k}", "event_type": "RATE_DECISION" if k % 2 else "BUDGET",
                    "event_date": dates[idx]})
    return panel, cat


def test_validation_report_shape_and_determinism():
    panel, cat = _validation_world()
    r1 = validation.build_report(panel, cat, generated_on=date(2026, 1, 1), n_perm=40, n_boot=100)
    r2 = validation.build_report(panel, cat, generated_on=date(2026, 1, 1), n_perm=40, n_boot=100)
    assert r1 == r2                                                         # fixed seeds
    for key in ("generated_on", "n_events", "n_stocks", "horizons", "rows", "verdict", "notes"):
        assert key in r1
    # headline is forward-chained: the first three events have no earlier training set
    assert r1["horizons"] == [5, 21] and r1["n_events"] == 3
    assert r1["exploratory_loeo"]["n_events"] == 6                          # original LOEO scheme
    assert r1["verdict"]["label"] in {"useful", "no evidence of skill"}
    series_names = {(r["series"]) for r in r1["rows"]}
    assert {"model", "stock_momentum", "sector_momentum", "shuffle"} <= series_names
    metrics = {r["metric"] for r in r1["rows"]}
    assert metrics == {"stock_spearman", "sector_spearman", "sector_hit_rate", "quintile_spread"}
    head = r1["verdict"]["headline"]
    assert (head["scope"], head["horizon"], head["metric"]) == ("ALL", 21, "stock_spearman")
    json.dumps(r1)                                                          # serialisable


def test_pure_noise_does_not_pass_the_headline():
    panel, cat = _validation_world()
    r = validation.build_report(panel, cat, n_perm=40, n_boot=300)
    assert r["verdict"]["headline_passed"] is False


# -- real data (skipped when the archives are absent) --------------------------
REAL_PANEL = Path(__file__).resolve().parents[3] / "data" / "panel_cache" / "prices"
REAL_ARCHIVE = Path.home() / "mirofish_data" / "history"


@pytest.mark.skipif(not (REAL_PANEL / "_NSEI.parquet").exists(), reason="panel cache absent")
def test_real_panel_is_point_in_time():
    as_of = date(2023, 6, 30)
    panel = loader.load_panel(as_of, Config(), archive=REAL_ARCHIVE, panel_dir=REAL_PANEL)
    assert not panel.empty and panel.dates[-1] <= as_of
    assert panel.close.shape == (len(panel.dates), len(panel.symbols))


@pytest.mark.skipif(not REAL_ARCHIVE.exists() or not (REAL_PANEL / "_NSEI.parquet").exists(),
                    reason="real archives absent")
def test_real_merge_has_no_duplicate_dates():
    panel = loader.load_panel(None, Config(), archive=REAL_ARCHIVE, panel_dir=REAL_PANEL)
    assert len(set(panel.dates)) == len(panel.dates)
    assert panel.sources["symbols_both"] > 0


# -- direction matching and the OTHER bucket -----------------------------------
def _ev(i, typ="RATE_DECISION", direction=None, tags=(), sectors=()):
    return {"id": f"x{i}", "title": f"X{i}", "event_type": typ, "direction": direction,
            "tags": list(tags), "sectors": list(sectors)}


def test_apply_matching_same_direction_when_enough():
    items = [_ev(i, direction="UP") for i in range(3)] + [_ev(i + 3, direction="DOWN") for i in range(4)]
    kept, info = study.apply_matching(items, "RATE_DECISION", "UP")
    assert [x["id"] for x in kept] == ["x0", "x1", "x2"]
    assert info.n_same_direction == 3 and info.direction_matched and not info.warnings


def test_apply_matching_falls_back_with_warning_when_too_few():
    items = [_ev(0, direction="UP"), _ev(1, direction="UP")] + [_ev(i + 2, direction="DOWN") for i in range(4)]
    kept, info = study.apply_matching(items, "RATE_DECISION", "UP")
    assert len(kept) == 6 and info.direction_fallback and not info.direction_matched
    assert info.n_same_direction == 2
    assert info.warnings == ["direction not matched: 2 same-direction events"]


def test_apply_matching_ignores_missing_or_none_direction():
    items = [_ev(i, direction="UP") for i in range(5)]
    for d in (None, "NONE"):
        kept, info = study.apply_matching(items, "RATE_DECISION", d)
        assert len(kept) == 5 and info.n_same_direction is None and not info.warnings


def test_other_bucket_is_not_used_without_matching_tags():
    items = [_ev(i, "OTHER", tags=["ipo"]) for i in range(9)]
    kept, info = study.apply_matching(items, "OTHER")
    assert kept == [] and info.other_blocked and info.warnings
    kept, info = study.apply_matching(items, "OTHER", tags=["merger"])
    assert kept == [] and info.other_blocked and info.n_other_matches == 0


def test_other_tag_overlap_needs_three_matches():
    items = ([_ev(i, "OTHER", tags=["ipo", "listing"]) for i in range(3)]
             + [_ev(i + 3, "OTHER", tags=["merger"]) for i in range(5)])
    kept, info = study.apply_matching(items, "OTHER", tags=["IPO"])          # case-insensitive
    assert len(kept) == 3 and not info.other_blocked and not info.warnings
    kept, info = study.apply_matching(items, "OTHER", tags=["listing", "bonds"])
    assert len(kept) == 3
    two = items[:2] + items[3:]
    kept, info = study.apply_matching(two, "OTHER", tags=["ipo"])
    assert kept == [] and info.other_blocked and info.n_other_matches == 2


def test_other_sector_overlap_used_only_when_shock_has_no_tags():
    items = [_ev(i, "OTHER", tags=["x"], sectors=["Energy"]) for i in range(3)]
    kept, _ = study.apply_matching(items, "OTHER", sectors=["Energy"])
    assert len(kept) == 3
    kept, _ = study.apply_matching(items, "OTHER", tags=["nomatch"], sectors=["Energy"])
    assert kept == []


def test_shock_direction_field_is_optional_and_validated():
    e = EventShock(title="t", event_type="RATE_DECISION", event_date=date(2026, 1, 5))
    assert e.direction is None and e.tags == []
    assert EventShock(title="t", event_type="RATE_DECISION", event_date=date(2026, 1, 5),
                      direction="UP").direction == "UP"
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        EventShock(title="t", event_type="RATE_DECISION", event_date=date(2026, 1, 5), direction="SIDEWAYS")


def _direction_catalogue(world, tmp_path, dirs):
    dates = world["dates"]
    evs = []
    for k, (idx, d) in enumerate(zip((150, 250, 350, 450, 550, 650), dirs)):
        e = {"id": f"r{k}", "title": f"Rate {k}", "event_type": "RATE_DECISION",
             "event_date": dates[idx].isoformat(), "source_url": "https://example.org",
             "verified_on": "2026-01-01"}
        if d:
            e["direction"] = d
        evs.append(e)
    p = tmp_path / "events_dir.yaml"
    p.write_text(yaml.safe_dump({"events": evs}), encoding="utf-8")
    return p


def _dir_agent(cat):
    agent = EventImpactAgent(config=Config())
    agent.params["catalogue_path"] = str(cat)
    return agent


def _dir_ctx(world, direction, typ="RATE_DECISION", **kw):
    ev = EventShock(title="Shock now", event_type=typ, event_date=world["dates"][800],
                    direction=direction, **kw)
    return RunContext(as_of=world["dates"][-1], offline=True, config=Config(), event=ev)


def test_impact_agent_narrows_to_same_direction(world, tmp_path):
    cat = _direction_catalogue(world, tmp_path, ["UP", "UP", "UP", "DOWN", "DOWN", None])
    out = run(_dir_agent(cat), _dir_ctx(world, "UP"))
    assert out.n_events_used == 3 and out.n_events_same_direction == 3
    assert not any("direction not matched" in w for w in out.warnings)
    assert out.model_dump(mode="json")["n_events_same_direction"] == 3


def test_impact_agent_falls_back_when_direction_unmatched(world, tmp_path):
    cat = _direction_catalogue(world, tmp_path, ["UP", "UP", "DOWN", "DOWN", "DOWN", None])
    out = run(_dir_agent(cat), _dir_ctx(world, "UP"))
    assert out.n_events_used == 6 and out.n_events_same_direction == 2
    assert "direction not matched: 2 same-direction events" in out.warnings


def test_impact_agent_without_direction_leaves_field_null(world, tmp_path):
    cat = _direction_catalogue(world, tmp_path, ["UP"] * 6)
    out = run(_dir_agent(cat), _dir_ctx(world, None))
    assert out.n_events_used == 6 and out.n_events_same_direction is None


def test_impact_agent_other_without_tag_match_has_no_analogues(world, tmp_path):
    evs = [{"id": f"o{k}", "title": f"Other {k}", "event_type": "OTHER",
            "event_date": world["dates"][200 + 50 * k].isoformat(), "tags": ["ipo"],
            "source_url": "https://example.org", "verified_on": "2026-01-01"} for k in range(5)]
    cat = tmp_path / "other.yaml"
    cat.write_text(yaml.safe_dump({"events": evs}), encoding="utf-8")
    out = run(_dir_agent(cat), _dir_ctx(world, None, typ="OTHER"))
    assert out.n_events_used == 0 and out.evidence_level == "NONE" and out.stocks == []
    assert any("OTHER" in w for w in out.warnings)
    out = run(_dir_agent(cat), _dir_ctx(world, None, typ="OTHER", tags=["ipo"]))
    assert out.n_events_used == 5


def test_event_analogue_direction_and_other_rules():
    from mirofish.contracts.shock import CatalogueEvent
    dates = weekdays(900)
    closes = list(np.linspace(1000, 1500, 900))

    def cat_ev(i, typ, direction=None, tags=()):
        return CatalogueEvent.model_validate({
            "id": f"c{i}", "title": f"C{i}", "event_type": typ,
            "event_date": dates[100 + 40 * i], "source_url": "https://example.org",
            "verified_on": date(2026, 1, 1), "direction": direction, "tags": list(tags)})

    cat = ([cat_ev(i, "RATE_DECISION", "UP") for i in range(3)]
           + [cat_ev(i + 3, "RATE_DECISION", "DOWN") for i in range(3)]
           + [cat_ev(i + 6, "OTHER", None, ["ipo"]) for i in range(4)])
    as_of = dates[-1]
    up = EventShock(title="S", event_type="RATE_DECISION", event_date=dates[880], direction="UP")
    r = ea.run_event_study(dates, closes, cat, up, as_of)
    assert len(r["analogues"]) == 3 and r["match"].n_same_direction == 3
    hold = EventShock(title="S", event_type="RATE_DECISION", event_date=dates[880], direction="HOLD")
    r = ea.run_event_study(dates, closes, cat, hold, as_of)
    assert len(r["analogues"]) == 6 and r["match"].warnings == ["direction not matched: 0 same-direction events"]
    plain = EventShock(title="S", event_type="RATE_DECISION", event_date=dates[880])
    assert len(ea.run_event_study(dates, closes, cat, plain, as_of)["analogues"]) == 6
    other = EventShock(title="S", event_type="OTHER", event_date=dates[880])
    assert ea.run_event_study(dates, closes, cat, other, as_of)["analogues"] == []
    other_t = EventShock(title="S", event_type="OTHER", event_date=dates[880], tags=["ipo"])
    assert len(ea.run_event_study(dates, closes, cat, other_t, as_of)["analogues"]) == 4


def test_training_set_direction_tier_is_exploratory_only():
    t0 = [0, 100, 200, 300, 400, 500]
    types = ["A"] * 6
    dirs = ["UP", "UP", "UP", "UP", "DOWN", "DOWN"]
    tr, tier = validation.training_set(0, t0, types, [True] * 6)
    assert tier == "same_type" and len(tr) == 5                  # headline path: type only
    tr, tier = validation.training_set(0, t0, types, [True] * 6, directions=dirs)
    assert tier == "same_type_direction" and tr == [1, 2, 3]
    tr, tier = validation.training_set(4, t0, types, [True] * 6, directions=dirs)
    assert tier == "same_type"                                   # only 1 other DOWN -> type rule
    tr, tier = validation.training_set(0, t0, types, [True] * 6, directions=[None] * 6)
    assert tier == "same_type"


def test_headline_ignores_direction_and_exploratory_block_exists():
    panel, cat = _validation_world()
    plain = validation.build_report(panel, cat, generated_on=date(2026, 1, 1), n_perm=30, n_boot=100)
    for i, c in enumerate(cat):
        c["direction"] = "UP" if i % 2 == 0 else "DOWN"
    withdir = validation.build_report(panel, cat, generated_on=date(2026, 1, 1), n_perm=30, n_boot=100)
    assert plain["verdict"] == withdir["verdict"] and plain["rows"] == withdir["rows"]
    x = withdir["exploratory"]
    assert x["label"].startswith("EXPLORATORY") and "rows" in x and "headline" in x
    assert x["n_events_with_direction"] == 6
    assert plain["exploratory"]["n_events_with_direction"] == 0
