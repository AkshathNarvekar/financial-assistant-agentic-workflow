"""Coverage engine: extension prices (precedence, level ratio, aliases), staleness,
scope resolution and search, the data-coverage ceiling, and the agent's replay and
staleness handling. Synthetic data only; the real-data checks skip when absent."""

from __future__ import annotations

import asyncio
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from mirofish.contracts.scope import Scope, ScopeKind
from mirofish.core.config import Config
from mirofish.impact import loader
from mirofish.impact.coverage import Member, nifty50_members, panel_symbol, resolve, search
from mirofish.impact.evidence import cap_evidence, data_ceiling, evidence_level
from mirofish.impact.rows import build_rows, is_replay

START = date(2022, 1, 3)


def weekdays(n: int, start: date = START) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def ohlc_csv(path: Path, dates, closes) -> None:
    c = np.asarray(closes, float)
    pd.DataFrame({
        "Date": [d.isoformat() for d in dates], "Open": c * 0.995, "High": c * 1.01,
        "Low": c * 0.99, "Close": c, "Adj Close": c, "Volume": 1000,
    }).to_csv(path, index=False)


def ser(dates, closes) -> pd.Series:
    return pd.Series(np.asarray(closes, float), index=pd.DatetimeIndex(pd.to_datetime(dates)))


@pytest.fixture
def dirs(tmp_path):
    out = {k: tmp_path / k for k in ("arch", "panel", "ext")}
    for p in out.values():
        p.mkdir()
    return out


def load(dirs, as_of=None, aliases=None, ext=True):
    return loader.load_panel(
        as_of, Config(), archive=dirs["arch"], panel_dir=dirs["panel"],
        universe_csv=dirs["arch"] / "none.csv", ext=dirs["ext"] if ext else dirs["ext"] / "absent",
        aliases={} if aliases is None else aliases,
    )


# ---- extension precedence and the level ratio ---------------------------------------
def test_extension_rows_replace_archive_rows_on_overlap(dirs):
    d = weekdays(60)
    rng = np.random.default_rng(1)
    px = 100 * np.cumprod(1 + rng.normal(0, 0.01, 60))
    ohlc_csv(dirs["arch"] / "_NSEI.csv", d, 1000 + np.arange(60))
    ohlc_csv(dirs["arch"] / "AAA.NS.csv", d[:40], px[:40])
    bumped = px[30:] * 1.003                       # within the 0.5% tolerance: no rescale
    ohlc_csv(dirs["ext"] / "AAA.NS.csv", d[30:], bumped)
    p = load(dirs)
    s = pd.Series(p.close[:, p.column("AAA")], index=p.dates)
    assert s[d[35]] == pytest.approx(bumped[5])       # overlap: extension value
    assert s[d[10]] == pytest.approx(px[10])          # before the extension: archive untouched
    assert s[d[55]] == pytest.approx(bumped[25])      # after the archive ends: extension only
    assert p.sources["symbols_ext"] == 1 and p.sources["symbols_rescaled"] == {}


def test_level_ratio_from_manifest_rescales_archive_rows(dirs):
    """A split after the archive was cut: the manifest's level_ratio multiplies ARCHIVE rows."""
    d = weekdays(80)
    rng = np.random.default_rng(2)
    true_px = 100 * np.cumprod(1 + rng.normal(0, 0.01, 80))
    ohlc_csv(dirs["arch"] / "_NSEI.csv", d, 1000 + np.arange(80))
    ohlc_csv(dirs["arch"] / "SPLIT.NS.csv", d[:50], true_px[:50] * 2.0)       # old basis: 2x
    ohlc_csv(dirs["ext"] / "SPLIT.NS.csv", d[40:], true_px[40:])              # new basis
    (dirs["ext"] / "_manifest.json").write_text(json.dumps({"symbols": {
        "SPLIT.NS": {"overlap": {"status": "ok", "level_ratio": 0.5, "basis_shift": True}},
    }}), encoding="utf-8")
    assert loader.read_ext_ratios(dirs["ext"]) == {"SPLIT": 0.5}
    p = load(dirs)
    s = pd.Series(p.close[:, p.column("SPLIT")], index=p.dates)
    np.testing.assert_allclose(s.to_numpy(), true_px, rtol=1e-9)              # no level jump
    assert not p.jump_cum[-1, p.column("SPLIT")]                             # and no phantom jump
    assert p.sources["symbols_rescaled"]["SPLIT"] == pytest.approx(0.5)


def test_level_ratio_is_estimated_from_the_overlap_without_a_manifest(dirs):
    d = weekdays(80)
    px = 100 * np.cumprod(1 + np.random.default_rng(3).normal(0, 0.01, 80))
    ohlc_csv(dirs["arch"] / "_NSEI.csv", d, 1000 + np.arange(80))
    ohlc_csv(dirs["arch"] / "BON.NS.csv", d[:50], px[:50] * 10.0)
    ohlc_csv(dirs["ext"] / "BON.NS.csv", d[40:], px[40:])
    p = load(dirs)
    s = p.close[:, p.column("BON")]
    np.testing.assert_allclose(s, px, rtol=1e-9)


def test_manifest_ratio_not_flagged_is_ignored(dirs):
    (dirs["ext"] / "_manifest.json").write_text(json.dumps({"symbols": {
        "A.NS": {"overlap": {"level_ratio": 0.5, "basis_shift": False}},
        "B.NS": {"overlap": {"level_ratio": 1.001, "basis_shift": True}},
        "C.NS": {"overlap": {"status": "no_overlap"}},
    }}), encoding="utf-8")
    assert loader.read_ext_ratios(dirs["ext"]) == {}
    assert loader.read_ext_ratios(dirs["ext"] / "nope") == {}


def test_splice_and_level_ratio_helpers():
    d = weekdays(10)
    new = ser(d[4:], np.full(6, 50.0))
    old = ser(d[:7], np.full(7, 100.0))
    assert loader.level_ratio(new, old) == pytest.approx(0.5)
    merged, r = loader.splice(new, old)
    assert r == pytest.approx(0.5) and merged.nunique() == 1 and len(merged) == 10
    merged2, r2 = loader.splice(new, old, ratio=0.25)          # a known ratio is used as given
    assert r2 == 0.25 and merged2.iloc[0] == pytest.approx(25.0)
    assert loader.level_ratio(new, old.iloc[:2]) is None        # no overlap: no estimate


# ---- aliases, last bars, point in time ----------------------------------------------
def test_alias_history_is_folded_into_the_new_symbol(dirs):
    d = weekdays(80)
    px = 100 * np.cumprod(1 + np.random.default_rng(4).normal(0, 0.01, 80))
    ohlc_csv(dirs["arch"] / "_NSEI.csv", d, 1000 + np.arange(80))
    ohlc_csv(dirs["arch"] / "OLDNAME.NS.csv", d[:50], px[:50])
    ohlc_csv(dirs["ext"] / "NEWNAME.NS.csv", d[45:], px[45:])
    p = load(dirs, aliases={"NEWNAME": ["OLDNAME"]})
    assert "OLDNAME" not in p.symbols and "NEWNAME" in p.symbols
    np.testing.assert_allclose(p.close[:, p.column("NEWNAME")], px, rtol=1e-9)
    assert p.sources["aliases_applied"] == {"NEWNAME": ["OLDNAME"]}
    assert any("renamed tickers" in n for n in p.notes)
    # without the alias both names stay and the new one has a short history
    q = load(dirs, aliases={})
    assert "OLDNAME" in q.symbols and np.isnan(q.close[0, q.column("NEWNAME")])


def test_alias_with_only_the_old_history(dirs):
    d = weekdays(30)
    ohlc_csv(dirs["arch"] / "_NSEI.csv", d, 1000 + np.arange(30))
    ohlc_csv(dirs["arch"] / "OLD.NS.csv", d, np.full(30, 7.0))
    p = load(dirs, aliases={"NEW": ["OLD"]})
    assert p.symbols == ["NEW"]


def test_aliases_are_read_from_coverage_yaml():
    al = loader.load_aliases(Config())
    assert al.get("ETERNAL") == ["ZOMATO"] and al.get("TMPV") == ["TATAMOTORS"]


def test_last_bar_staleness_and_point_in_time(dirs):
    d = weekdays(60)
    ohlc_csv(dirs["arch"] / "_NSEI.csv", d, 1000 + np.arange(60))
    ohlc_csv(dirs["arch"] / "FRESH.NS.csv", d, np.full(60, 10.0))
    ohlc_csv(dirs["arch"] / "OLD.NS.csv", d[:30], np.full(30, 10.0))
    p = load(dirs)
    assert p.last_bar["FRESH"] == d[-1] and p.last_bar["OLD"] == d[29]
    assert p.stale_symbols() == ["OLD"]
    assert p.sources["last_bar"]["OLD"] == d[29].isoformat()
    assert p.sources["stale_symbols"] == 1 and any("no bar in the last" in n for n in p.notes)
    cut = d[40]
    q = load(dirs, as_of=cut)
    assert q.dates[-1] <= cut and q.last_bar["FRESH"] <= cut
    assert all(lb <= cut for lb in q.last_bar.values())


def test_default_extension_dir_is_the_sibling_of_the_archive(tmp_path, monkeypatch):
    monkeypatch.setenv(loader.ENV_EXT, "")  # blank = unset, and it stops a developer's mirofish/.env from filling it in
    arch = tmp_path / "history"
    arch.mkdir()
    assert loader.ext_dir(Config(), arch) is None
    (tmp_path / "history_ext").mkdir()
    assert loader.ext_dir(Config(), arch) == tmp_path / "history_ext"
    monkeypatch.setenv(loader.ENV_EXT, str(tmp_path / "elsewhere"))
    assert loader.ext_dir(Config(), arch) == tmp_path / "elsewhere"


def test_load_ohlc_prefers_the_extension_and_applies_the_ratio(dirs):
    d = weekdays(40)
    ohlc_csv(dirs["arch"] / "X.NS.csv", d[:30], np.full(30, 200.0))
    ohlc_csv(dirs["ext"] / "X.NS.csv", d[20:], np.full(20, 100.0))
    (dirs["ext"] / "_manifest.json").write_text(json.dumps({"symbols": {
        "X.NS": {"overlap": {"level_ratio": 0.5, "basis_shift": True}}}}), encoding="utf-8")
    df = loader.load_ohlc("X.NS", d[-1], 120, Config(), archive=dirs["arch"],
                          panel_dir=dirs["panel"], ext=dirs["ext"], aliases={})
    assert len(df) == 40 and df["close"].nunique() == 1 and df["close"].iloc[0] == pytest.approx(100.0)
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    early = loader.load_ohlc("X", d[10], 5, Config(), archive=dirs["arch"],
                             panel_dir=dirs["panel"], ext=dirs["ext"], aliases={})
    assert early.index[-1].date() == d[10]                 # point in time


# ---- coverage resolution ------------------------------------------------------------
def tiny_panel():
    d = weekdays(40)
    rng = np.random.default_rng(5)
    bench = ser(d, 1000 + np.arange(40))
    stocks = {s: ser(d, 50 * np.cumprod(1 + rng.normal(0, 0.01, 40)))
              for s in ("AAA", "BBB", "CCC", "DDD", "NEWCO")}
    stocks["OLDCO"] = ser(d[:10], np.full(10, 5.0))
    meta = {
        "AAA": loader.SymbolMeta("AAA", "Alpha Ltd", "Banks"),
        "BBB": loader.SymbolMeta("BBB", "Beta Industries", "Banks"),
        "CCC": loader.SymbolMeta("CCC", "Gamma Tech", "Tech"),
        "DDD": loader.SymbolMeta("DDD", "Delta Tech", "Tech"),
        "NEWCO": loader.SymbolMeta("NEWCO", "New Company Ltd", "Tech"),
    }
    p = loader.build_panel(stocks, bench, meta, sources={
        "classified_by_sector": {"Banks": 4, "Tech": 6, "Energy": 2}, "universe_rows": 12})
    return p


MEMBERS = [Member("AAA", "Alpha"), Member("BBB", "Beta"), Member("GONE", "Gone Ltd"),
           Member("NEWCO", "New Company", ("OLDNAME",)), Member("MISSING", "Missing Ltd")]


def test_resolve_all_four_scope_kinds():
    p = tiny_panel()
    u = resolve(Scope(kind=ScopeKind.UNIVERSE), p)
    assert u.symbols == p.symbols and u.with_prices == 6 and u.requested == 12
    assert u.coverage_text == "Whole market: 6 of 12 classified stocks have prices"
    assert set(u.sector_names) == {"Banks", "Tech"} and any("no price history" in n for n in u.notes)

    n = resolve(Scope(kind=ScopeKind.NIFTY50), p, members=MEMBERS)
    assert n.symbols == ["AAA", "BBB", "NEWCO"] and n.requested == 5 and n.with_prices == 3
    assert n.nifty_members_missing == ["GONE", "MISSING"]
    assert n.coverage_text == "Nifty 50: 3 of 5 have prices"
    assert any("not point-in-time" in x for x in n.notes) and n.coverage()["with_evidence"] is None

    s = resolve(Scope(kind=ScopeKind.SECTOR, sector="Tech"), p)
    assert s.symbols == ["CCC", "DDD", "NEWCO"] and s.requested == 6 and s.sector_names == ["Tech"]
    assert s.coverage_text == "Tech: 3 of 6 classified stocks have prices"
    empty = resolve(Scope(kind=ScopeKind.SECTOR, sector="Energy"), p)
    assert empty.symbols == [] and empty.requested == 2 and empty.notes

    one = resolve(Scope(kind=ScopeKind.STOCK, symbol="aaa.ns"), p, members=MEMBERS)
    assert one.symbols == ["AAA"] and one.sector_names == ["Banks"] and one.with_prices == 1
    none = resolve(Scope(kind=ScopeKind.STOCK, symbol="NOPE"), p, members=MEMBERS)
    assert none.symbols == [] and none.with_prices == 0 and "no price history" in none.notes[0]


def test_resolve_follows_aliases_both_ways():
    p = tiny_panel()
    assert panel_symbol("OLDNAME", p, MEMBERS) == "NEWCO"
    assert panel_symbol("NEWCO.NS", p, MEMBERS) == "NEWCO"
    r = resolve(Scope(kind=ScopeKind.STOCK, symbol="OLDNAME"), p, members=MEMBERS)
    assert r.symbols == ["NEWCO"] and any("held in the price files as NEWCO" in x for x in r.notes)
    # a panel that still holds the old name: the new symbol resolves to it
    d = weekdays(30)
    q = loader.build_panel({"OLDNAME": ser(d, np.full(30, 9.0))}, ser(d, 1000 + np.arange(30)), {})
    assert panel_symbol("NEWCO", q, MEMBERS) == "OLDNAME"
    assert resolve(Scope(kind=ScopeKind.NIFTY50), q, members=MEMBERS).symbols == ["OLDNAME"]


def test_stale_members_are_reported():
    p = tiny_panel()
    mem = [Member("AAA"), Member("OLDCO")]
    r = resolve(Scope(kind=ScopeKind.NIFTY50), p, members=mem)
    assert "OLDCO" in r.symbols and any("10 sessions old" in n for n in r.notes)


def test_search_by_symbol_and_name():
    p = tiny_panel()
    assert [r["symbol"] for r in search("aaa.ns", p, config=Config())] == ["AAA"]
    assert [r["symbol"] for r in search("tech", p, config=Config())] == ["CCC", "DDD"]
    assert search("new comp", p, config=Config())[0]["symbol"] == "NEWCO"
    assert search("", p) == [] and search("zzzz", p, config=Config()) == []
    assert len(search("a", p, limit=2, config=Config())) == 2


def test_nifty50_list_is_read_from_config():
    mem = nifty50_members(Config())
    assert len(mem) == 50
    eternal = next(m for m in mem if m.symbol == "ETERNAL")
    assert eternal.aliases == ("ZOMATO",)


# ---- the data ceiling ---------------------------------------------------------------
def test_data_ceiling_is_a_pure_monotone_cap():
    assert data_ceiling(0, 10) == "NONE" and data_ceiling(5, 0) == "NONE"
    assert data_ceiling(1, 10) == "THIN" and data_ceiling(2, 10) == "THIN"
    assert data_ceiling(3, 10) == "SOME" and data_ceiling(4, 10) == "SOME"
    assert data_ceiling(5, 10) == "STRONG" and data_ceiling(10, 10) == "STRONG"
    assert data_ceiling(50, 10) == "STRONG" and data_ceiling("x", 10) == "NONE"
    order = ["NONE", "THIN", "SOME", "STRONG"]
    got = [order.index(data_ceiling(k, 20)) for k in range(0, 21)]
    assert got == sorted(got)
    assert cap_evidence("STRONG", "SOME") == "SOME" and cap_evidence("THIN", "STRONG") == "THIN"
    assert cap_evidence(evidence_level(8), data_ceiling(1, 40)) == "THIN"


# ---- the agent: replay phase, staleness, dict lookup ----------------------------------
def _agent_world(tmp_path, monkeypatch, snapshot: date, stale: bool):
    arch, panel_dir, cyc = tmp_path / "arch", tmp_path / "panel", tmp_path / "cycle"
    for p in (arch, panel_dir, cyc):
        p.mkdir(parents=True, exist_ok=True)
    n = 700
    d = weekdays(n)
    rng = np.random.default_rng(9)
    ohlc_csv(arch / "_NSEI.csv", d, 1000 * np.cumprod(1 + rng.normal(0.0003, 0.008, n)))
    rows = []
    for i in range(12):
        px = 100 * np.cumprod(1 + rng.normal(0.0003, 0.015, n))
        last = n - 40 if (stale and i == 0) else n
        ohlc_csv(arch / f"STK{i}.NS.csv", d[:last], px[:last])
        rows.append(f"STK{i}.NS,Stock {i} Ltd,{'Banks' if i < 6 else 'Tech'},{snapshot},1,EXPANSION,0.5,low,,,"
                    f"0,0,0,0,0,,0,10,50,1,1,5,{(i + 1) * 10}.5,FMP")
    header = ("ticker,company_name,sector,as_of_date,close,cycle_phase,cycle_confidence,"
              "transition_risk,pending_phase,dwell_progress,composite_score,zigzag_score,"
              "stc_score,trend_score,candlestick_score,harmonic_pattern,gann_score,pe_ratio,"
              "pe_percentile_vs_universe,pb_ratio,dividend_yield_percent,"
              "earnings_quarterly_growth_percent,avg_traded_value_cr,fundamentals_source")
    (cyc / "latest.csv").write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    events = [{"id": f"r{k}", "title": f"Rate event {k}", "event_type": "RATE_DECISION",
               "event_date": d[idx].isoformat(), "source_url": "https://example.org",
               "verified_on": "2026-01-01"} for k, idx in enumerate((200, 300, 400, 500))]
    cat = tmp_path / "events.yaml"
    cat.write_text(yaml.safe_dump({"events": events}), encoding="utf-8")
    monkeypatch.setenv("LOCAL_HISTORY_PATH", str(arch))
    monkeypatch.setenv("MIROFISH_PANEL_CACHE", str(panel_dir))
    monkeypatch.setenv("MARKET_CYCLE_DATA_DIR", str(cyc))
    monkeypatch.delenv(loader.ENV_EXT, raising=False)
    return d, cat


def _run_agent(d, cat, as_of):
    from mirofish.agents.layer3_intelligence.event_impact_agent import EventImpactAgent
    from mirofish.contracts.shock import EventShock
    from mirofish.core.context import RunContext

    agent = EventImpactAgent(config=Config())
    agent.params["catalogue_path"] = str(cat)
    ctx = RunContext(as_of=as_of, offline=True, config=Config(), event=EventShock(
        title="Shock now", event_type="RATE_DECISION", event_date=d[-1]))
    return asyncio.run(agent.run(ctx))


def test_agent_hides_phase_for_a_replay_older_than_the_snapshot(tmp_path, monkeypatch):
    d, cat = _agent_world(tmp_path, monkeypatch, snapshot=START + timedelta(days=2000), stale=False)
    out = _run_agent(d, cat, d[-1])
    assert out.stocks and all(s.phase is None for s in out.stocks)
    assert any("historical replay" in w for w in out.warnings)
    d2, cat2 = _agent_world(tmp_path / "b", monkeypatch, snapshot=date(2020, 1, 1), stale=False) \
        if (tmp_path / "b").mkdir() is None else (None, None)
    out2 = _run_agent(d2, cat2, d2[-1])
    assert any(s.phase == "Expansion" for s in out2.stocks)
    assert not any("historical replay" in w for w in out2.warnings)


def test_agent_warns_about_stale_symbols(tmp_path, monkeypatch):
    d, cat = _agent_world(tmp_path, monkeypatch, snapshot=date(2020, 1, 1), stale=True)
    out = _run_agent(d, cat, d[-1])
    assert any("stale prices" in w and "STK0" in w for w in out.warnings)
    d3, cat3 = _agent_world(tmp_path / "ok", monkeypatch, snapshot=date(2020, 1, 1), stale=False)
    ok = _run_agent(d3, cat3, d3[-1])
    assert not any("stale prices" in w for w in ok.warnings)


def test_is_replay_and_build_rows_phase_switch():
    p = tiny_panel()
    assert is_replay(p, date(2000, 1, 1)) is False                  # no snapshot date known
    p.sources["universe_snapshot_date"] = "2026-10-19"
    assert is_replay(p, date(2026, 10, 18)) is True and is_replay(p, date(2026, 10, 19)) is False
    assert build_rows is not None


def test_panel_column_is_a_dict_lookup():
    p = tiny_panel()
    assert p.column("CCC") == p.symbols.index("CCC") and p.column_map() is p.column_map()
    with pytest.raises(ValueError):
        p.column("ZZZ")


# ---- real data (skipped when absent) --------------------------------------------------
REAL_EXT = Path.home() / "mirofish_data" / "history_ext"


@pytest.mark.skipif(not (REAL_EXT / "_manifest.json").exists(), reason="no extension prices")
def test_real_extension_has_no_phantom_jump_at_the_splice():
    ratios = loader.read_ext_ratios(REAL_EXT)
    assert ratios                                   # 63 symbols were flagged in the refresh
    arch = Path.home() / "mirofish_data" / "history"
    if not arch.is_dir():
        pytest.skip("no archive")
    sym = next(s for s in ("HDFCBANK", "BAJFINANCE", "RELIANCE") if s in ratios)
    df = loader.load_ohlc(sym, date(2026, 11, 10), 2000, Config(), archive=arch,
                          panel_dir=Path("nowhere"), ext=REAL_EXT, aliases={})
    r = df["close"].pct_change().abs().dropna()
    assert r.max() < 0.25                           # a missed ratio would show as a 50 to 90% step
