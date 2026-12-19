"""Scenario levels and scope overviews (impact.views): shape, cones, thin fallback,
subset invariants, point in time, cache, wording. Small synthetic panel; offline."""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers.wording import scan_text
from mirofish.contracts.scenario_view import ScenarioView, SubjectKind
from mirofish.contracts.scope import Scope, ScopeKind
from mirofish.contracts.shock import CatalogueEvent
from mirofish.core.config import Config
from mirofish.impact import loader, views
from mirofish.impact.coverage import Member

START = date(2021, 1, 4)
EVENT_IDX = (100, 170, 240, 310, 380, 450, 520, 600, 660)
LATE_FROM = 560                 # LATE has prices only from here: 2 of the 9 events


def weekdays(n: int) -> list[date]:
    out, d = [], START
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def ser(dates, closes) -> pd.Series:
    return pd.Series(np.asarray(closes, float), index=pd.DatetimeIndex(pd.to_datetime(dates)))


@pytest.fixture(scope="module")
def world():
    n = 800
    d = weekdays(n)
    rng = np.random.default_rng(11)
    mkt = rng.normal(0.0003, 0.008, n)
    bench = ser(d, 1000 * np.cumprod(1 + mkt))
    stocks, meta = {}, {}
    sectors = ["Alpha", "Beta", "Gamma"]
    for i in range(24):
        r = 0.9 * mkt + rng.normal(0.0002, 0.012, n)
        stocks[f"S{i}"] = ser(d, 100 * np.cumprod(1 + r))
        meta[f"S{i}"] = loader.SymbolMeta(f"S{i}", f"Stock {i} Ltd", sectors[i % 3], "Expansion", (i + 1) * 1e8)
    r = 0.9 * mkt[LATE_FROM:] + rng.normal(0, 0.012, n - LATE_FROM)
    stocks["LATE"] = ser(d[LATE_FROM:], 80 * np.cumprod(1 + r))
    meta["LATE"] = loader.SymbolMeta("LATE", "Late Lister Ltd", "Alpha", "Expansion", 5e8)
    panel = loader.build_panel(stocks, bench, meta, sources={
        "classified_by_sector": {"Alpha": 10, "Beta": 9, "Gamma": 8}, "universe_rows": 27})
    cat = [CatalogueEvent(
        id=f"e{k}", title=f"Rate event {k}", event_type="RATE_DECISION", event_date=d[i],
        source_url="https://example.org", verified_on=date(2026, 1, 1),
        direction="UP" if k % 2 == 0 else "DOWN") for k, i in enumerate(EVENT_IDX)]
    return {"panel": panel, "cat": cat, "dates": d}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv(views.ENV_CACHE_DIR, str(tmp_path / "cache"))
    monkeypatch.setattr(views, "nifty50_members", lambda cfg=None, path=None: [
        Member("S0"), Member("S1"), Member("S2"), Member("S3"), Member("S4"),
        Member("GHOST", "Ghost Ltd")])
    views.clear_caches()
    yield
    views.clear_caches()


def kw(world, **extra):
    return dict(panel=world["panel"], catalogue=world["cat"], config=Config(), **extra)


def view(world, scope, **extra):
    return views.build_scenario_view(scope, "RATE_DECISION", world["dates"][-1], **kw(world, **extra))


def overview(world, scope, **extra):
    return views.build_scope_overview(scope, "RATE_DECISION", world["dates"][-1], **kw(world, **extra))


SCOPES = [
    Scope(kind=ScopeKind.UNIVERSE),
    Scope(kind=ScopeKind.NIFTY50),
    Scope(kind=ScopeKind.SECTOR, sector="Beta"),
    Scope(kind=ScopeKind.STOCK, symbol="S5"),
]


# ---- shape ---------------------------------------------------------------------------
@pytest.mark.parametrize("scope", SCOPES, ids=lambda s: s.key())
def test_view_validates_against_the_frozen_contract(world, scope):
    v = view(world, scope)
    again = ScenarioView.model_validate(json.loads(v.model_dump_json()))
    assert again == v
    expected = {ScopeKind.UNIVERSE: SubjectKind.BASKET, ScopeKind.NIFTY50: SubjectKind.INDEX,
                ScopeKind.SECTOR: SubjectKind.SECTOR, ScopeKind.STOCK: SubjectKind.STOCK}[scope.kind]
    assert v.subject.kind is expected and v.scope == scope
    assert v.horizons == [1, 5, 21] and 0 < v.n_events <= len(EVENT_IDX)
    assert [p.session for p in v.levels_abs] == list(range(22))
    assert v.n_events_subject <= v.n_events and v.evidence_level in {"THIN", "SOME", "STRONG"}


def test_subject_rules_and_levels_basis(world):
    d = world["dates"]
    stock = view(world, Scope(kind=ScopeKind.STOCK, symbol="s5.ns"))
    px = world["panel"].close[:, world["panel"].column("S5")]
    assert stock.last_close == pytest.approx(px[-1], abs=1e-3) and len(stock.history) == 120
    assert stock.history[-1].date == d[-1] and stock.history[0].date == d[-120]
    assert stock.levels_abs[0].median == pytest.approx(stock.last_close, abs=0.01)   # session 0 = today's close
    assert stock.levels_rel[0].median == 0 and stock.shrunk_to == "stock"
    assert len(stock.analogues) == stock.n_events_subject > 0         # every event, no top-60 cap
    assert all(a.path_abs[0] == pytest.approx(stock.last_close, abs=0.01) and len(a.path_abs) == 22
               and len(a.path_rel) == 22 for a in stock.analogues)
    assert [b.session for b in stock.baseline_band] == list(range(22))
    assert stock.baseline_band[0].low == stock.baseline_band[0].high
    assert stock.baseline_band[21].low < stock.last_close < stock.baseline_band[21].high

    nifty = view(world, Scope(kind=ScopeKind.NIFTY50))
    assert nifty.last_close == pytest.approx(float(world["panel"].bench[-1]), abs=1e-3)
    assert nifty.levels_rel == [] and all(a.path_rel == [] for a in nifty.analogues)
    assert [Basis.value for Basis in nifty.available_bases()] == ["ABSOLUTE"]
    assert nifty.shrunk_to == "market" and nifty.subject.n_members == 5   # GHOST has no prices

    beta = view(world, Scope(kind=ScopeKind.SECTOR, sector="Beta"))
    assert beta.last_close == 100.0 and beta.history[-1].close == pytest.approx(100.0, abs=1e-3)
    assert beta.subject.n_members == 8 and "equal-weight" in beta.subject.basket_note.lower()
    assert beta.levels_rel and beta.shrunk_to == "sector"

    uni = view(world, Scope(kind=ScopeKind.UNIVERSE))
    assert uni.last_close == 100.0 and uni.subject.kind is SubjectKind.BASKET


def test_cone_is_ordered_and_never_zero_width(world):
    for scope in SCOPES + [Scope(kind=ScopeKind.STOCK, symbol="LATE")]:
        v = view(world, scope)
        for pts in (v.levels_abs, v.levels_rel):
            for p in pts:
                assert p.p25 <= p.median <= p.p75
                if p.session >= 1:
                    assert p.p75 > p.p25, (scope.key(), p.session)
        for b in v.baseline_band:
            assert b.low <= b.high


def test_thin_stock_borrows_the_sector_cone_but_keeps_its_own_lines(world):
    v = view(world, Scope(kind=ScopeKind.STOCK, symbol="LATE"))
    assert v.n_events_subject == 2 and v.n_events > 5
    assert v.shrunk_to == "sector" and v.evidence_level == "THIN"
    assert len(v.analogues) == 2                                  # its own lines stay
    assert any("drawn from its sector" in w for w in v.warnings)
    widths = [p.p75 - p.p25 for p in v.levels_abs[1:]]
    assert min(widths) > 0
    # the cone is the sector's pooled estimate, not the quartiles of the 2 own lines
    own = np.array([a.path_abs for a in v.analogues])
    own_q = np.percentile(own[:, 21], [25, 50, 75])
    assert not np.allclose([v.levels_abs[21].p25, v.levels_abs[21].median, v.levels_abs[21].p75], own_q)


def test_stock_with_no_own_events_uses_sector_then_market(world):
    p = world["panel"]
    d = world["dates"]
    stocks = {"ONLY": ser(d[-30:], np.linspace(10, 12, 30))}
    for s in p.symbols:
        stocks[s] = ser(d, p.close[:, p.column(s)])
    meta = dict(p.meta)
    meta["ONLY"] = loader.SymbolMeta("ONLY", "Only Ltd", "Unclassified")
    q = loader.build_panel(stocks, ser(d, p.bench), meta)
    v = views.build_scenario_view(Scope(kind=ScopeKind.STOCK, symbol="ONLY"), "RATE_DECISION", d[-1],
                                  panel=q, catalogue=world["cat"], config=Config())
    assert v.n_events_subject == 0 and v.analogues == [] and v.shrunk_to == "market"
    assert v.levels_abs and all(pt.p75 > pt.p25 for pt in v.levels_abs[1:])
    assert v.evidence_level == "THIN"


def test_unknown_stock_gives_an_empty_valid_view(world):
    v = view(world, Scope(kind=ScopeKind.STOCK, symbol="NOPE"))
    assert v.last_close is None and v.levels_abs == [] and v.history == []
    assert v.evidence_level == "NONE" and v.shrunk_to is None and v.warnings


def test_event_type_without_events_gives_none(world):
    v = views.build_scenario_view(Scope(kind=ScopeKind.UNIVERSE), "BUDGET", world["dates"][-1], **kw(world))
    assert v.n_events == 0 and v.evidence_level == "NONE" and v.levels_abs == []


def test_direction_matching_narrows_analogues(world):
    all_ = view(world, Scope(kind=ScopeKind.UNIVERSE))
    up = view(world, Scope(kind=ScopeKind.UNIVERSE), direction="UP")
    assert up.n_events == 5 and all_.n_events == 9 and up.direction == "UP"


def test_subject_id_picks_a_member(world):
    v = view(world, Scope(kind=ScopeKind.NIFTY50), subject_id="S2")
    assert v.subject.kind is SubjectKind.STOCK and v.subject.id == "S2" and v.scope.kind is ScopeKind.NIFTY50
    v2 = view(world, Scope(kind=ScopeKind.UNIVERSE), subject_id="Gamma")
    assert v2.subject.kind is SubjectKind.SECTOR
    with pytest.raises(ValueError):
        view(world, Scope(kind=ScopeKind.NIFTY50), subject_id="S20")      # a stock outside the scope
    with pytest.raises(ValueError):
        view(world, Scope(kind=ScopeKind.UNIVERSE), subject_id="Nothing")


def test_horizon_option(world):
    v = view(world, Scope(kind=ScopeKind.STOCK, symbol="S1"), horizon=5)
    assert v.horizons == [1, 5] and v.levels_abs[-1].session == 5
    long = view(world, Scope(kind=ScopeKind.STOCK, symbol="S1"), horizon=30)
    assert long.horizons == [1, 5, 21, 30] and long.levels_abs[-1].session == 30


# ---- subset invariants -------------------------------------------------------------------
def test_scope_rows_are_subsets_of_the_universe_rows(world):
    uni = overview(world, Scope(kind=ScopeKind.UNIVERSE))
    nifty = overview(world, Scope(kind=ScopeKind.NIFTY50))
    sector = overview(world, Scope(kind=ScopeKind.SECTOR, sector="Beta"))
    one = overview(world, Scope(kind=ScopeKind.STOCK, symbol="S4"))
    by_sym = {r["symbol"]: r for r in uni["stocks"]}
    assert len(uni["stocks"]) == 25 and uni["coverage"]["with_prices"] == 25
    assert uni["coverage"]["requested"] == 27 and uni["coverage"]["with_evidence"] == 25
    assert {r["symbol"] for r in nifty["stocks"]} == {"S0", "S1", "S2", "S3", "S4"}
    for r in nifty["stocks"] + sector["stocks"] + one["stocks"]:
        assert r == by_sym[r["symbol"]]                              # identical to the universe row
    assert {r["sector"] for r in sector["stocks"]} == {"Beta"} and len(sector["stocks"]) == 8
    by_sec = {r["sector"]: r for r in uni["sectors"]}
    for r in nifty["sectors"] + sector["sectors"] + one["sectors"]:
        assert r == by_sec[r["sector"]]
    assert [r["sector"] for r in sector["sectors"]] == ["Beta"] and len(one["stocks"]) == 1
    assert nifty["market"] == uni["market"] == one["market"] and nifty["n_events"] == uni["n_events"]
    assert nifty["coverage"]["text"] == "Nifty 50: 5 of 6 have prices"
    assert nifty["coverage"]["nifty_members_missing"] == ["GHOST"]
    assert nifty["coverage"]["with_evidence"] == 5 and nifty["horizons"] == [1, 5, 21]
    json.dumps(nifty)                                                # plain JSON types only


def test_overview_rows_match_the_agent_row_builder(world):
    from mirofish.impact.rows import build_rows

    uni = overview(world, Scope(kind=ScopeKind.UNIVERSE))
    us = views.get_universe_study(world["panel"], world["cat"], "RATE_DECISION", world["dates"][-1])
    sectors, stocks = build_rows(world["panel"], us.study)
    assert [s.symbol for s in stocks] == [r["symbol"] for r in uni["stocks"]]
    assert stocks[0].model_dump(mode="json") == uni["stocks"][0]
    assert uni["stocks"][0]["phase"] == "Expansion"                  # no snapshot date: shown


def test_replay_hides_phase_in_the_overview(world):
    p = world["panel"]
    p.sources["universe_snapshot_date"] = (world["dates"][-1] + timedelta(days=30)).isoformat()
    try:
        o = overview(world, Scope(kind=ScopeKind.UNIVERSE))
        assert all(r["phase"] is None for r in o["stocks"])
        assert any("historical replay" in w for w in o["warnings"])
    finally:
        p.sources.pop("universe_snapshot_date")


# ---- cache -----------------------------------------------------------------------------------
def test_switching_scope_does_not_recompute_the_study(world):
    for scope in SCOPES:
        view(world, scope)
        overview(world, scope)
    assert views.STATS["study_computed"] == 1 and views.STATS["memory_hits"] >= 7
    view(world, SCOPES[0], direction="UP")                           # a different study key
    assert views.STATS["study_computed"] == 2


def test_study_is_reloaded_from_disk(world, tmp_path):
    a = view(world, SCOPES[3])
    assert any(Path(tmp_path / "cache").glob("study_*.pkl"))
    views._STUDIES.clear()
    b = view(world, SCOPES[3])
    assert views.STATS["study_computed"] == 1 and views.STATS["disk_hits"] == 1
    assert a == b


def test_cache_key_follows_the_price_data(world):
    view(world, SCOPES[0])
    p = world["panel"]
    other = loader.PricePanel(**{**p.__dict__, "close": p.close * 1.01, "_col": {}})
    views.build_scenario_view(SCOPES[0], "RATE_DECISION", world["dates"][-1], panel=other,
                              catalogue=world["cat"], config=Config())
    assert views.STATS["study_computed"] == 2


# ---- point in time --------------------------------------------------------------------------
def test_no_bar_after_as_of_and_future_prices_cannot_change_levels(world):
    d = world["dates"]
    as_of = d[500]
    full = views.build_scenario_view(SCOPES[3], "RATE_DECISION", as_of, **kw(world))
    assert full.history[-1].date <= as_of and full.as_of == as_of
    assert all(a.date <= as_of for a in full.analogues)
    p = world["panel"]
    k = 501
    cut = loader.PricePanel(**{**p.__dict__, "dates": p.dates[:k], "close": p.close[:k].copy(),
                               "bench": p.bench[:k].copy(), "jump_cum": p.jump_cum[:k].copy(), "_col": {}})
    only = views.build_scenario_view(SCOPES[3], "RATE_DECISION", as_of, panel=cut,
                                     catalogue=world["cat"], config=Config())
    assert only.levels_abs == full.levels_abs and only.n_events == full.n_events
    assert full.n_events < 9                                         # unrealised later events are excluded


def test_truncate_panel_drops_later_sessions(world):
    p = world["panel"]
    q = views.truncate_panel(p, world["dates"][300])
    assert q.dates[-1] == world["dates"][300] and q.close.shape[0] == 301
    assert views.truncate_panel(p, world["dates"][-1]) is p


# ---- wording -------------------------------------------------------------------------------------
FORBID = re.compile(r"\b(buy|sell|target|stop|trade view|position siz|exposure|advice|recommend)", re.I)


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v)


@pytest.mark.parametrize("scope", SCOPES + [Scope(kind=ScopeKind.STOCK, symbol="LATE")], ids=lambda s: s.key())
def test_no_advice_wording_in_any_string(world, scope):
    v = view(world, scope, direction="UP")
    dump = v.model_dump(mode="json")
    own = {k: x for k, x in dump.items() if k not in {"caption", "honesty_strip"}}
    for text in _strings(own):
        assert scan_text(text) == [] and not FORBID.search(text), text
    for text in (dump["caption"], dump["honesty_strip"]):
        assert scan_text(text) == []                                  # negated forms only
    o = overview(world, scope)
    for text in _strings({k: x for k, x in o.items() if k != "stocks"}):
        assert scan_text(text) == [] and not FORBID.search(text), text
    assert "forecast" in dump["caption"].lower() and v.subject.name


def test_honesty_strip_follows_the_validation_report(world, tmp_path):
    v = view(world, SCOPES[0])
    assert v.honesty_strip.startswith("Tested: no better than 12-month momentum")
    assert v.validation_label and "momentum" in (v.validation_caveat or "")
