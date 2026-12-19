"""Market Cycle agent - fixture-dir tests, independent of the real data."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import pytest

from mirofish.agents.layer2_analytics.market_cycle_agent import MarketCycleAgent
from mirofish.contracts.base import DataQuality
from mirofish.core.context import RunContext

HEADER = (
    "ticker,company_name,sector,as_of_date,close,cycle_phase,cycle_confidence,"
    "transition_risk,pending_phase,dwell_progress\n"
)
ROWS = [
    "AAA.NS,Aaa Ltd,Technology,2026-10-19,100.0,EXPANSION,0.80,low,,\n",
    "BBB.NS,Bbb Ltd,Technology,2026-10-19,50.0,DISTRIBUTION,0.60,high,CONTRACTION,9/14\n",
    "CCC.NS,Ccc Ltd,Energy,2026-10-19,20.0,CONTRACTION,0.55,low,,\n",
    "DDD.NS,Ddd Ltd,Energy,2026-10-19,10.0,ACCUMULATION,0.70,medium,EXPANSION,3/14\n",
]
INDEX = {
    "confirmed_phase": "DISTRIBUTION",
    "candidate_phase": "CONTRACTION",
    "candidate_count": 9,
    "as_of_date": "2026-10-19",
}


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "universe_cycle"
    d.mkdir()
    (d / "latest.csv").write_text(HEADER + "".join(ROWS), encoding="utf-8")
    (d / "index_state.json").write_text(json.dumps(INDEX), encoding="utf-8")
    monkeypatch.setenv("MARKET_CYCLE_DATA_DIR", str(d))
    return d


def _ctx(config, as_of=date(2026, 10, 20), event=None, offline=True):
    ctx = RunContext(as_of=as_of, offline=offline, config=config)
    if event is not None:
        ctx.event = event
    return ctx


async def _run(config, **kw):
    return await MarketCycleAgent(config=config).run(_ctx(config, **kw))


async def test_normal(config, data_dir):
    out = await _run(config)
    assert out.quality is not DataQuality.MISSING
    assert out.as_of_snapshot == date(2026, 10, 19)
    assert out.index_phase == "Distribution"
    assert out.index_pending_phase == "Contraction"
    assert out.index_dwell_progress == "9/15"
    assert out.universe_size == 4
    assert out.phase_counts == {
        "Accumulation": 1, "Expansion": 1, "Distribution": 1, "Contraction": 1,
    }
    assert out.share_change_building == 0.5
    claims = [e.claim for e in out.evidence]
    assert any(c.startswith("Nifty 50 phase: Distribution, reading pending") for c in claims)
    assert any("did not predict returns" in c for c in claims)
    assert len(out.limitations) >= 4
    assert not out.warnings


async def test_missing_dir(config, tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_CYCLE_DATA_DIR", str(tmp_path / "nope"))
    out = await _run(config)
    assert out.quality is DataQuality.MISSING
    assert out.warnings
    assert out.limitations


async def test_unreadable_file(config, data_dir):
    (data_dir / "latest.csv").write_bytes(b"\xff\xfe\x00garbage")
    out = await _run(config)
    assert out.quality is DataQuality.MISSING
    assert out.limitations


async def test_missing_columns(config, data_dir):
    (data_dir / "latest.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    out = await _run(config)
    assert out.quality is DataQuality.MISSING


async def test_snapshot_newer_than_as_of(config, data_dir):
    out = await _run(config, as_of=date(2026, 10, 1))
    assert out.quality is DataQuality.MISSING
    assert "snapshot is newer than as_of" in out.warnings
    assert out.index_phase is None
    assert out.evidence == []
    assert out.limitations


async def test_same_day_is_valid(config, data_dir):
    out = await _run(config, as_of=date(2026, 10, 19))
    assert out.quality is not DataQuality.MISSING


async def test_stale_snapshot_warns(config, data_dir):
    out = await _run(config, as_of=date.today())   # newest allowed as_of; the snapshot is weeks older
    assert out.quality is not DataQuality.MISSING
    assert any("older than as_of" in w for w in out.warnings)


async def test_duplicate_and_damaged_rows(config, data_dir):
    extra = (
        "AAA.NS,Aaa Ltd,Technology,2026-10-19,101.0,CONTRACTION,0.80,low,,\n"  # duplicate
        "EEE.NS,Eee Ltd,Energy,2026-10-19,5.0,SIDEWAYS,0.5,low,,\n"            # bad phase
        "FFF.NS,Fff Ltd,Energy,2026-10-19,-1,EXPANSION,0.5,low,,\n"            # bad close
        "GGG.NS,Ggg Ltd,Energy,not-a-date,5,EXPANSION,0.5,low,,\n"             # bad date
        "<<<<<<< HEAD\n"
    )
    with (data_dir / "latest.csv").open("a", encoding="utf-8") as fh:
        fh.write(extra)
    out = await _run(config, event=SimpleNamespace(symbols=["AAA"]))
    assert out.universe_size == 4
    assert out.rows_skipped == 5
    assert any("skipped" in w for w in out.warnings)
    assert out.symbols[0].phase == "Contraction"  # last duplicate wins


async def test_symbol_lookup_with_suffix(config, data_dir):
    event = SimpleNamespace(symbols=["bbb", "CCC.NS", "ZZZ", "^NSEI"])
    out = await _run(config, event=event)
    rows = {r.symbol: r for r in out.symbols}
    assert set(rows) == {"bbb", "CCC.NS", "ZZZ"}
    b = rows["bbb"]
    assert (b.phase, b.pending_phase, b.pending_progress, b.confidence) == (
        "Distribution", "Contraction", "9/14", 0.60,
    )
    assert rows["CCC.NS"].phase == "Contraction" and rows["CCC.NS"].pending_phase is None
    assert rows["ZZZ"].found is False
    assert any("ZZZ" in w for w in out.warnings)
    # sectors of the requested symbols are summarised
    assert {s.sector for s in out.sectors} == {"Technology", "Energy"}
    claims = " ".join(e.claim for e in out.evidence)
    assert "not a probability" in claims


async def test_no_event_attribute(config, data_dir):
    out = await _run(config)  # RunContext has no `event`
    assert out.symbols == [] and out.sectors == []


async def test_dict_event_and_sector(config, data_dir):
    out = await _run(config, event={"symbol": "AAA.NS", "sector": "energy"})
    assert [r.symbol for r in out.symbols] == ["AAA.NS"]
    assert {s.sector for s in out.sectors} == {"Technology", "Energy"}


async def test_index_state_damaged_degrades_gracefully(config, data_dir):
    (data_dir / "index_state.json").write_text("{not json", encoding="utf-8")
    out = await _run(config)
    assert out.index_phase is None
    assert out.universe_size == 4
    assert any("index_state.json" in w for w in out.warnings)


async def test_execute_wrapper_stamps_identity(config, data_dir):
    agent = MarketCycleAgent(config=config)
    out = await agent.execute(_ctx(config))
    assert out is not None and out.agent_name == "market_cycle" and out.agent_id == 20


def test_registered():
    from mirofish.core.registry import get_agent_class

    assert get_agent_class("market_cycle") is MarketCycleAgent
