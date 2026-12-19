"""Forward ledger: append-only, hash-chained, resolved only after the horizon."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from mirofish.contracts.base import DataQuality
from mirofish.contracts.impact import EventImpactOutput
from mirofish.core.context import RunContext
from mirofish.governance import forward_ledger as fl

TODAY = date(2026, 10, 21)               # a Wednesday
NOW = datetime(2026, 10, 21, 9, 0, tzinfo=timezone.utc)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "ledger" / "forward_ledger.jsonl"


def _issue(path, run_id="r1", subject="market:NIFTY", h=5, p25=-1.0, med=0.2, p75=1.5, **kw):
    return fl.issue(run_id=run_id, as_of=TODAY, subject=subject, measure="nifty_return_pct",
                    horizon_sessions=h, p25=p25, median=med, p75=p75, evidence_level="THIN",
                    path=path, now=kw.pop("now", NOW), **kw)


def test_issue_writes_a_chained_entry(path):
    e1 = _issue(path)
    e2 = _issue(path, subject="sector:IT")
    assert e1["prev_hash"] == fl.GENESIS and e2["prev_hash"] == e1["entry_hash"]
    assert e1["kind"] == "issue" and e1["as_of"] == "2026-10-21" and e1["horizon_sessions"] == 5
    assert (e1["p25"], e1["median"], e1["p75"]) == (-1.0, 0.2, 1.5)
    assert e1["earliest_resolution"] == "2026-10-28"           # 5 weekdays after Wed 21 Oct
    ok, msg = fl.verify_chain(path)
    assert ok, msg
    assert len(path.read_text().splitlines()) == 2


def test_the_same_run_subject_and_horizon_is_not_issued_twice(path):
    assert _issue(path) is not None
    assert _issue(path) is None
    assert fl.ledger_summary(path)["issued"] == 1


def test_replays_and_elapsed_horizons_are_refused(path):
    with pytest.raises(fl.LedgerError, match="not today"):
        fl.issue(run_id="r", as_of=date(2024, 6, 28), subject="s", measure="m", horizon_sessions=5,
                 p25=0, median=1, p75=2, evidence_level="THIN", path=path, now=NOW)
    with pytest.raises(fl.LedgerError):                       # future as_of is not live either
        fl.issue(run_id="r", as_of=date(2026, 10, 25), subject="s", measure="m", horizon_sessions=5,
                 p25=0, median=1, p75=2, evidence_level="THIN", path=path, now=NOW)
    with pytest.raises(fl.LedgerError, match="finite"):
        _issue(path, p25=2.0, med=1.0, p75=3.0)
    assert not path.exists()


def test_resolution_only_after_the_horizon_and_only_once(path):
    e = _issue(path)
    with pytest.raises(fl.LedgerError, match="not passed"):
        fl.resolve(e, 0.5, path=path, now=NOW)
    later = datetime(2026, 10, 28, 18, 0, tzinfo=timezone.utc)
    with pytest.raises(fl.LedgerError, match="future"):
        fl.resolve(e, 0.5, resolved_on=date(2026, 11, 30), path=path, now=later)
    r = fl.resolve(e, 0.5, path=path, now=later)
    assert r["kind"] == "resolution" and r["issue_hash"] == e["entry_hash"] and r["within_p25_p75"] is True
    assert r["prev_hash"] == e["entry_hash"]
    with pytest.raises(fl.LedgerError, match="already"):
        fl.resolve(e, 0.4, path=path, now=later)
    with pytest.raises(fl.LedgerError, match="not an issue"):
        fl.resolve({"entry_hash": "nope"}, 0.4, path=path, now=later)
    with pytest.raises(fl.LedgerError, match="finite"):
        fl.resolve(_issue(path, subject="x"), float("nan"), path=path, now=later)
    assert fl.verify_chain(path)[0]


def test_summary_counts_and_coverage(path):
    later = datetime(2026, 11, 20, tzinfo=timezone.utc)
    s0 = fl.ledger_summary(path)
    assert (s0["issued"], s0["resolved"], s0["unresolved"], s0["coverage_p25_p75"]) == (0, 0, 0, None)
    es = [_issue(path, subject=f"s{i}") for i in range(4)]
    s1 = fl.ledger_summary(path)
    assert (s1["issued"], s1["resolved"], s1["unresolved"], s1["coverage_p25_p75"]) == (4, 0, 4, None)
    fl.resolve(es[0], 0.0, path=path, now=later)            # inside
    fl.resolve(es[1], 9.0, path=path, now=later)            # above
    fl.resolve(es[2], -5.0, path=path, now=later)           # below
    s2 = fl.ledger_summary(path)
    assert (s2["issued"], s2["resolved"], s2["unresolved"]) == (4, 3, 1)
    assert s2["coverage_p25_p75"] == pytest.approx(1 / 3, abs=1e-3) and s2["chain_ok"]


# -- tamper detection ---------------------------------------------------------------------
def _lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_editing_an_entry_breaks_the_chain(path):
    _issue(path)
    _issue(path, subject="sector:IT")
    _issue(path, subject="sector:Auto")
    lines = _lines(path)
    row = json.loads(lines[1])
    row["p75"] = 99.0                                       # widen a frozen range after the fact
    lines[1] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok, msg = fl.verify_chain(path)
    assert not ok and "line 2" in msg and "edited" in msg
    assert fl.ledger_summary(path)["chain_ok"] is False
    with pytest.raises(fl.LedgerError, match="broken"):
        _issue(path, subject="sector:Metals")               # nothing is appended onto a broken chain


def test_deleting_or_reordering_entries_breaks_the_chain(path):
    for i in range(3):
        _issue(path, subject=f"s{i}")
    lines = _lines(path)
    path.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")        # middle one removed
    ok, msg = fl.verify_chain(path)
    assert not ok and "line 2" in msg
    path.write_text("\n".join([lines[1], lines[0], lines[2]]) + "\n", encoding="utf-8")
    assert not fl.verify_chain(path)[0]


def test_editing_a_resolution_is_detected(path):
    e = _issue(path)
    fl.resolve(e, 5.0, path=path, now=datetime(2026, 11, 20, tzinfo=timezone.utc))      # outside the range
    lines = _lines(path)
    res = json.loads(lines[1])
    res["within_p25_p75"] = True
    lines[1] = json.dumps(res)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert not fl.verify_chain(path)[0]


# -- record_run ---------------------------------------------------------------------------
def _impact(evidence="THIN", quality=DataQuality.LOCAL_HISTORY):
    return EventImpactOutput.model_validate({
        "agent_name": "event_impact", "agent_id": 21, "quality": quality.value, "as_of": TODAY.isoformat(),
        "event_type": "RATE_DECISION", "horizons": [5, 21], "n_events_used": 4, "evidence_level": evidence,
        "market": {"5": {"median": 0.3, "p25": -0.5, "p75": 1.0, "n": 4, "hit_rate": 0.5},
                   "21": {"median": 0.8, "p25": -1.0, "p75": 2.0, "n": 4, "hit_rate": 0.5}},
        "sectors": [{"sector": "IT", "n_stocks": 10, "evidence": "THIN",
                     "rel": {"5": {"median": -0.2, "p25": -1.0, "p75": 0.6, "hit_rate": 0.5, "n_events": 4}}}],
        "stocks": [{"symbol": "TCS", "n_events_stock": 3, "sector": "IT",
                    "rel": {"5": {"median": 0.1, "p25": -1.0, "p75": 1.0, "hit_rate": 0.5, "n_events": 3,
                                  "shrunk_to": "sector"}}},
                   {"symbol": "INFY", "n_events_stock": 3, "sector": "IT",
                    "rel": {"5": {"median": 0.1, "p25": -1.0, "p75": 1.0, "hit_rate": 0.5, "n_events": 3,
                                  "shrunk_to": "sector"}}}],
    })


def _ctx(config, impact, as_of=TODAY, scope_key=None):
    ctx = RunContext(as_of=as_of, offline=True, config=config, run_id="run_test_1")
    ctx.event = SimpleNamespace(model_dump=lambda mode="json": {"title": "RBI decision", "event_type": "RATE_DECISION"})
    ctx.scope_key = scope_key
    if impact is not None:
        ctx.put("event_impact", impact)
    return ctx


def test_record_run_freezes_market_sector_and_scoped_stock_ranges(config, path):
    out = fl.record_run(_ctx(config, _impact(), scope_key="stock:TCS"), path=path, now=NOW)
    subjects = sorted((e["subject"], e["horizon_sessions"]) for e in out)
    assert subjects == [("market:NIFTY", 5), ("market:NIFTY", 21), ("sector:IT", 5), ("stock:TCS", 5)]
    e = next(x for x in out if x["subject"] == "market:NIFTY" and x["horizon_sessions"] == 21)
    assert (e["p25"], e["median"], e["p75"]) == (-1.0, 0.8, 2.0)
    assert e["run_id"] == "run_test_1" and e["evidence_level"] == "THIN" and e["scope_key"] == "stock:TCS"
    assert e["event"]["title"] == "RBI decision" and e["issued_at"] == NOW.isoformat()
    assert fl.record_run(_ctx(config, _impact(), scope_key="stock:TCS"), path=path, now=NOW) == []   # idempotent
    assert fl.ledger_summary(path)["issued"] == 4 and fl.verify_chain(path)[0]


def test_record_run_skips_runs_that_are_not_forward_records(config, path):
    assert fl.record_run(_ctx(config, None), path=path, now=NOW) == []
    assert fl.record_run(_ctx(config, _impact("NONE")), path=path, now=NOW) == []
    assert fl.record_run(_ctx(config, _impact(quality=DataQuality.MISSING)), path=path, now=NOW) == []
    assert fl.record_run(_ctx(config, _impact(), as_of=date(2024, 6, 28)), path=path, now=NOW) == []   # replay
    assert not path.exists()
