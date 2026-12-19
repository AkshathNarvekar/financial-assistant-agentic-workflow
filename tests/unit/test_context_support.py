"""Shared builders for the test_context_* modules (no tests in here)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from mirofish.contracts import Scope
from mirofish.impact.loader import SymbolMeta, build_panel

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "context"
RUN = date(2026, 10, 20)           # run date used by most tests; the tiny snapshot is dated the day before
SNAP = date(2026, 10, 19)

SCOPES = [
    Scope(kind="UNIVERSE"),
    Scope(kind="NIFTY50"),
    Scope(kind="SECTOR", sector="Technology"),
    Scope(kind="STOCK", symbol="AAA"),
]

CYCLE_HEADER = (
    "ticker,company_name,sector,as_of_date,close,cycle_phase,cycle_confidence,"
    "transition_risk,pending_phase,dwell_progress\n"
)
CYCLE_ROWS = [
    "AAA.NS,Aaa Ltd,Technology,2026-10-19,100.0,EXPANSION,0.80,low,,\n",
    "BBB.NS,Bbb Ltd,Technology,2026-10-19,50.0,DISTRIBUTION,0.60,high,CONTRACTION,9/14\n",
    "CCC.NS,Ccc Ltd,Energy,2026-10-19,20.0,CONTRACTION,0.55,low,,\n",
    "DDD.NS,Ddd Ltd,Energy,2026-10-19,10.0,ACCUMULATION,0.70,medium,EXPANSION,3/14\n",
]
INDEX_STATE = {
    "confirmed_phase": "DISTRIBUTION", "candidate_phase": "CONTRACTION",
    "candidate_count": 9, "as_of_date": "2026-10-19",
}


def write_cycle_dir(tmp_path: Path, snapshot: str = "2026-10-19") -> Path:
    d = tmp_path / "universe_cycle"
    d.mkdir(exist_ok=True)
    rows = "".join(CYCLE_ROWS).replace("2026-10-19", snapshot)
    (d / "latest.csv").write_text(CYCLE_HEADER + rows, encoding="utf-8")
    (d / "index_state.json").write_text(
        json.dumps({**INDEX_STATE, "as_of_date": snapshot}), encoding="utf-8")
    return d


def write_coverage(tmp_path: Path) -> Path:
    """Four 'Nifty 50' members: AAA, BBB, NEWCO (priced as DDD / UP2) and ZZZ (absent everywhere)."""
    p = tmp_path / "coverage.yaml"
    p.write_text(
        "nifty50:\n  constituents:\n"
        '    - { symbol: "AAA.NS", name: "Aaa" }\n'
        '    - { symbol: "BBB.NS", name: "Bbb" }\n'
        '    - { symbol: "NEWCO.NS", name: "Newco", price_aliases: ["DDD.NS", "UP2.NS"] }\n'
        '    - { symbol: "ZZZ.NS", name: "Zzz" }\n',
        encoding="utf-8",
    )
    return p


def make_panel(as_of: date = SNAP, sessions: int = 260):
    """Ten stocks on a Nifty calendar: six rise every session (above their 200-day average,
    all advancing on the last day), four fall every session."""
    dates = pd.bdate_range(end=pd.Timestamp(as_of), periods=sessions)
    bench = pd.Series(np.linspace(10000, 11000, sessions), index=dates)
    series, meta = {}, {}
    plan = {
        "AAA": ("Technology", +1), "UP1": ("Technology", +1), "UP2": ("Technology", +1),
        "UP3": ("Energy", +1), "UP4": ("Energy", +1), "UP5": ("Energy", +1),
        "DOWN1": ("Energy", -1), "DOWN2": ("Utilities", -1), "DOWN3": ("Utilities", -1), "BBB": ("Utilities", -1),
    }
    for sym, (sector, sign) in plan.items():
        path = np.linspace(100, 150, sessions) if sign > 0 else np.linspace(150, 100, sessions)
        series[sym] = pd.Series(path, index=dates)
        meta[sym] = SymbolMeta(symbol=sym, sector=sector)
    return build_panel(series, bench, meta, as_of=as_of)


def write_config(tmp_path: Path, extra: str = "", *, cycle_dir: Path | None = None, coverage: Path | None = None) -> Path:
    """A context.yaml that points every builtin source at tmp files and the fixtures at the repo's."""
    cyc = cycle_dir or write_cycle_dir(tmp_path)
    cov = coverage or write_coverage(tmp_path)
    body = (
        f'fixtures_dir: "{FIXTURES.as_posix()}"\n'
        "builtin:\n"
        f'  cycle_data_dir: "{Path(cyc).as_posix()}"\n'
        f'  coverage_file: "{Path(cov).as_posix()}"\n'
        f'  panel_cache_dir: "{(tmp_path / "no_panel").as_posix()}"\n'
        f'  archive_dir: "{(tmp_path / "no_archive").as_posix()}"\n'
        "  breadth_min_stocks: 2\n"
    )
    p = tmp_path / "context.yaml"
    p.write_text(body + extra, encoding="utf-8")
    return p


def breadth_override(as_of: date = SNAP, **kw):
    """{slice: {kind: adapter}} giving breadth a synthetic panel in place of the disk loader."""
    from mirofish.context.adapters import BuiltinBreadth

    panel = make_panel(as_of)
    return {"breadth": {"builtin": BuiltinBreadth(panel_loader=lambda d: panel, min_stocks=2, **kw)}}
