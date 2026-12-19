"""Builtin adapters: context computed in-process from local data.

What works on real local data today:
  * CYCLE    Market Cycle snapshot (data/universe_cycle), sliced to the scope.
  * BREADTH  share above the 200-day average and advance/decline from the merged
             price panel (impact loader), for the scope, at the run date.
  * MACRO    only what can be verified offline: the RBI repo rate from a hand-kept
             table that ends in 2023-02. Past about four months after its last
             decision it returns NOT_CONNECTED rather than a stale number.
  * PRICE_BAND, FORENSICS  no local implementation: NOT_CONNECTED.

Everything here is descriptive context. A reading never changes a number elsewhere.
"""

from __future__ import annotations

import csv
import json
import os
import warnings as _warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np

from mirofish.agents.layer2_analytics.market_cycle_agent import (
    INDEX_WAIT_DAYS,
    STOCK_WAIT_DAYS,
    VALID_PHASES,
    _norm_symbol,
    _parse_date,
    _title,
    _to_float,
)
from mirofish.context._common import not_connected, one_line
from mirofish.context.members import nifty50_members
from mirofish.contracts.base import DataQuality, utcnow
from mirofish.contracts.context_in import ConnectionStatus, ContextSlice, Envelope, Source, SourceKind
from mirofish.contracts.scope import Scope, ScopeKind

ROOT = Path(__file__).resolve().parents[4]          # the mirofish folder
ENV_CYCLE_DIR = "MARKET_CYCLE_DATA_DIR"
VERSION = "1"

CYCLE_LIMITATIONS = [
    "Descriptive trend and momentum state; in testing it did not predict returns.",
    f"A stock's new phase is reported only after {STOCK_WAIT_DAYS} straight daily readings "
    f"({INDEX_WAIT_DAYS} for the Nifty 50); a pending change shows as n/{STOCK_WAIT_DAYS}.",
    "Only surviving stocks with price signals are in the snapshot.",
]


def _envelope(
    slice_: ContextSlice, name: str, as_of: date, summary: str, *, scores: dict[str, float],
    payload: dict[str, Any], tags: list[str], limitations: list[str], warnings: list[str] | None = None,
    quality: DataQuality = DataQuality.LOCAL_HISTORY,
) -> Envelope:
    return Envelope(
        slice=slice_, status=ConnectionStatus.CONNECTED,
        source=Source(kind=SourceKind.BUILTIN, name=name, version=VERSION),
        quality=quality, as_of=as_of, fetched_at=utcnow(), summary=one_line(summary),
        tags=tags, scores=scores, payload=payload, warnings=list(warnings or []),
        limitations=limitations,
    )


# ============================================================================ CYCLE
@dataclass
class CycleSnapshot:
    rows: dict[str, dict[str, str]] = field(default_factory=dict)   # by normalised symbol
    snapshot_date: date | None = None
    skipped: int = 0


def read_cycle_snapshot(path: Path) -> CycleSnapshot:
    """latest.csv rows with the same validity rules as the market_cycle agent."""
    snap = CycleSnapshot()
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        need = ("ticker", "as_of_date", "close", "cycle_phase")
        missing = [c for c in need if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"missing columns: {', '.join(missing)}")
        for row in reader:
            ticker = (row.get("ticker") or "").strip()
            phase = (row.get("cycle_phase") or "").strip().upper()
            close = _to_float(row.get("close"))
            d = _parse_date(row.get("as_of_date"))
            if not ticker or phase not in VALID_PHASES or close is None or close <= 0 or d is None:
                snap.skipped += 1
                continue
            r = {k: (v or "").strip() for k, v in row.items() if k is not None}
            r["_phase"], r["_date"] = phase, d.isoformat()
            key = _norm_symbol(ticker)
            if key in snap.rows:
                snap.skipped += 1
            snap.rows[key] = r
    dates = [date.fromisoformat(r["_date"]) for r in snap.rows.values()]
    snap.snapshot_date = max(dates) if dates else None
    return snap


def _pending(row: dict[str, str]) -> tuple[str | None, str | None]:
    p = (row.get("pending_phase") or "").strip().upper()
    if p not in VALID_PHASES or p == row["_phase"]:
        return None, None
    prog = (row.get("dwell_progress") or "").strip()
    return _title(p), (prog or f"?/{STOCK_WAIT_DAYS}")


def _mix(rows: list[dict[str, str]]) -> dict[str, int]:
    c = Counter(r["_phase"] for r in rows)
    return {_title(p): c.get(p, 0) for p in VALID_PHASES}  # type: ignore[misc]


def _mix_text(counts: dict[str, int]) -> str:
    total = sum(counts.values()) or 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    return ", ".join(f"{k} {v / total * 100:.0f}%" for k, v in ranked if v)


class BuiltinCycle:
    """Market Cycle phase mix of the scope, from the daily snapshot files."""

    def __init__(self, data_dir: Path | str | None = None, coverage_file: Path | str | None = None) -> None:
        self._data_dir = Path(data_dir) if data_dir else None
        self._coverage = coverage_file

    def data_dir(self) -> Path:
        if self._data_dir:
            return self._data_dir
        env = os.environ.get(ENV_CYCLE_DIR)
        return Path(env) if env else (ROOT.parent / "data" / "universe_cycle").resolve()

    def get(self, scope: Scope, as_of: date) -> Envelope:
        sl = ContextSlice.CYCLE
        d = self.data_dir()
        path = d / "latest.csv"
        if not path.is_file():
            return not_connected(sl, f"market cycle data not found at {d}", CYCLE_LIMITATIONS)
        try:
            snap = read_cycle_snapshot(path)
        except Exception as exc:  # noqa: BLE001
            return not_connected(sl, f"market cycle data unreadable: {exc}", CYCLE_LIMITATIONS)
        if not snap.rows or snap.snapshot_date is None:
            return not_connected(sl, "market cycle snapshot has no usable rows", CYCLE_LIMITATIONS)
        if snap.snapshot_date > as_of:
            return not_connected(
                sl, f"snapshot dated {snap.snapshot_date} is newer than the run date {as_of}; "
                    "present data is not used for a past date", CYCLE_LIMITATIONS,
            )

        warns: list[str] = []
        if snap.skipped:
            warns.append(f"{snap.skipped} damaged or duplicate rows in latest.csv were skipped")
        index = self._index_state(d / "index_state.json", as_of, warns)

        payload: dict[str, Any] = {
            "scope_key": scope.key(), "snapshot_date": snap.snapshot_date.isoformat(),
            "universe_size": len(snap.rows),
        }
        if index:
            payload.update(index)
        scores: dict[str, float] = {}
        tags: list[str] = []
        limitations_extra: list[str] = []

        if scope.kind is ScopeKind.STOCK:
            row = snap.rows.get(scope.symbol or "")
            if row is None:
                return not_connected(sl, f"{scope.symbol} is not in the market cycle snapshot", CYCLE_LIMITATIONS)
            phase = _title(row["_phase"])
            pend, prog = _pending(row)
            conf = _to_float(row.get("cycle_confidence"))
            payload.update({"symbol": scope.symbol, "phase": phase, "sector": row.get("sector") or None,
                            "pending_phase": pend, "pending_progress": prog, "wait_days": STOCK_WAIT_DAYS,
                            "consistency_score": conf})
            if conf is not None:
                scores["consistency_score"] = conf
            tags = [phase.lower()]
            text = f"{scope.symbol} is in an {phase} phase" if phase[0] in "AEIOU" else f"{scope.symbol} is in a {phase} phase"
            text += f"; a move to {pend} is pending ({prog} days)." if pend else "; no change is pending."
            if conf is not None:
                limitations_extra.append("The consistency score is not a probability.")
            summary = text
        else:
            if scope.kind is ScopeKind.UNIVERSE:
                members, label = list(snap.rows.values()), f"all {len(snap.rows):,} stocks in the snapshot"
            elif scope.kind is ScopeKind.NIFTY50:
                members, found = self._nifty_rows(snap)
                total = len(nifty50_members(self._coverage))
                if not total:
                    return not_connected(sl, "Nifty 50 membership list not found (config/coverage.yaml)", CYCLE_LIMITATIONS)
                label = f"{found} of {total} Nifty 50 members found in the snapshot"
                payload["members_found"], payload["members_total"] = found, total
                if found < total:
                    warns.append(f"only {found} of {total} Nifty 50 members are in the snapshot")
            else:  # SECTOR
                want = (scope.sector or "").strip().lower()
                members = [r for r in snap.rows.values() if (r.get("sector") or "").lower() == want]
                if not members:
                    return not_connected(sl, f"sector '{scope.sector}' is not in the market cycle snapshot", CYCLE_LIMITATIONS)
                label = f"{len(members)} {members[0].get('sector')} stocks"
                payload["sector"] = members[0].get("sector")
            if not members:
                return not_connected(sl, "no members of this scope found in the market cycle snapshot", CYCLE_LIMITATIONS)
            counts = _mix(members)
            n = len(members)
            building = sum(1 for r in members if _pending(r)[0])
            payload.update({"phase_counts": counts, "n_stocks": n, "stocks_with_change_pending": building})
            for k, v in counts.items():
                scores[f"share_{k.lower()}"] = round(v / n, 4)
            scores["share_change_building"] = round(building / n, 4)
            top = max(counts.items(), key=lambda kv: kv[1])[0]
            tags = [top.lower()]
            summary = f"Market Cycle phase mix across {label}: {_mix_text(counts)}."
            if scope.kind is not ScopeKind.STOCK and index and index.get("index_phase"):
                summary += f" Nifty 50 index phase: {index['index_phase']}."
        warns_all = warns
        return _envelope(
            sl, "market_cycle_snapshot", snap.snapshot_date, summary, scores=scores, payload=payload,
            tags=tags, limitations=[*CYCLE_LIMITATIONS, *limitations_extra], warnings=warns_all,
        )

    @staticmethod
    def _index_state(path: Path, as_of: date, warns: list[str]) -> dict[str, Any] | None:
        if not path.is_file():
            warns.append("index_state.json not found; Nifty 50 index phase unavailable")
            return None
        try:
            st = json.loads(path.read_text(encoding="utf-8"))
            confirmed = str(st.get("confirmed_phase") or "").upper()
            if confirmed not in VALID_PHASES:
                raise ValueError("no valid confirmed_phase")
        except Exception as exc:  # noqa: BLE001
            warns.append(f"index_state.json unreadable ({exc}); Nifty 50 index phase unavailable")
            return None
        idx_date = _parse_date(st.get("as_of_date"))
        if idx_date is not None and idx_date > as_of:
            warns.append("index state is newer than the run date; Nifty 50 index phase omitted")
            return None
        out: dict[str, Any] = {"index_phase": _title(confirmed),
                               "index_as_of": idx_date.isoformat() if idx_date else None}
        cand = str(st.get("candidate_phase") or "").upper()
        count = st.get("candidate_count")
        if cand in VALID_PHASES and cand != confirmed and isinstance(count, int) and count > 0:
            out["index_pending_phase"] = _title(cand)
            out["index_pending_progress"] = f"{count}/{INDEX_WAIT_DAYS}"
        return out

    def _nifty_rows(self, snap: CycleSnapshot) -> tuple[list[dict[str, str]], int]:
        rows = []
        for sym, aliases in nifty50_members(self._coverage):
            for s in (sym, *aliases):
                if s in snap.rows:
                    rows.append(snap.rows[s])
                    break
        return rows, len(rows)


# ========================================================================== BREADTH
class BuiltinBreadth:
    """Share above the 200-day average and advance/decline, from the price panel.

    ``panel_loader(as_of) -> PricePanel`` is injectable (tests); by default it is the
    impact loader's ``load_panel`` with the configured directories.
    """

    MIN_HISTORY = 200

    def __init__(
        self,
        panel_loader: Callable[[date], Any] | None = None,
        panel_dir: Path | str | None = None,
        archive_dir: Path | str | None = None,
        coverage_file: Path | str | None = None,
        min_stocks: int = 5,
    ) -> None:
        self._loader = panel_loader
        self._panel_dir, self._archive_dir = panel_dir, archive_dir
        self._coverage = coverage_file
        self.min_stocks = min_stocks

    def _load(self, as_of: date) -> Any:
        if self._loader is not None:
            return self._loader(as_of)
        from mirofish.impact.loader import load_panel

        return load_panel(as_of=as_of, archive=self._archive_dir, panel_dir=self._panel_dir)

    def get(self, scope: Scope, as_of: date) -> Envelope:
        sl = ContextSlice.BREADTH
        lim = [
            "Descriptive participation reading; not a forecast.",
            "Only stocks with local price history that still trade are counted, so delisted names are missing.",
        ]
        try:
            panel = self._load(as_of)
        except Exception as exc:  # noqa: BLE001
            return not_connected(sl, f"price panel could not be loaded ({type(exc).__name__}: {exc})", lim)
        if panel is None or panel.empty:
            why = "; ".join(getattr(panel, "notes", []) or []) or "no price history"
            return not_connected(sl, f"price panel unavailable ({why})", lim)
        if len(panel.dates) < self.MIN_HISTORY + 1:
            return not_connected(sl, f"only {len(panel.dates)} sessions of price history; 200 are needed", lim)

        idx, basis, notes = self._members(panel, scope)
        if notes and notes[0].startswith("!"):
            return not_connected(sl, notes[0][1:], lim)
        close = panel.close
        last, prev = close[-1, idx], close[-2, idx]
        window = close[-self.MIN_HISTORY:, idx]
        enough = np.isfinite(window).sum(axis=0) >= self.MIN_HISTORY - 10
        ok = enough & np.isfinite(last)
        n = int(ok.sum())
        if n < self.min_stocks:
            return not_connected(sl, f"only {n} stocks in scope have 200 sessions of prices at {panel.dates[-1]}; "
                                     f"at least {self.min_stocks} are needed", lim)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            sma = np.nanmean(window, axis=0)
        above = int((last[ok] > sma[ok]).sum())
        both = ok & np.isfinite(prev)
        adv = int((last[both] > prev[both]).sum())
        dec = int((last[both] < prev[both]).sum())
        unch = int(both.sum()) - adv - dec
        share_above = above / n
        end = panel.dates[-1]

        scores: dict[str, float] = {"share_above_200dma": round(share_above, 4)}
        if dec > 0:
            scores["advance_decline_ratio"] = round(adv / dec, 3)
        if both.sum():
            scores["share_advancing"] = round(adv / int(both.sum()), 4)
        payload = {
            "scope_key": scope.key(), "basis": basis, "last_session": end.isoformat(),
            "n_stocks": n, "n_above_200dma": above, "advances": adv, "declines": dec, "unchanged": unch,
        }
        summary = (
            f"{share_above * 100:.0f}% of {n} {basis} stocks closed above their 200-day average on {end}; "
            f"{adv} advanced and {dec} declined that session."
        )
        warns = list(notes)
        if scope.kind is ScopeKind.NIFTY50:
            lim = lim + ["Nifty 50 membership is the current list applied to the run date (not point-in-time)."]
        return _envelope(sl, "price_panel_breadth", end, summary, scores=scores, payload=payload,
                         tags=["breadth"], limitations=lim, warnings=warns)

    def _members(self, panel: Any, scope: Scope) -> tuple[np.ndarray, str, list[str]]:
        syms = panel.symbols
        pos = {s: i for i, s in enumerate(syms)}
        everyone = np.arange(len(syms))
        if scope.kind is ScopeKind.UNIVERSE:
            return everyone, "market-wide", []
        if scope.kind is ScopeKind.NIFTY50:
            members = nifty50_members(self._coverage)
            if not members:
                return everyone, "", ["!Nifty 50 membership list not found (config/coverage.yaml)"]
            idx = []
            for sym, aliases in members:
                for s in (sym, *aliases):
                    if s in pos:
                        idx.append(pos[s])
                        break
            note = [] if len(idx) == len(members) else [f"{len(idx)} of {len(members)} Nifty 50 members have price history"]
            return np.array(idx, dtype=int), "Nifty 50", note
        if scope.kind is ScopeKind.SECTOR:
            want = (scope.sector or "").strip().lower()
            idx = [i for i, s in enumerate(syms) if panel.meta[s].sector.lower() == want]
            if not idx:
                return everyone, "", [f"!no priced stocks found in sector '{scope.sector}'"]
            return np.array(idx, dtype=int), f"{scope.sector}", []
        # STOCK: one stock has no breadth; use its sector peers, else the whole market
        meta = panel.meta.get(scope.symbol or "")
        sector = meta.sector if meta is not None and meta.sector != "Unclassified" else None
        if sector:
            idx = [i for i, s in enumerate(syms) if panel.meta[s].sector == sector]
            return np.array(idx, dtype=int), f"{sector}", [
                f"A single stock has no breadth; showing the {sector} sector it belongs to."]
        return everyone, "market-wide", [
            f"No sector found for {scope.symbol}; a single stock has no breadth, so the whole market is shown."]


# ============================================================================ MACRO
class BuiltinMacro:
    """Honest macro: the RBI repo rate from the hand-kept table, and only while it is current."""

    #: Days after the table's newest decision beyond which it may be missing a decision.
    MAX_TABLE_GAP_DAYS = 120

    def get(self, scope: Scope, as_of: date) -> Envelope:
        from mirofish.providers.rbi import _REPO_HISTORY

        sl = ContextSlice.MACRO
        lim = ["Only the policy repo rate is available locally; inflation, growth, rates and currency are not connected."]
        known = [(d, v) for d, v in _REPO_HISTORY if d <= as_of]
        last_table = _REPO_HISTORY[-1][0]
        if not known:
            return not_connected(sl, f"no repo-rate decision on or before {as_of} in the local table", lim)
        gap = (as_of - last_table).days
        if gap > self.MAX_TABLE_GAP_DAYS:
            return not_connected(
                sl, f"the local repo-rate table ends at {last_table} ({gap} days before {as_of}); "
                    "later policy decisions are not in it, so no rate is shown", lim,
            )
        d, rate = known[-1]
        return _envelope(
            sl, "rbi_repo_static_table", d,
            f"RBI policy repo rate {rate:.2f}% since the {d} decision.",
            scores={"policy_rate_pct": float(rate)},
            payload={"scope_key": scope.key(), "decision_date": d.isoformat()},
            tags=["rates"], limitations=lim,
            warnings=["Rate comes from a hand-maintained table of RBI decisions."],
        )


class _NotAvailable:
    slice: ContextSlice

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def get(self, scope: Scope, as_of: date) -> Envelope:
        return not_connected(self.slice, self._reason)


class BuiltinPriceBand(_NotAvailable):
    slice = ContextSlice.PRICE_BAND

    def __init__(self) -> None:
        super().__init__("no local price-band forecast; it comes from the price-band agent")


class BuiltinForensics(_NotAvailable):
    slice = ContextSlice.FORENSICS

    def __init__(self) -> None:
        super().__init__("no local accounting-forensics screen; it comes from the forensics agent")
