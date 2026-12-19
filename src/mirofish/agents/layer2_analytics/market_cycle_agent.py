"""[19] Market Cycle Agent - phase of the Nifty 50 and of the NSE universe.

Consumes the daily snapshot published by the Market Cycle project
(`data/universe_cycle/`). The phase is a DESCRIPTION of trend and momentum
state, not a predictor: in that project's testing it did not separate winners
from losers, and Confidence / Chance of change did not predict anything. It is
therefore context evidence, and every output carries those caveats.

Point-in-time: the snapshot is only valid for `as_of >= snapshot date`. For an
earlier as_of the agent returns MISSING rather than leak present data into a
past date. A missing or damaged data directory never raises.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.market_cycle import (
    MarketCycleOutput,
    SectorCycleSummary,
    SymbolCycleRow,
)
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register

ENV_DATA_DIR = "MARKET_CYCLE_DATA_DIR"
VALID_PHASES = ("ACCUMULATION", "EXPANSION", "DISTRIBUTION", "CONTRACTION")
STOCK_WAIT_DAYS = 14
INDEX_WAIT_DAYS = 15
STALE_AFTER_DAYS = 7

LIMITATIONS: tuple[str, ...] = (
    "The phase describes a trend/momentum state; it is not a forecast. In testing "
    "on 336 stocks the return gap between up and down phases was zero within noise, "
    "and plain 12-month momentum separated winners from losers better.",
    "Confidence is a consistency score, not a probability; in testing it did not "
    "predict whether a phase would hold.",
    "Chance of change is descriptive; as a predictor of phase flips its AUC was 0.53 "
    "(0.5 is a coin toss).",
    f"A new phase is reported only after {STOCK_WAIT_DAYS} consecutive daily readings "
    f"(stocks) or {INDEX_WAIT_DAYS} (Nifty 50). A pending change (n/{STOCK_WAIT_DAYS}) "
    "is the dependable early sign of a reported change.",
    "Evidence base: surviving stocks only, price signals only; the valuation vote uses "
    "a fixed 10-year yield and the liquidity vote is off.",
)

_REQUIRED_COLUMNS = ("ticker", "as_of_date", "close", "cycle_phase")


def _title(phase: str | None) -> str | None:
    return phase.strip().capitalize() if phase else None


def _norm_symbol(raw: str) -> str:
    s = str(raw).strip().upper()
    for suffix in (".NS", ".BO"):
        if s.endswith(suffix):
            return s[: -len(suffix)]
    return s


def _parse_date(raw: Any) -> date | None:
    try:
        return date.fromisoformat(str(raw).strip()[:10])
    except (ValueError, TypeError):
        return None


def _to_float(raw: Any) -> float | None:
    try:
        v = float(raw)
    except (ValueError, TypeError):
        return None
    return v if v == v else None  # reject NaN


class _Snapshot:
    """Validated latest.csv rows, one per ticker."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, str]] = {}   # keyed by normalised symbol
        self.skipped = 0
        self.snapshot_date: date | None = None


@register
class MarketCycleAgent(DeterministicAgent):
    name: ClassVar[str] = "market_cycle"
    agent_id: ClassVar[int] = 20
    layer: ClassVar[int] = 2
    description: ClassVar[str] = (
        "Market Cycle phase of the Nifty 50 and NSE universe (descriptive context)"
    )
    output_model: ClassVar[type] = MarketCycleOutput

    # -- entry points --------------------------------------------------------
    async def run(self, ctx: RunContext) -> MarketCycleOutput:
        out = self._blank(ctx)
        out.limitations = list(LIMITATIONS)

        data_dir = self._data_dir()
        csv_path = data_dir / "latest.csv"
        if not csv_path.is_file():
            return self._missing(out, f"market cycle data not found at {data_dir}")

        try:
            snap = self._load_snapshot(csv_path)
        except Exception as exc:  # noqa: BLE001 - damaged file must not crash the run
            return self._missing(out, f"market cycle data unreadable: {exc}")
        out.rows_skipped = snap.skipped
        if snap.skipped:
            out.add_warning(f"{snap.skipped} damaged or duplicate rows in latest.csv were skipped")
        if not snap.rows or snap.snapshot_date is None:
            return self._missing(out, "market cycle snapshot has no usable rows")

        out.as_of_snapshot = snap.snapshot_date
        if snap.snapshot_date > ctx.as_of:
            out.as_of_snapshot = None
            return self._missing(out, "snapshot is newer than as_of")

        age = (ctx.as_of - snap.snapshot_date).days
        if age > STALE_AFTER_DAYS:
            out.add_warning(f"snapshot is {age} days older than as_of; the daily refresh may have failed")
        out.as_of_snapshot = snap.snapshot_date
        out.quality = DataQuality.LOCAL_HISTORY

        self._universe(out, snap)
        self._index(out, data_dir / "index_state.json", ctx.as_of)
        self._lookups(out, snap, ctx)
        self._evidence(out)
        return out

    def degraded_output(self, ctx: RunContext, reason: str) -> MarketCycleOutput:
        out = self._blank(ctx)
        out.quality = DataQuality.MISSING
        out.limitations = list(LIMITATIONS)
        return out

    # -- helpers -------------------------------------------------------------
    def _blank(self, ctx: RunContext) -> MarketCycleOutput:
        return MarketCycleOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            quality=DataQuality.MISSING,
        )

    @staticmethod
    def _missing(out: MarketCycleOutput, warning: str) -> MarketCycleOutput:
        out.quality = DataQuality.MISSING
        out.add_warning(warning)
        return out

    def _data_dir(self) -> Path:
        env = os.environ.get(ENV_DATA_DIR)
        if env:
            return Path(env)
        root = getattr(self.config, "root", None)
        root = Path(root) if root else Path(__file__).resolve().parents[4]
        return (root.parent / "data" / "universe_cycle").resolve()

    def _load_snapshot(self, path: Path) -> _Snapshot:
        snap = _Snapshot()
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            missing = [c for c in _REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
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
                key = _norm_symbol(ticker)
                if key in snap.rows:
                    snap.skipped += 1   # duplicate: keep the last, as the parent project does
                row = {k: (v or "").strip() for k, v in row.items() if k is not None}
                row["_phase"] = phase
                row["_date"] = d.isoformat()
                snap.rows[key] = row
        dates = [date.fromisoformat(r["_date"]) for r in snap.rows.values()]
        snap.snapshot_date = max(dates) if dates else None
        return snap

    @staticmethod
    def _pending(row: dict[str, str]) -> tuple[str | None, str | None]:
        p = (row.get("pending_phase") or "").strip().upper()
        if p not in VALID_PHASES or p == row["_phase"]:
            return None, None
        return _title(p), (row.get("dwell_progress") or "").strip() or None

    def _universe(self, out: MarketCycleOutput, snap: _Snapshot) -> None:
        counts: Counter[str] = Counter(r["_phase"] for r in snap.rows.values())
        out.universe_size = len(snap.rows)
        out.phase_counts = {_title(p): counts.get(p, 0) for p in VALID_PHASES}  # type: ignore[misc]
        building = sum(1 for r in snap.rows.values() if self._pending(r)[0])
        out.share_change_building = round(building / len(snap.rows), 4)

    def _index(self, out: MarketCycleOutput, path: Path, as_of: date) -> None:
        if not path.is_file():
            out.add_warning("index_state.json not found; Nifty 50 phase unavailable")
            return
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            confirmed = str(state.get("confirmed_phase") or "").upper()
            if confirmed not in VALID_PHASES:
                raise ValueError("no valid confirmed_phase")
        except Exception as exc:  # noqa: BLE001
            out.add_warning(f"index_state.json unreadable ({exc}); Nifty 50 phase unavailable")
            return
        idx_date = _parse_date(state.get("as_of_date"))
        if idx_date is not None and idx_date > as_of:
            out.add_warning("index state is newer than as_of; Nifty 50 phase omitted")
            return
        out.index_phase = _title(confirmed)
        cand = str(state.get("candidate_phase") or "").upper()
        count = state.get("candidate_count")
        if cand in VALID_PHASES and cand != confirmed and isinstance(count, int) and count > 0:
            out.index_pending_phase = _title(cand)
            out.index_dwell_progress = f"{count}/{INDEX_WAIT_DAYS}"

    # -- symbol / sector lookup ----------------------------------------------
    @staticmethod
    def _requested(ctx: RunContext) -> tuple[list[str], list[str]]:
        """Symbols and sectors asked for by the run's event, if any."""
        event = getattr(ctx, "event", None)
        if event is None:
            return [], []

        def field(*names: str) -> list[Any]:
            vals: list[Any] = []
            for n in names:
                v = event.get(n) if isinstance(event, dict) else getattr(event, n, None)
                if v is None:
                    continue
                vals.extend([v] if isinstance(v, str) else list(v) if hasattr(v, "__iter__") else [v])
            return vals

        syms: list[str] = []
        for v in field("symbols", "symbol", "tickers", "ticker", "watchlist"):
            s = v if isinstance(v, str) else getattr(v, "symbol", None)
            if isinstance(s, str) and s.strip() and not s.strip().startswith("^"):
                syms.append(s.strip())
        sectors = [v for v in field("sector", "sectors") if isinstance(v, str) and v.strip()]
        seen: set[str] = set()
        uniq = [s for s in syms if not (_norm_symbol(s) in seen or seen.add(_norm_symbol(s)))]
        return uniq, sectors

    def _lookups(self, out: MarketCycleOutput, snap: _Snapshot, ctx: RunContext) -> None:
        symbols, sectors = self._requested(ctx)
        sector_names: dict[str, str] = {}
        for sym in symbols:
            row = snap.rows.get(_norm_symbol(sym))
            if row is None:
                out.symbols.append(SymbolCycleRow(symbol=sym, found=False))
                out.add_warning(f"{sym} is not in the market cycle universe snapshot")
                continue
            pending, progress = self._pending(row)
            sector = row.get("sector") or None
            out.symbols.append(
                SymbolCycleRow(
                    symbol=sym, phase=_title(row["_phase"]), pending_phase=pending,
                    pending_progress=progress,
                    confidence=_to_float(row.get("cycle_confidence")), sector=sector,
                )
            )
            if sector:
                sector_names.setdefault(sector.lower(), sector)
        for s in sectors:
            sector_names.setdefault(s.strip().lower(), s.strip())

        for key, label in sector_names.items():
            members = [r for r in snap.rows.values() if (r.get("sector") or "").lower() == key]
            if not members:
                out.add_warning(f"sector '{label}' is not in the market cycle snapshot")
                continue
            counts = Counter(r["_phase"] for r in members)
            building = sum(1 for r in members if self._pending(r)[0])
            out.sectors.append(
                SectorCycleSummary(
                    sector=members[0].get("sector") or label, stocks=len(members),
                    phase_counts={_title(p): counts.get(p, 0) for p in VALID_PHASES},  # type: ignore[misc]
                    share_change_building=round(building / len(members), 4),
                )
            )

    # -- evidence ------------------------------------------------------------
    def _evidence(self, out: MarketCycleOutput) -> None:
        def add(claim: str, value: float | str | None = None) -> None:
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim=claim, value=value,
                    as_of=out.as_of_snapshot, provenance=out.quality,
                )
            )

        if out.index_phase:
            if out.index_pending_phase:
                add(
                    f"Nifty 50 phase: {out.index_phase}, reading pending "
                    f"{out.index_pending_phase} {out.index_dwell_progress}",
                    out.index_phase,
                )
            else:
                add(f"Nifty 50 phase: {out.index_phase}, no change pending", out.index_phase)

        mix = ", ".join(f"{k} {v}" for k, v in out.phase_counts.items())
        add(f"NSE universe of {out.universe_size} stocks by phase: {mix}", out.universe_size)
        if out.share_change_building is not None:
            add(
                f"{out.share_change_building * 100:.1f}% of stocks have a phase change building "
                f"(waiting for {STOCK_WAIT_DAYS}-day confirmation)",
                f"{out.share_change_building * 100:.1f}%",
            )

        for r in out.symbols:
            if not r.found:
                continue
            text = f"{r.symbol} phase: {r.phase}"
            if r.pending_phase:
                text += f", reading pending {r.pending_phase} {r.pending_progress or ''}".rstrip()
            if r.confidence is not None:
                text += f" (consistency score {r.confidence:.2f}, not a probability)"
            add(text, r.phase)

        for s in out.sectors:
            mix = ", ".join(f"{k} {v}" for k, v in s.phase_counts.items())
            add(f"{s.sector} sector ({s.stocks} stocks) by phase: {mix}", s.stocks)

        add("Phase describes trend and momentum state; it did not predict returns in testing")
