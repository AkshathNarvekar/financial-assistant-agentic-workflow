"""Append-only forward ledger: scenario ranges frozen at issue time, scored later.

One JSON object per line in ``data/ledger/forward_ledger.jsonl`` (git-ignored; set
``MIROFISH_LEDGER_PATH`` to move it). Every entry carries ``prev_hash`` and
``entry_hash`` (sha256 over the canonical entry body), so editing, deleting or
re-ordering any earlier line breaks the chain and ``verify_chain`` reports it.

Two kinds of entry:

  issue       a range (p25 / median / p75) for one subject at one horizon, frozen
              when the run was made. Only runs dated today (live window) whose
              horizon has not yet passed are accepted: a replay of the past is
              hindsight, not a forward record.
  resolution  appended by ``resolve`` once the horizon has passed, holding the
              realised return and whether it fell inside the p25-p75 range.

Horizons are trading sessions after ``as_of``. The earliest resolution date is
computed on a Monday-Friday calendar without exchange holidays, so it can only be
too early by holidays; ``resolve`` also needs the caller's own ``resolved_on`` date
to be on or after it and not in the future.

What this is not: tamper-EVIDENT, not tamper-proof (someone who rewrites the whole
file can recompute every hash; keep a copy of the latest ``entry_hash`` elsewhere
to pin the chain). It records ranges, it does not validate the method.
"""

from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from mirofish.core.manifest import canonical_json, sha256_text

GENESIS = "0" * 64
ENV_PATH = "MIROFISH_LEDGER_PATH"
LEDGER_REL = Path("data") / "ledger" / "forward_ledger.jsonl"

__all__ = [
    "GENESIS", "LedgerError", "default_path", "read_entries", "verify_chain", "issue",
    "resolve", "record_run", "ledger_summary", "earliest_resolution_date",
]


class LedgerError(ValueError):
    """A refused ledger operation (unknown entry, premature resolution, double resolution)."""


# ---------------------------------------------------------------------------
# File access
# ---------------------------------------------------------------------------
def default_path(config: Any = None) -> Path:
    env = os.environ.get(ENV_PATH)
    if env:
        return Path(env)
    if config is not None and hasattr(config, "root"):
        root = Path(config.root)
    else:
        from mirofish.core.config import get_config

        root = Path(get_config().root)
    return root / LEDGER_REL


def read_entries(path: Path | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else default_path()
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def entry_hash_of(entry: dict[str, Any]) -> str:
    return sha256_text(canonical_json({k: v for k, v in entry.items() if k != "entry_hash"}))


def verify_chain(path: Path | None = None) -> tuple[bool, str]:
    """(ok, message). On failure the message names the first bad line (1-based)."""
    p = Path(path) if path else default_path()
    if not p.exists():
        return True, "no ledger yet"
    prev = GENESIS
    with p.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                return False, f"line {n}: not valid JSON"
            if not isinstance(entry, dict):
                return False, f"line {n}: not an object"
            if entry.get("prev_hash") != prev:
                return False, f"line {n}: prev_hash does not match the previous entry"
            if entry.get("entry_hash") != entry_hash_of(entry):
                return False, f"line {n}: entry_hash does not match the content (edited)"
            prev = entry["entry_hash"]
    return True, "chain intact"


def _append(path: Path, body: dict[str, Any]) -> dict[str, Any]:
    """Seal ``body`` onto the end of the chain and write it. Refuses a broken chain."""
    ok, msg = verify_chain(path)
    if not ok:
        raise LedgerError(f"ledger chain is broken ({msg}); refusing to append")
    entries = read_entries(path)
    prev = entries[-1]["entry_hash"] if entries else GENESIS
    entry = {**body, "prev_hash": prev}
    entry["entry_hash"] = entry_hash_of(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(canonical_json(entry) + "\n")
    return entry


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
def earliest_resolution_date(as_of: date, horizon_sessions: int) -> date:
    """as_of plus N weekdays (no holidays): the earliest date N sessions can have passed."""
    return np.busday_offset(np.datetime64(as_of.isoformat()), int(horizon_sessions), roll="forward").astype(object)


def _utc(now: datetime | None) -> datetime:
    return now or datetime.now(timezone.utc)


def _clean_float(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ---------------------------------------------------------------------------
# Issue
# ---------------------------------------------------------------------------
def _issued(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {
        (e["run_id"], e["subject"], int(e["horizon_sessions"])): e
        for e in read_entries(path) if e.get("kind") == "issue"
    }


def issue(
    *, run_id: str, as_of: date, subject: str, measure: str, horizon_sessions: int,
    p25: float, median: float, p75: float, evidence_level: str, event: dict[str, Any] | None = None,
    scope_key: str | None = None, n_events: int | None = None,
    path: Path | None = None, now: datetime | None = None,
) -> dict[str, Any] | None:
    """Freeze one range. Returns the entry, or None if this (run, subject, horizon) exists.

    Raises LedgerError if the range is malformed, ``as_of`` is not today (live window)
    or the horizon has already passed.
    """
    from mirofish.providers import pit

    p = Path(path) if path else default_path()
    issued_at = _utc(now)
    today = issued_at.date()
    vals = [_clean_float(v) for v in (p25, median, p75)]
    if any(v is None for v in vals) or not (vals[0] <= vals[1] <= vals[2]):
        raise LedgerError("range must be finite with p25 <= median <= p75")
    if not pit.is_live_as_of(as_of, pit.DEFAULT_LIVE_WINDOW_DAYS, today):
        raise LedgerError(f"as_of={as_of} is not today (or within the live window): a forward "
                          f"ledger does not take replays of the past")
    due = earliest_resolution_date(as_of, horizon_sessions)
    if due <= today:
        raise LedgerError(f"horizon of {horizon_sessions} sessions from {as_of} has already passed")
    if (run_id, subject, int(horizon_sessions)) in _issued(p):
        return None
    body = {
        "kind": "issue", "run_id": run_id, "as_of": as_of.isoformat(), "event": event,
        "scope_key": scope_key, "subject": subject, "measure": measure,
        "horizon_sessions": int(horizon_sessions), "earliest_resolution": due.isoformat(),
        "p25": vals[0], "median": vals[1], "p75": vals[2],
        "n_events": n_events, "evidence_level": evidence_level,
        "issued_at": issued_at.isoformat(),
    }
    return _append(p, body)


# ---------------------------------------------------------------------------
# Resolve
# ---------------------------------------------------------------------------
def resolve(
    entry: dict[str, Any], realised_return: float, *, resolved_on: date | None = None,
    path: Path | None = None, now: datetime | None = None,
) -> dict[str, Any]:
    """Append the realised outcome for an issued entry, after its horizon has passed.

    ``realised_return`` is in the same units as the range (percent). Raises LedgerError
    if the entry is not an issue in this ledger, was already resolved, the realised
    value is not finite, or the horizon has not passed on ``resolved_on`` (default today).
    """
    p = Path(path) if path else default_path()
    today = _utc(now).date()
    when = resolved_on or today
    if when > today:
        raise LedgerError("resolved_on cannot be in the future")
    real = _clean_float(realised_return)
    if real is None:
        raise LedgerError("realised_return must be a finite number")
    entries = read_entries(p)
    stored = next((e for e in entries if e.get("entry_hash") == entry.get("entry_hash")
                   and e.get("kind") == "issue"), None)
    if stored is None:
        raise LedgerError("entry is not an issue entry of this ledger")
    if any(e.get("kind") == "resolution" and e.get("issue_hash") == stored["entry_hash"] for e in entries):
        raise LedgerError("entry was already resolved")
    if when < date.fromisoformat(stored["earliest_resolution"]):
        raise LedgerError(f"horizon has not passed: earliest resolution is {stored['earliest_resolution']}")
    body = {
        "kind": "resolution", "issue_hash": stored["entry_hash"], "run_id": stored["run_id"],
        "subject": stored["subject"], "horizon_sessions": stored["horizon_sessions"],
        "realised_return": real, "resolved_on": when.isoformat(),
        "within_p25_p75": bool(stored["p25"] <= real <= stored["p75"]),
        "side": "below" if real < stored["p25"] else "above" if real > stored["p75"] else "inside",
        "recorded_at": _utc(now).isoformat(),
    }
    return _append(p, body)


# ---------------------------------------------------------------------------
# Recording a run
# ---------------------------------------------------------------------------
def _subjects(ei: Any, scope_key: str | None, only: set[str] | None):
    """Yield (subject, measure, rel-or-market dict by horizon key, n) from an event_impact output."""
    for hk, h in sorted(ei.market.items(), key=lambda kv: int(kv[0])):
        yield "market:NIFTY", "nifty_return_pct", hk, h, h.n
    for s in ei.sectors:
        for hk, h in sorted(s.rel.items(), key=lambda kv: int(kv[0])):
            yield f"sector:{s.sector}", "relative_to_nifty_pct", hk, h, h.n_events
    want = None
    if scope_key:
        want = scope_key.split(":")[-1].strip().upper()
    for st in ei.stocks:
        if want and st.symbol.upper() == want:
            for hk, h in sorted(st.rel.items(), key=lambda kv: int(kv[0])):
                yield f"stock:{st.symbol}", "relative_to_nifty_pct", hk, h, h.n_events


def record_run(
    ctx: Any, path: Path | None = None, subjects: set[str] | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Freeze the run's event-impact ranges (market, each sector, the scoped stock if any).

    Returns the entries written (empty if there is nothing to record or they exist).
    Skips runs without a usable ``event_impact`` (no event, NONE evidence, MISSING or
    SYNTHETIC quality), replays dated before the live window, and horizons that have
    already passed. ``subjects`` optionally limits to those subject names.
    """
    from mirofish.contracts.base import DataQuality
    from mirofish.contracts.impact import EventImpactOutput

    ei = ctx.optional("event_impact", EventImpactOutput)
    if ei is None or ei.evidence_level == "NONE":
        return []
    if ei.quality in (DataQuality.MISSING, DataQuality.SYNTHETIC):
        return []
    event = ctx.event.model_dump(mode="json") if getattr(ctx, "event", None) else None
    scope_key = getattr(ctx, "scope_key", None)
    written: list[dict[str, Any]] = []
    for subject, measure, hk, h, n in _subjects(ei, scope_key, subjects):
        if subjects is not None and subject not in subjects:
            continue
        try:
            entry = issue(
                run_id=ctx.run_id, as_of=ctx.as_of, subject=subject, measure=measure,
                horizon_sessions=int(hk), p25=h.p25, median=h.median, p75=h.p75,
                evidence_level=ei.evidence_level, event=event, scope_key=scope_key,
                n_events=n, path=path, now=now,
            )
        except LedgerError:
            continue          # replay or elapsed horizon: not a forward record
        if entry:
            written.append(entry)
    return written


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def ledger_summary(path: Path | None = None) -> dict[str, Any]:
    """Counts, and coverage of the p25-p75 range once resolutions exist.

    Coverage is the share of resolved entries whose realised value fell inside the
    stated range; a well-calibrated interquartile range would cover about 0.5.
    ``coverage_p25_p75`` is None until at least one entry is resolved.
    """
    p = Path(path) if path else default_path()
    ok, msg = verify_chain(p)
    entries = read_entries(p) if ok or p.exists() else []
    issues = [e for e in entries if e.get("kind") == "issue"]
    res = [e for e in entries if e.get("kind") == "resolution"]
    resolved_hashes = {e.get("issue_hash") for e in res}
    unresolved = [e for e in issues if e.get("entry_hash") not in resolved_hashes]
    coverage = (sum(1 for e in res if e.get("within_p25_p75")) / len(res)) if res else None
    return {
        "issued": len(issues),
        "resolved": len(res),
        "unresolved": len(unresolved),
        "coverage_p25_p75": None if coverage is None else round(coverage, 4),
        "expected_coverage_if_calibrated": 0.5,
        "chain_ok": ok,
        "chain_message": msg,
    }
