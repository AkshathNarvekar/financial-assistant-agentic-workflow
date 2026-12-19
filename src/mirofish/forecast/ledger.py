"""Forward ledger of the forecast fans (rules: docs/forward_ledger.md, written before the first stamp).

Append-only JSON lines with a hash chain. Stamp today's fans, later score them against what happened. Scores are derived, never stored in the ledger.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from mirofish.core.manifest import canonical_json, sha256_text
from mirofish.forecast import baselines as bl

GENESIS = "0" * 64
HORIZONS = (1, 5, 21, 63)
QCOLS = ("p05", "p25", "p50", "p75", "p95")
QLEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
MIN_CELL = 30                       # resolved forecasts before a cell shows numbers (docs/forward_ledger.md rule 5)
_IDX = [bl.QS19.index(q) for q in QLEVELS]


class LedgerError(ValueError):
    """A refused ledger operation."""


def ledger_path(root: Path) -> Path:
    return Path(root) / "data" / "ledger" / "forecast_ledger.jsonl"


def read(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _body_hash(entry: Mapping[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_hash"}
    return sha256_text(canonical_json(body))


def verify(entries: list[dict[str, Any]]) -> tuple[bool, str]:
    """(ok, message). Every line's hash must match its body and its prev_hash the line before."""
    prev = GENESIS
    for i, e in enumerate(entries):
        if e.get("prev_hash") != prev:
            return False, f"line {i + 1}: previous hash does not match (a line was changed, removed or reordered)"
        if _body_hash(e) != e.get("entry_hash"):
            return False, f"line {i + 1}: content does not match its hash"
        prev = e["entry_hash"]
    return True, f"{len(entries)} entries, chain intact"


def head_hash(entries: list[dict[str, Any]]) -> str:
    return entries[-1]["entry_hash"] if entries else GENESIS


# ---------------------------------------------------------------------------
# stamping
# ---------------------------------------------------------------------------

def _five(q: np.ndarray) -> list[float]:
    return [round(float(q[i]), 6) for i in _IDX]


def baseline_quantiles(series: pd.Series, as_of: pd.Timestamp, horizons: tuple[int, ...], vix_level: float | None, is_index: bool) -> dict[int, dict[str, list[float]]]:
    """Baselines from data up to `as_of` only, as five quantiles per horizon."""
    r = np.log(series[series.index <= as_of].astype(float)).diff().dropna().to_numpy()
    out: dict[int, dict[str, list[float]]] = {}
    for h in horizons:
        d = {"normal63": _five(bl.normal63(r, h))}
        if is_index:
            d["ewma_normal"] = _five(bl.ewma_normal(r, h))
            if vix_level is not None:
                d["india_vix"] = _five(bl.india_vix_normal(vix_level, h))
        out[h] = d
    return out


def make_entries(pack: Mapping[str, Any], prices: Callable[[str], pd.Series | None], vix: pd.Series | None, as_of: pd.Timestamp,
                 keys: list[str] | None = None, model: Mapping[str, Any] | None = None, now: datetime | None = None) -> list[dict[str, Any]]:
    """Unchained entries (no hashes yet) for the pack's subjects. `prices(key)` returns that subject's close series."""
    subjects, fans = pack["subjects"], pack["fans"]
    sel = subjects if keys is None else subjects[subjects["key"].isin(keys)]
    issued = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: list[dict[str, Any]] = []
    vlevel = None
    if vix is not None:
        v = vix[vix.index <= as_of]
        if len(v) and (as_of - v.index[-1]).days <= 5:
            vlevel = float(v.iloc[-1])
    f_idx = fans.set_index(["key", "session"])
    for _, s in sel.iterrows():
        series = prices(str(s["key"]))
        if series is None or series.empty:
            continue
        max_h = int(s.get("max_session", 63))
        hs = tuple(h for h in HORIZONS if h <= max_h)
        horizons: dict[str, Any] = {}
        base = baseline_quantiles(series, as_of, hs, vlevel, s["kind"] == "index")
        for h in hs:
            try:
                row = f_idx.loc[(s["key"], h)]
            except KeyError:
                continue
            horizons[str(h)] = {"q": [round(float(row[c]), 6) for c in QCOLS], "base": base[h]}
        if not horizons:
            continue
        out.append({"id": f"{as_of.date()}|{s['key']}", "as_of": str(as_of.date()), "issued_utc": issued, "key": str(s["key"]), "kind": str(s["kind"]),
                    "last_close": round(float(s["last_close"]), 4), "horizons": horizons, "model": dict(model or {})})
    return out


def append(path: Path, new: list[dict[str, Any]], latest_session: pd.Timestamp) -> dict[str, Any]:
    """Chain and append entries. Rules: the as-of date must be the latest price session (forward only) and each id may appear once."""
    path = Path(path)
    existing = read(path)
    ok, msg = verify(existing)
    if not ok:
        raise LedgerError(f"existing ledger is broken: {msg}")
    seen = {e["id"] for e in existing}
    prev, added, skipped = head_hash(existing), 0, 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for e in new:
            if pd.Timestamp(e["as_of"]) != pd.Timestamp(latest_session).normalize():
                raise LedgerError(f"{e['id']}: as-of {e['as_of']} is not the latest session ({pd.Timestamp(latest_session).date()}); the ledger is forward only")
            if e["id"] in seen:
                skipped += 1
                continue
            e = {**e, "prev_hash": prev}
            e["entry_hash"] = _body_hash(e)
            fh.write(canonical_json(e) + "\n")
            prev = e["entry_hash"]
            seen.add(e["id"])
            added += 1
    return {"added": added, "skipped_existing": skipped, "head": prev}


# ---------------------------------------------------------------------------
# scoring (derived, never stored in the ledger)
# ---------------------------------------------------------------------------

def _pinball(q: list[float], y: float) -> float:
    return float(np.mean([max(p * (y - v), (p - 1.0) * (y - v)) for p, v in zip(QLEVELS, q)]))


def score(entries: list[dict[str, Any]], prices: Callable[[str], pd.Series | None]) -> pd.DataFrame:
    """One row per (entry, horizon) whose h-th session after the as-of date exists in the prices."""
    rows: list[dict[str, Any]] = []
    cache: dict[str, pd.Series | None] = {}
    for e in entries:
        if e["key"] not in cache:
            cache[e["key"]] = prices(e["key"])
        s = cache[e["key"]]
        if s is None or s.empty:
            continue
        s = s.sort_index()
        as_of = pd.Timestamp(e["as_of"])
        pos = int(s.index.searchsorted(as_of, side="right")) - 1
        if pos < 0 or s.index[pos] != as_of:
            continue
        for hs, blk in e["horizons"].items():
            h = int(hs)
            if pos + h >= len(s):
                continue
            y = float(s.iloc[pos + h] / s.iloc[pos] - 1.0)
            q = blk["q"]
            row = {"id": e["id"], "as_of": e["as_of"], "key": e["key"], "kind": e["kind"], "h": h, "target_date": str(s.index[pos + h].date()), "realised": round(y, 6),
                   "in50": bool(q[1] <= y <= q[3]), "in90": bool(q[0] <= y <= q[4]), "below_median": bool(y < q[2]), "pinball": _pinball(q, y)}
            for name, bq in blk.get("base", {}).items():
                row[f"pinball_{name}"] = _pinball(bq, y)
            rows.append(row)
    return pd.DataFrame(rows)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - w, c + w


def summarise(entries: list[dict[str, Any]], scores: pd.DataFrame, latest_session: pd.Timestamp | None = None) -> dict[str, Any]:
    """Counts, first-result dates and, for cells with at least MIN_CELL resolved forecasts, coverage and skill."""
    out: dict[str, Any] = {"min_cell": MIN_CELL, "entries": len(entries), "stamps": sorted({e["as_of"] for e in entries}),
                           "first_stamp": min((e["as_of"] for e in entries), default=None), "head": head_hash(entries), "cells": {}}
    out["verified"] = verify(entries)[0]
    out["timeline"] = {}
    if scores.empty:
        out["resolved"] = 0
        return out
    out["resolved"] = int(len(scores))
    for (kind, h), g in scores.groupby(["kind", "h"]):
        n = len(g)
        cell: dict[str, Any] = {"n": int(n), "ready": bool(n >= MIN_CELL)}
        if n >= MIN_CELL:
            k50, k90 = int(g["in50"].sum()), int(g["in90"].sum())
            cell.update({"coverage_50": round(k50 / n, 3), "coverage_50_ci": [round(x, 3) for x in _wilson(k50, n)],
                         "coverage_90": round(k90 / n, 3), "coverage_90_ci": [round(x, 3) for x in _wilson(k90, n)],
                         "pinball": round(float(g["pinball"].mean()), 6)})
            for c in [c for c in g.columns if c.startswith("pinball_")]:
                b = g[c].dropna()
                if len(b) == n and float(b.mean()) > 0:
                    cell[f"skill_vs_{c[len('pinball_'):]}"] = round(1.0 - float(g["pinball"].mean() / b.mean()), 4)
        out["cells"][f"{kind}|{h}"] = cell
    for h in HORIZONS:
        t = timeline(scores, "index", h)
        if len(t):
            out["timeline"][f"index|{h}"] = [{"target_date": r.target_date, "n": int(r.n), "inside_50": round(float(r.inside_50), 3), "inside_90": round(float(r.inside_90), 3)}
                                              for r in t.itertuples()]
    return out


def timeline(scores: pd.DataFrame, kind: str = "index", h: int = 1) -> pd.DataFrame:
    """Running share inside the 50% and 90% bands, in order of target date, for one kind and horizon."""
    g = scores[(scores["kind"] == kind) & (scores["h"] == h)].sort_values("target_date")
    if g.empty:
        return pd.DataFrame(columns=["target_date", "n", "inside_50", "inside_90"])
    n = np.arange(1, len(g) + 1)
    return pd.DataFrame({"target_date": g["target_date"].to_numpy(), "n": n, "inside_50": np.cumsum(g["in50"].to_numpy()) / n, "inside_90": np.cumsum(g["in90"].to_numpy()) / n})
