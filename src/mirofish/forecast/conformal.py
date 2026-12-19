"""Conformal adjustment of the fan's quantiles from past, already-resolved forecasts (plan: docs/conformal_plan.md).

Asymmetric conformalised quantile regression on the five fan quantiles. Point in time: a past forecast is used only if its target
session is on or before the date being adjusted.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

QLEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
WINDOW = 60
MIN_N = 30


def _rank_quantile(scores: np.ndarray, level: float) -> float:
    """Finite-sample conformal quantile: the ceil((n+1) * level)-th smallest score (the largest when that exceeds n)."""
    n = len(scores)
    k = min(n, max(1, math.ceil((n + 1) * level)))
    return float(np.sort(scores)[k - 1])


def adjust(q_new: np.ndarray, hist_q: np.ndarray, hist_y: np.ndarray, window: int = WINDOW, min_n: int = MIN_N) -> tuple[np.ndarray, bool]:
    """Adjusted five quantiles for a new forecast, and whether an adjustment was made. hist_q (n, 5) and hist_y (n,) are the most recent
    resolved forecasts, oldest first."""
    if len(hist_y) < min_n:
        return np.asarray(q_new, dtype=float).copy(), False
    q, y = np.asarray(hist_q[-window:], dtype=float), np.asarray(hist_y[-window:], dtype=float)
    out = np.asarray(q_new, dtype=float).copy()
    for lo, hi, a in ((0, 4, 0.05), (1, 3, 0.25)):
        out[lo] = q_new[lo] - _rank_quantile(q[:, lo] - y, 1.0 - a)
        out[hi] = q_new[hi] + _rank_quantile(y - q[:, hi], 1.0 - a)
    out[2] = q_new[2] + float(np.median(y - q[:, 2]))
    return np.sort(out), True


def walk_forward(pos: np.ndarray, q: np.ndarray, y: np.ndarray, h: int, window: int = WINDOW, min_n: int = MIN_N) -> tuple[np.ndarray, np.ndarray]:
    """Adjust every forecast using only forecasts resolved by its own date. `pos` are the as-of positions in the session index (increasing),
    `q` (n, 5), `y` (n,). Returns (adjusted quantiles, mask of rows that were adjusted)."""
    n = len(y)
    out, used = q.copy(), np.zeros(n, dtype=bool)
    for j in range(n):
        resolved = np.flatnonzero(pos + h <= pos[j])          # target session on or before this forecast's date
        if len(resolved):
            out[j], used[j] = adjust(q[j], q[resolved], y[resolved], window, min_n)
    return out, used


def record_fans(close, as_ofs, horizons: tuple[int, ...], params, event_fn=None, shift_fn=None) -> dict[int, dict[str, Any]]:
    """Run the unadjusted fan over the dates and keep, per horizon, the session positions, five quantiles and realised returns."""
    from dataclasses import replace

    import pandas as pd

    from mirofish.forecast import simulate as sm

    c = close.astype(float).sort_index()
    dates = c.index
    hmax = max(horizons)
    full = replace(params, keep_paths=params.n_paths)
    out: dict[int, dict[str, list]] = {h: {"pos": [], "date": [], "q": [], "y": []} for h in horizons}
    for as_of in as_ofs:
        as_of = pd.Timestamp(as_of)
        pos = int(dates.searchsorted(as_of, side="right")) - 1
        if pos < params.min_history + 200:
            continue
        try:
            mult, dflt = event_fn(as_of, hmax) if event_fn else (None, 1.0)
            shift = float(shift_fn(as_of)) if shift_fn else 0.0
            fan = sm.simulate_index(c.iloc[: pos + 1], as_of, hmax, full, mult, dflt, shift)
        except sm.InsufficientHistory:
            continue
        for h in horizons:
            if pos + h >= len(c):
                continue
            out[h]["pos"].append(pos), out[h]["date"].append(str(as_of.date()))
            out[h]["q"].append(fan.quantiles[h - 1].tolist()), out[h]["y"].append(float(c.iloc[pos + h] / c.iloc[pos] - 1.0))
    return {h: {"pos": np.array(d["pos"]), "date": d["date"], "q": np.array(d["q"]), "y": np.array(d["y"])} for h, d in out.items()}


def _pinball(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    diff = y[:, None] - q
    p = np.array(QLEVELS)[None, :]
    return np.maximum(p * diff, (p - 1.0) * diff).mean(axis=1)


def evaluate(records: dict[int, dict[str, Any]], split: str = "2023-01-01", window: int = WINDOW, min_n: int = MIN_N) -> dict[str, Any]:
    """Per period and horizon: coverage and pinball of the unadjusted and adjusted fan on the same rows (those that were adjusted)."""
    out: dict[str, Any] = {"window": window, "min_n": min_n, "periods": {}}
    for label, sel in (("all", lambda d: True), (f"before_{split[:4]}", lambda d: d < split), (f"{split[:4]}_onward", lambda d: d >= split)):
        per: dict[str, Any] = {}
        for h, r in records.items():
            if len(r["y"]) == 0:
                continue
            adj, used = walk_forward(r["pos"], r["q"], r["y"], h, window, min_n)
            m = used & np.array([sel(d) for d in r["date"]], dtype=bool)
            if m.sum() < 10:
                continue
            q0, q1, y = r["q"][m], adj[m], r["y"][m]
            cell: dict[str, Any] = {"n": int(m.sum())}
            for name, q in (("raw", q0), ("adjusted", q1)):
                cell[name] = {"coverage_50": round(float(np.mean((y >= q[:, 1]) & (y <= q[:, 3]))), 3), "coverage_90": round(float(np.mean((y >= q[:, 0]) & (y <= q[:, 4]))), 3),
                              "median_above": round(float(np.mean(y > q[:, 2])), 3), "pinball": round(float(_pinball(q, y).mean() * 100), 4)}
            cell["pinball_change_pct"] = round((cell["adjusted"]["pinball"] / cell["raw"]["pinball"] - 1.0) * 100, 2)
            per[str(h)] = cell
        out["periods"][label] = per
    return out
