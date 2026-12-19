"""Calibration of the simulated fans against what happened (walk-forward, index level).

For each past date, simulate using only data up to that date, then see where the realized cumulative return fell.
A calibrated fan has a realized value inside its 25-75 band about 50% of the time and inside its 5-95 band about 90% of
the time, with PIT values (the share of simulated paths below the realized outcome) spread evenly over 0..1.

Compared with two plain baselines so the fan has to earn its complexity:
  * normal   : zero-mean bell curve with the trailing 63-day volatility
  * history  : the empirical distribution of the last 1000 sessions' h-day returns
Skill is 1 - (pinball loss of the fan) / (pinball loss of the baseline); positive means better.

Consecutive dates have overlapping windows, so effective sample sizes are smaller than n and the intervals reported are too narrow.
"""

from __future__ import annotations

import math
from dataclasses import replace
from statistics import NormalDist
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from mirofish.forecast import simulate as sm

HORIZONS = (1, 5, 21, 63)


def pinball(qs: tuple[float, ...], qvals: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean quantile loss per observation: qvals (n, len(qs)), y (n,)."""
    diff = y[:, None] - qvals
    q = np.array(qs)[None, :]
    return np.maximum(q * diff, (q - 1.0) * diff).mean(axis=1)


def ks_uniform(pit: np.ndarray) -> float:
    """Largest gap between the PIT values' distribution and the uniform one (0 = perfectly even)."""
    x = np.sort(pit)
    n = len(x)
    if n == 0:
        return math.nan
    grid = np.arange(1, n + 1) / n
    return float(max(np.max(grid - x), np.max(x - (grid - 1.0 / n))))


def _normal_q(sigma_daily: float, h: int, qs: tuple[float, ...]) -> np.ndarray:
    nd = NormalDist()
    return np.array([math.expm1(sigma_daily * math.sqrt(h) * nd.inv_cdf(q)) for q in qs])


def calibrate_index(close: pd.Series, as_ofs: Iterable, horizons: tuple[int, ...] = HORIZONS, params: sm.SimParams = sm.SimParams(),
                    event_fn: Callable[[pd.Timestamp, int], tuple[dict[int, float], float]] | None = None,
                    shift_fn: Callable[[pd.Timestamp], float] | None = None) -> dict[str, Any]:
    """Walk-forward calibration. `event_fn(as_of, horizon)` gives ({session offset: volatility multiplier}, multiplier for the other days)
    known at `as_of` (None: no event widening). When it is given, the fan without events is scored too, so the benefit is visible."""
    c = close.astype(float).sort_index()
    dates = c.index
    hmax = max(horizons)
    full = replace(params, keep_paths=params.n_paths)
    qs = sm.QUANTILES
    rec: dict[str, dict[int, dict[str, list]]] = {}

    def add(name: str, h: int, qv: np.ndarray, y: float, pit: float | None) -> None:
        d = rec.setdefault(name, {}).setdefault(h, {"q": [], "y": [], "pit": []})
        d["q"].append(qv), d["y"].append(y)
        if pit is not None:
            d["pit"].append(pit)

    n_used = 0
    for as_of in as_ofs:
        as_of = pd.Timestamp(as_of)
        pos = int(dates.searchsorted(as_of, side="right")) - 1
        if pos < params.min_history + 200:
            continue
        past = c.iloc[: pos + 1]
        try:
            mult, dflt = event_fn(as_of, hmax) if event_fn else (None, 1.0)
            shift = float(shift_fn(as_of)) if shift_fn else 0.0
            fans = {"fan": sm.simulate_index(past, as_of, hmax, full, mult, dflt, shift)}
            if shift_fn:
                fans["fan_no_shift"] = sm.simulate_index(past, as_of, hmax, full, mult, dflt)
            if event_fn:
                fans["fan_no_events"] = sm.simulate_index(past, as_of, hmax, full, None, 1.0, shift)
        except sm.InsufficientHistory:
            continue
        lr = np.log(past).diff().dropna().to_numpy()
        vol63 = float(np.std(lr[-63:]))
        hist_close = past.iloc[-1001:].to_numpy()
        n_used += 1
        for h in horizons:
            if pos + h >= len(c):
                continue
            y = float(c.iloc[pos + h] / c.iloc[pos] - 1.0)
            for name, res in fans.items():
                add(name, h, res.quantiles[h - 1], y, float(np.mean(res.sample_paths[:, h - 1] <= y)))
            add("normal", h, _normal_q(vol63, h, qs), y, None)
            if len(hist_close) > h + 50:
                hr = hist_close[h:] / hist_close[:-h] - 1.0
                add("history", h, np.quantile(hr, qs), y, None)

    out: dict[str, Any] = {"n_dates": n_used, "horizons": {}}
    for h in horizons:
        row: dict[str, Any] = {}
        base = {name: pinball(qs, np.array(rec[name][h]["q"]), np.array(rec[name][h]["y"])) for name in rec if h in rec[name] and rec[name][h]["y"]}
        for name in ("fan", "fan_no_events", "fan_no_shift"):
            if name not in rec or h not in rec[name] or not rec[name][h]["y"]:
                continue
            d = rec[name][h]
            q, y, pit = np.array(d["q"]), np.array(d["y"]), np.array(d["pit"])
            row[name] = {
                "n": int(len(y)),
                "coverage_50": round(float(np.mean((y >= q[:, 1]) & (y <= q[:, 3]))), 3),
                "coverage_90": round(float(np.mean((y >= q[:, 0]) & (y <= q[:, 4]))), 3),
                "below_p05": round(float(np.mean(y < q[:, 0])), 3), "above_p95": round(float(np.mean(y > q[:, 4])), 3),
                "median_above": round(float(np.mean(y > q[:, 2])), 3), "sign_hit": round(float(np.mean((q[:, 2] > 0) == (y > 0))), 3),
                "always_up_hit": round(float(np.mean(y > 0)), 3),
                "pit_ks": round(ks_uniform(pit), 3), "pit_mean": round(float(pit.mean()), 3),
                "pinball": round(float(base[name].mean() * 100), 4),
            }
            for b in ("normal", "history"):
                if b in base and len(base[b]) == len(base[name]):
                    row[name][f"skill_vs_{b}"] = round(1.0 - float(base[name].mean() / base[b].mean()), 4)
        if "fan" in row and "fan_no_events" in row:
            row["event_widening_gain"] = round(1.0 - row["fan"]["pinball"] / row["fan_no_events"]["pinball"], 4)
        if "fan" in row and "fan_no_shift" in row:
            row["overnight_gain"] = round(1.0 - row["fan"]["pinball"] / row["fan_no_shift"]["pinball"], 4)
        if row:
            out["horizons"][h] = row
    out["caveat"] = ("Overlapping windows: effective sample sizes are smaller than n and the intervals are too narrow. "
                     "Coverage near 0.50 / 0.90 and PIT KS near 0 mean a calibrated fan; skill above 0 means better than the baseline.")
    return out
