"""Event multipliers: how much larger than an ordinary day a scheduled event day tends to be, learned from similar past situations.

For an upcoming situation the nearest past situations (events/situations.py, outcome windows finished by `as_of`) give the size of the
Nifty's next-day move in units of the volatility expected at the time. Dividing by the same ratio on ordinary days gives a multiplier
for that day's volatility. It is shrunk toward 1 in proportion to how few effective neighbours there are, shrunk further when the
match is weak, and clipped to [0.8, 3].
"""

from __future__ import annotations

import json
import math
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from mirofish.events import situations as sit

ROOT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def expected_abs_move(vol_ann: np.ndarray | float, sessions: int = 1) -> np.ndarray | float:
    """Expected absolute move over `sessions` days for an annualized volatility, if returns were normal."""
    return vol_ann * math.sqrt(sessions / 252.0) * ROOT_2_OVER_PI


class BaseRatio:
    """Average of |return| / expected |return| known up to each date, over all days and over ordinary days (no scheduled event).

    The volatility the simulator starts from is an average over every day, event days included. So an event day's multiplier is
    measured against the all-days average (`at`), and a day with no scheduled event gets the matching factor below 1
    (`ordinary_multiplier`); otherwise the event effect would be counted twice."""

    def __init__(self, close: pd.Series, situation_dates: pd.DatetimeIndex):
        c = close.astype(float).sort_index()
        logret = np.log(c).diff()
        vol = (logret.rolling(63, min_periods=40).std() * math.sqrt(252)).shift(1)
        ratio = (logret.abs() / expected_abs_move(vol)).replace([np.inf, -np.inf], np.nan)
        valid = ratio.notna().to_numpy()
        ordinary = (~c.index.isin(situation_dates)) & valid
        r = ratio.fillna(0.0).to_numpy()
        self.dates = c.index
        self._sum_all, self._n_all = np.cumsum(np.where(valid, r, 0.0)), np.cumsum(valid.astype(int))
        self._sum_ord, self._n_ord = np.cumsum(np.where(ordinary, r, 0.0)), np.cumsum(ordinary.astype(int))

    def _pos(self, as_of) -> int:
        return int(self.dates.searchsorted(pd.Timestamp(as_of), side="right")) - 1

    def at(self, as_of) -> float:
        """Mean ratio over all days up to `as_of` (1.0 until there are 100 days)."""
        i = self._pos(as_of)
        return 1.0 if i < 0 or self._n_all[i] < 100 else float(self._sum_all[i] / self._n_all[i])

    def ordinary_multiplier(self, as_of, lo: float = 0.7) -> float:
        """Volatility factor for a day with no scheduled event: ordinary-day mean ratio over the all-days mean, at most 1."""
        i = self._pos(as_of)
        if i < 0 or self._n_ord[i] < 100 or self._n_all[i] < 100:
            return 1.0
        return float(min(1.0, max(lo, (self._sum_ord[i] / self._n_ord[i]) / (self._sum_all[i] / self._n_all[i]))))


def regime_lookup(close: pd.Series) -> Callable[[object], dict[str, float]]:
    """Function from a date to the regime (63-day volatility, 21-day return, distance from the 200-day average) known at that close."""
    c = close.astype(float).sort_index()
    arr = sit._regime_arrays(c)
    dates = c.index

    def at(as_of) -> dict[str, float]:
        i = dates.searchsorted(pd.Timestamp(as_of), side="right") - 1
        return {k: float(arr[k][i]) if i >= 0 else math.nan for k in sit.REGIME_COLS}

    return at


def event_multiplier(idx: sit.SituationIndex, weights: Mapping[str, float], regime: Mapping[str, float], as_of, base_ratio: float,
                     params: sit.SimilarityParams = sit.SimilarityParams(), k0: float = 10.0, lo: float = 0.8, hi: float = 3.0) -> tuple[float, dict]:
    """Multiplier for the volatility of one event day, and the facts behind it."""
    nb = idx.query(dict(weights), dict(regime), as_of, 1, params=params)
    tab = nb.table
    if len(tab) == 0:
        return 1.0, {"neighbors": 0, "weak": True, "raw": math.nan}
    vol = tab["vol63"].to_numpy(dtype=float)
    r1 = np.abs(tab["ret_1"].to_numpy(dtype=float))
    w = tab["weight"].to_numpy()
    ok = np.isfinite(vol) & (vol > 0) & np.isfinite(r1)
    if not ok.any():
        return 1.0, {"neighbors": len(tab), "weak": True, "raw": math.nan}
    ratio = float(np.sum(w[ok] * r1[ok] / expected_abs_move(vol[ok])) / w[ok].sum())
    raw = ratio / base_ratio if base_ratio > 0 else 1.0
    eff = nb.effective_n
    m = 1.0 + (raw - 1.0) * eff / (eff + k0)
    if nb.weak:
        m = 1.0 + 0.5 * (m - 1.0)
    return float(min(hi, max(lo, m))), {"neighbors": int(len(tab)), "effective_n": round(eff, 1), "weak": bool(nb.weak), "raw": round(raw, 3)}


# Catalogue shocks that nobody could have scheduled in advance (a crash, a short-seller report, a geopolitical event). A Budget or an election is dated ahead.
SCHEDULED_SHOCKS = {"shock_budget", "shock_election"}


def known_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """The scheduled part of a situation's feature weights: calendar releases, Budgets and elections; unscheduled shocks are dropped."""
    return {f: w for f, w in weights.items() if not f.startswith("shock_") or f in SCHEDULED_SHOCKS}


def events_in_horizon(idx: sit.SituationIndex, nifty: pd.Series, as_of, horizon: int, base: BaseRatio,
                      regime_at: Callable[[object], dict[str, float]], params: sit.SimilarityParams = sit.SimilarityParams(),
                      scheduled_only: bool = True) -> dict[int, dict]:
    """{session offset: {"mult": volatility multiplier, "families": ..., facts}} for the situations in the next `horizon` sessions.
    The schedule of releases is public ahead of time, so situations after `as_of` may be used; their outcomes and surprises never are.
    With `scheduled_only` (the default) a situation's unscheduled catalogue shocks are dropped first, because they would not have been
    known at `as_of`; a situation made only of such shocks is skipped."""
    sessions = pd.DatetimeIndex(nifty.index)
    cal, _ = sit._calendar(sessions)
    vals = cal.to_numpy(dtype="datetime64[ns]")
    p0 = int(np.searchsorted(vals, np.datetime64(pd.Timestamp(as_of)), side="right")) - 1
    dpos = np.searchsorted(vals, idx.dates, side="left")
    regime = regime_at(as_of)
    out: dict[int, dict] = {}
    for i in np.flatnonzero((dpos > p0) & (dpos <= p0 + horizon)):
        row = idx.df.iloc[i]
        weights = json.loads(row["feature_weights"])
        families = row["families"]
        if scheduled_only:
            weights = known_weights(weights)
            families = "|".join(f for f in families.split("|") if f in weights)
            if not weights or not families:
                continue
        # an event day is never modelled as quieter than an ordinary day (the floor is the ordinary-day factor, not a fixed 0.8)
        m, facts = event_multiplier(idx, weights, regime, as_of, base.at(as_of), params, lo=max(0.8, base.ordinary_multiplier(as_of)))
        out[int(dpos[i] - p0)] = {"mult": m, "families": families, **facts}
    return out
