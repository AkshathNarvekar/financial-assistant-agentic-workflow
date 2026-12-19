"""How much bigger was the Nifty's move on the session that reacts to an event? Per family and per group, with an honest interval.

Method (the same as situations.event_day_effect): each session's absolute move is divided by the trailing 63-day volatility and then by the average of its
weekday, so calm and turbulent stretches compare fairly and a release that always falls on a Monday is not credited with the Monday effect. A family's
effect is the average of that measure on the sessions where the family reacts, divided by its average on all other sessions. 1.00 means a normal day.
The interval is a bootstrap of both groups. About 60 families are tested, so a few will look distinct by chance; the table says whether the interval
excludes 1 and leaves the reading to the user.

Descriptive only: it says how big the day's move was, never which way.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

from mirofish.forecast import families_meta as fm


def _normalised_moves(nifty: pd.Series) -> pd.Series:
    daily = nifty.astype(float).sort_index().pct_change()
    vol = daily.rolling(63, min_periods=40).std().shift(1)
    norm = (daily.abs() / vol).replace([np.inf, -np.inf], np.nan).dropna()
    return norm / norm.groupby(norm.index.dayofweek).transform("mean")


def _ratio(on: np.ndarray, off: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float, float]:
    """(ratio, ci_low, ci_high, t) of the mean of `on` over the mean of `off`."""
    if len(on) < 5 or len(off) < 5 or off.mean() <= 0:
        return math.nan, math.nan, math.nan, math.nan
    ratio = float(on.mean() / off.mean())
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = rng.choice(on, len(on)).mean() / rng.choice(off, len(off)).mean()
    lo, hi = np.quantile(boots, [0.025, 0.975])
    se = math.sqrt(on.var(ddof=1) / len(on) + off.var(ddof=1) / len(off))
    return ratio, float(lo), float(hi), float((on.mean() - off.mean()) / se) if se > 0 else math.nan


def family_effects(situations: pd.DataFrame, nifty: pd.Series, min_n: int = 8, n_boot: int = 600, seed: int = 11,
                   families: Iterable[str] | None = None) -> pd.DataFrame:
    """One row per family and per group pool: n sessions, same-day and next-day ratios with intervals, t, and whether the interval excludes 1."""
    m = _normalised_moves(nifty)
    past = situations[~situations["future"].astype(bool)]
    day_sets: dict[str, set[pd.Timestamp]] = {}
    for d, fams in zip(pd.to_datetime(past["date"]), past["families"]):
        for f in fams.split("|"):
            if f:
                day_sets.setdefault(f, set()).add(d)
    groups: dict[str, set[pd.Timestamp]] = {}
    for f, days in day_sets.items():
        groups.setdefault("group:" + fm.info(f)["group"], set()).update(days)
    rng = np.random.default_rng(seed)
    idx = m.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    rows = []
    wanted = set(families) if families is not None else None
    for key, days in {**day_sets, **groups}.items():
        if wanted is not None and key not in wanted and not key.startswith("group:"):
            continue
        on_idx = idx[idx.isin(days)]
        if len(on_idx) < min_n:
            continue
        on, off = m[on_idx].to_numpy(), m[~idx.isin(days)].to_numpy()
        ratio, lo, hi, t = _ratio(on, off, n_boot, rng)
        nxt = pos[on_idx].to_numpy() + 1
        nxt = nxt[nxt < len(idx)]
        next_on = m.iloc[nxt].to_numpy()
        next_off = m[~idx.isin(idx[nxt])].to_numpy()
        n_ratio, n_lo, n_hi, _ = _ratio(next_on, next_off, n_boot, rng)
        is_group = key.startswith("group:")
        info = fm.info(key) if not is_group else {"label": fm.table()["groups"].get(key[6:], key[6:]), "group": key[6:], "group_label": "All families in the group",
                                                   "origin": "", "origin_label": ""}
        rows.append({"key": key, "label": info["label"], "group": info["group"], "group_label": info["group_label"], "origin": info["origin_label"], "pool": is_group,
                     "n": int(len(on_idx)), "ratio": ratio, "ci_low": lo, "ci_high": hi, "t": t, "next_day_ratio": n_ratio, "next_ci_low": n_lo, "next_ci_high": n_hi,
                     "distinct": bool(lo > 1.0), "below_normal": bool(hi < 1.0)})
    out = pd.DataFrame(rows)
    return out.sort_values(["pool", "ratio"], ascending=[True, False]).reset_index(drop=True) if len(out) else out
