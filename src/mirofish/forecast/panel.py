"""Close series for stocks and sectors out of the price panel (impact.loader.PricePanel)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

JUMP = 0.40   # a one-day move beyond this is treated as a data break (split, bad print) and left out of a basket


def stock_close(panel: Any, symbol: str) -> pd.Series:
    """Closes of one stock on the panel's session dates; sessions without a finite price are dropped."""
    col = panel.column(symbol)
    s = pd.Series(panel.close[:, col], index=pd.DatetimeIndex(pd.to_datetime(panel.dates)), name=symbol)
    return s[np.isfinite(s.to_numpy()) & (s.to_numpy() > 0)]


def index_close(panel: Any) -> pd.Series:
    """The Nifty on the panel's session dates."""
    s = pd.Series(panel.bench, index=pd.DatetimeIndex(pd.to_datetime(panel.dates)), name="NIFTY")
    return s[np.isfinite(s.to_numpy()) & (s.to_numpy() > 0)]


def sector_close(panel: Any, sector: str, min_members: int = 5) -> pd.Series:
    """An equal-weight basket of a sector rebased to 100: each day's return is the mean of the members' returns that day, members
    with a missing price or a break are skipped that day. Raises ValueError for an unknown or too small sector."""
    if sector not in panel.sectors:
        raise ValueError(f"unknown sector {sector!r}")
    members = np.flatnonzero(panel.sector_idx == panel.sectors.index(sector))
    if len(members) < min_members:
        raise ValueError(f"sector {sector!r} has {len(members)} priced stocks, need {min_members}")
    c = panel.close[:, members].astype(float)
    ret = c[1:] / c[:-1] - 1.0
    ret = np.where(np.isfinite(ret) & (np.abs(ret) < JUMP), ret, np.nan)
    n = np.isfinite(ret).sum(axis=1)
    mean = np.where(n >= max(3, min_members // 2), np.nansum(ret, axis=1) / np.maximum(n, 1), np.nan)
    level = 100.0 * np.cumprod(1.0 + np.nan_to_num(mean, nan=0.0))
    s = pd.Series(level, index=pd.DatetimeIndex(pd.to_datetime(panel.dates[1:])), name=sector)
    return s[np.isfinite(mean)]
