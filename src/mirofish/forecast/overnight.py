"""The previous US session as a cue for the next Indian session.

The US market closes after the Indian one (about 02:30 IST), so by the next Indian open the US move of the calendar day just ended is known. For the
Nifty's next-session return, a small shift of the median is `shrink x beta x (S&P 500 log return of the day just ended)`, with beta read from the
last `window` Indian sessions only. A walk-forward test (docs/overnight_cue.md, written after the run) found a small gain on the next session
(about 1 to 4% lower pinball loss, shrinking over time; day-1 direction hit about 60% against 55% for always-up over all dates, 59% against 52% since 2023) and
none beyond a week. It is a shift of the next day's centre, not a call; later days are unchanged.

Point in time: only S&P 500 closes dated on or before the as-of date are used, and betas only use Indian sessions up to it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

GSPC = "^GSPC"
DEFAULT_WINDOW = 750
MIN_OBS = 250


def load_global(path: Path | None = None, config: Any = None) -> pd.DataFrame | None:
    """data/events/global_markets.parquet (date, symbol, name, close), or None when it has not been built."""
    if path is None:
        root = Path(getattr(config, "root", None) or Path(__file__).resolve().parents[3])
        path = root / "data" / "events" / "global_markets.parquet"
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError):
        return None


def series_of(df: pd.DataFrame | None, symbol: str = GSPC) -> pd.Series | None:
    if df is None or df.empty:
        return None
    s = df[df["symbol"] == symbol].set_index("date")["close"].sort_index()
    return s if len(s) else None


def _before(spx: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """The S&P 500 close of the last US trading date strictly before each Indian date: the overnight reading known at that morning's open."""
    pos = spx.index.searchsorted(dates, side="left") - 1
    out = np.full(len(dates), np.nan)
    ok = pos >= 0
    out[ok] = spx.to_numpy(dtype=float)[pos[ok]]
    return out


def us_overnight_shift(nifty: pd.Series, spx: pd.Series | None, as_of, window: int = DEFAULT_WINDOW, shrink: float = 1.0, min_obs: int = MIN_OBS) -> float:
    """Shift (in log return) for the next Indian session after `as_of`; 0.0 when the S&P 500 close of the as-of date is not available
    or there is too little history to estimate the beta."""
    if spx is None or len(spx) == 0:
        return 0.0
    as_of = pd.Timestamp(as_of).normalize()
    if spx.index[-1] < as_of or spx.index[spx.index <= as_of].size < 2:
        return 0.0                                              # the US close of the as-of date is not in the data
    idx = pd.DatetimeIndex(nifty.index[nifty.index <= as_of])
    if len(idx) < min_obs + 2:
        return 0.0
    px = _before(spx, idx)
    x = np.diff(np.log(px))                                     # the US move of the calendar day before each Indian session's date
    r = np.diff(np.log(nifty.reindex(idx).to_numpy(dtype=float)))
    ok = np.isfinite(x) & np.isfinite(r)
    x, r = x[ok][-window:], r[ok][-window:]
    if len(x) < min_obs or np.var(x) <= 0:
        return 0.0
    beta = float(np.cov(x, r)[0, 1] / np.var(x))
    today = float(spx[spx.index <= as_of].iloc[-1])
    prev = float(spx[spx.index < spx[spx.index <= as_of].index[-1]].iloc[-1])
    return float(shrink * beta * math.log(today / prev))


def describe(nifty: pd.Series, spx: pd.Series | None, as_of) -> dict[str, Any]:
    """What the cue was for a given as-of date: the S&P 500's move, the shift applied, and whether it was available."""
    shift = us_overnight_shift(nifty, spx, as_of)
    if spx is None or shift == 0.0:
        return {"available": False, "shift": 0.0}
    last = spx[spx.index <= pd.Timestamp(as_of).normalize()]
    return {"available": True, "shift": shift, "spx_date": str(last.index[-1].date()), "spx_return": float(last.iloc[-1] / last.iloc[-2] - 1.0)}
