"""Hindsight check for a replayed event: what the benchmark actually did after it.

The returns come from the local price archive through mirofish.providers.local_history, using the
same convention as the event-analogue agent: T0 is the last close before the event date (the last
close on or before it for events that broke after the close), and the return at horizon h is
close[T0+h] / close[T0] - 1. This is one case after the fact. It says nothing about how reliable the
scenario probabilities are.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date
from typing import Sequence

import streamlit as st

import mf_data

HORIZONS = mf_data.HORIZONS


def realised_returns(dates: Sequence[date], closes: Sequence[float], event_date: date,
                     after_close: bool = False, horizons: Sequence[int] = HORIZONS) -> dict | None:
    """{'t0_date', 't0_close', 'last_date', 'returns': {h: percent or None}} or None when the
    series has no close before the event or no session after it."""
    if not dates or len(dates) != len(closes):
        return None
    idx = (bisect_right(dates, event_date) if after_close else bisect_left(dates, event_date)) - 1
    if idx < 0 or idx >= len(dates) - 1 or not closes[idx] or closes[idx] <= 0:
        return None
    returns = {h: ((closes[idx + h] / closes[idx] - 1.0) * 100.0 if idx + h < len(closes) else None) for h in horizons}
    return {"t0_date": dates[idx], "t0_close": closes[idx], "last_date": dates[-1], "returns": returns}


@st.cache_resource(ttl=3600, show_spinner=False)
def benchmark_history() -> tuple[list[date], list[float], str] | None:
    """(dates, closes, benchmark symbol) from the local archive, or None when there is none."""
    try:
        from mirofish.core.config import get_config
        from mirofish.providers.local_history import LocalHistoryProvider

        cfg = get_config()
        provider = LocalHistoryProvider(cfg)
        if not provider.available:
            return None
        series = provider.fetch_ohlcv(cfg.benchmark)
    except Exception:
        return None
    if not series or len(series.bars) < 250:
        return None
    return [b.d for b in series.bars], [b.close for b in series.bars], cfg.benchmark


def replay_outcome(art: dict, today: date | None = None, history=None) -> dict | None:
    """The realised-return block for this run, or None when the run is not a replay we can check:
    no event, event not in the past, or no local history reaching past the event."""
    event = mf_data.event_of(art)
    if not event:
        return None
    event_date = mf_data.parse_date(event.get("event_date"))
    if event_date is None or event_date >= (today or date.today()):
        return None
    hist = history if history is not None else benchmark_history()
    if not hist:
        return None
    dates, closes, benchmark = hist
    from mf_runner import catalogue_flags
    flags = catalogue_flags(event.get("title", ""), event_date)
    out = realised_returns(dates, closes, event_date, bool(flags.get("after_close")))
    if out is None:
        return None
    as_of = mf_data.parse_date(mf_data.get(art, "summary", "as_of"))
    out.update(benchmark=benchmark, event=event, event_date=event_date,
               clean=bool(as_of and as_of <= event_date))
    return out
