"""Trend indicators: SMA, EMA, trend classification."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _arr(values: Sequence[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=float)


def sma(values: Sequence[float], period: int) -> float | None:
    """Simple moving average of the last `period` observations."""
    a = _arr(values)
    if period <= 0 or a.size < period:
        return None
    return float(np.mean(a[-period:]))


def ema_series(values: Sequence[float], period: int) -> np.ndarray:
    """Full EMA series, seeded with an SMA of the first `period` values.

    Seeding with an SMA (rather than the first observation) is the standard
    convention and matches TradingView / TA-Lib output.
    """
    a = _arr(values)
    if period <= 0 or a.size == 0:
        return np.array([])
    if a.size < period:
        return np.array([])

    k = 2.0 / (period + 1.0)
    out = np.empty(a.size - period + 1, dtype=float)
    out[0] = np.mean(a[:period])
    for i in range(1, out.size):
        out[i] = a[period - 1 + i] * k + out[i - 1] * (1.0 - k)
    return out


def ema(values: Sequence[float], period: int) -> float | None:
    """Latest EMA value."""
    s = ema_series(values, period)
    return float(s[-1]) if s.size else None


def trend_strength(adx_value: float | None) -> str:
    """Wilder's conventional ADX bands."""
    if adx_value is None:
        return "UNKNOWN"
    if adx_value >= 40:
        return "STRONG"
    if adx_value >= 25:
        return "MODERATE"
    return "WEAK"


def rolling_zscore(values: Sequence[float], window: int = 252) -> float | None:
    """Z-score of the latest value against its trailing window."""
    a = _arr(values)
    if a.size < max(window // 4, 20):
        return None
    w = a[-window:] if a.size >= window else a
    sd = float(np.std(w, ddof=1))
    if sd == 0 or np.isnan(sd):
        return None
    return float((a[-1] - np.mean(w)) / sd)
