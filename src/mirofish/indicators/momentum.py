"""Momentum indicators: RSI (Wilder), MACD, ADX."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mirofish.indicators.trend import ema_series


def _arr(values: Sequence[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=float)


def rsi(values: Sequence[float], period: int = 14) -> float | None:
    """Wilder's RSI (smoothed), the standard definition.

    Returns 100.0 when there are no losses in the window - the mathematically
    correct limit, which a naive division would turn into a NaN.
    """
    a = _arr(values)
    if a.size < period + 1:
        return None

    deltas = np.diff(a)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    for i in range(period, deltas.size):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def macd(
    values: Sequence[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[float | None, float | None, float | None]:
    """Return (macd_line, signal_line, histogram) for the latest bar."""
    a = _arr(values)
    if a.size < slow + signal:
        return None, None, None

    fast_s = ema_series(a, fast)
    slow_s = ema_series(a, slow)
    if fast_s.size == 0 or slow_s.size == 0:
        return None, None, None

    n = min(fast_s.size, slow_s.size)
    macd_line = fast_s[-n:] - slow_s[-n:]

    signal_s = ema_series(macd_line, signal)
    if signal_s.size == 0:
        return float(macd_line[-1]), None, None

    macd_val = float(macd_line[-1])
    signal_val = float(signal_s[-1])
    return macd_val, signal_val, macd_val - signal_val


def adx(
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    period: int = 14,
) -> float | None:
    """Wilder's Average Directional Index."""
    h, low_a, c = _arr(high), _arr(low), _arr(close)
    n = min(h.size, low_a.size, c.size)
    if n < period * 2 + 1:
        return None
    h, low_a, c = h[-n:], low_a[-n:], c[-n:]

    up_move = h[1:] - h[:-1]
    down_move = low_a[:-1] - low_a[1:]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = np.maximum.reduce([
        h[1:] - low_a[1:],
        np.abs(h[1:] - c[:-1]),
        np.abs(low_a[1:] - c[:-1]),
    ])

    def wilder_smooth(x: np.ndarray) -> np.ndarray:
        out = np.empty(x.size - period + 1, dtype=float)
        out[0] = float(np.sum(x[:period]))
        for i in range(1, out.size):
            out[i] = out[i - 1] - out[i - 1] / period + x[period - 1 + i]
        return out

    if tr.size < period:
        return None

    tr_s = wilder_smooth(tr)
    plus_s = wilder_smooth(plus_dm)
    minus_s = wilder_smooth(minus_dm)

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * np.divide(plus_s, tr_s, out=np.zeros_like(plus_s), where=tr_s != 0)
        minus_di = 100.0 * np.divide(minus_s, tr_s, out=np.zeros_like(minus_s), where=tr_s != 0)
        denom = plus_di + minus_di
        dx = 100.0 * np.divide(
            np.abs(plus_di - minus_di), denom, out=np.zeros_like(denom), where=denom != 0
        )

    if dx.size < period:
        return float(np.mean(dx)) if dx.size else None

    adx_val = float(np.mean(dx[:period]))
    for i in range(period, dx.size):
        adx_val = (adx_val * (period - 1) + dx[i]) / period
    return adx_val
