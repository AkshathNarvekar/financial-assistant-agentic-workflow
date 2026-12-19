"""Volatility and drawdown measures. Also hosts the VaR primitives used by [10]."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

TRADING_DAYS = 252


def _arr(values: Sequence[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=float)


def true_range(
    high: Sequence[float], low: Sequence[float], close: Sequence[float]
) -> np.ndarray:
    h, low_a, c = _arr(high), _arr(low), _arr(close)
    n = min(h.size, low_a.size, c.size)
    if n < 2:
        return np.array([])
    h, low_a, c = h[-n:], low_a[-n:], c[-n:]
    return np.maximum.reduce([
        h[1:] - low_a[1:],
        np.abs(h[1:] - c[:-1]),
        np.abs(low_a[1:] - c[:-1]),
    ])


def atr(
    high: Sequence[float],
    low: Sequence[float],
    close: Sequence[float],
    period: int = 14,
) -> float | None:
    """Wilder-smoothed Average True Range."""
    tr = true_range(high, low, close)
    if tr.size < period:
        return None
    val = float(np.mean(tr[:period]))
    for i in range(period, tr.size):
        val = (val * (period - 1) + tr[i]) / period
    return val


def log_returns(prices: Sequence[float]) -> np.ndarray:
    a = _arr(prices)
    a = a[a > 0]
    if a.size < 2:
        return np.array([])
    return np.diff(np.log(a))


def simple_returns(prices: Sequence[float]) -> np.ndarray:
    a = _arr(prices)
    if a.size < 2:
        return np.array([])
    prev = a[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.divide(a[1:] - prev, prev, out=np.zeros_like(prev), where=prev != 0)
    return r


def realised_volatility(
    prices: Sequence[float], window: int = 21, annualise: bool = True
) -> float | None:
    """Annualised realised volatility in percent."""
    r = log_returns(prices)
    if r.size < window:
        return None
    sd = float(np.std(r[-window:], ddof=1))
    if annualise:
        sd *= np.sqrt(TRADING_DAYS)
    return sd * 100.0


def drawdown_series(prices: Sequence[float]) -> np.ndarray:
    a = _arr(prices)
    if a.size == 0:
        return np.array([])
    peak = np.maximum.accumulate(a)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(a - peak, peak, out=np.zeros_like(a), where=peak != 0) * 100.0


def max_drawdown(prices: Sequence[float]) -> tuple[float, int, int]:
    """Return (max_drawdown_pct, peak_index, trough_index). Drawdown is negative."""
    dd = drawdown_series(prices)
    if dd.size == 0:
        return 0.0, 0, 0
    trough = int(np.argmin(dd))
    a = _arr(prices)
    peak = int(np.argmax(a[: trough + 1])) if trough > 0 else 0
    return float(dd[trough]), peak, trough


def current_drawdown(prices: Sequence[float]) -> float:
    dd = drawdown_series(prices)
    return float(dd[-1]) if dd.size else 0.0


def historical_var(
    prices: Sequence[float], confidence: float = 0.95, horizon_days: int = 1
) -> tuple[float | None, float | None]:
    """Historical (non-parametric) VaR and CVaR as positive loss percentages.

    Historical over parametric on purpose: Indian equity return distributions
    are visibly fat-tailed, and a normal assumption understates tail loss.
    Square-root-of-time scaling for multi-day horizons is an approximation and
    is documented as such in docs/validation.md.
    """
    r = simple_returns(prices)
    if r.size < 30:
        return None, None

    q = float(np.percentile(r, (1.0 - confidence) * 100.0))
    tail = r[r <= q]
    cvar = float(np.mean(tail)) if tail.size else q

    scale = np.sqrt(horizon_days)
    return abs(q) * 100.0 * scale, abs(cvar) * 100.0 * scale


def volatility_percentile(prices: Sequence[float], window: int = 21, lookback: int = 1260) -> float | None:
    """Where current realised vol sits in its own 5-year history (0-1)."""
    a = _arr(prices)
    if a.size < window * 3:
        return None
    r = log_returns(a)
    if r.size < window * 3:
        return None

    rolling: list[float] = []
    start = max(0, r.size - lookback)
    for i in range(start + window, r.size + 1):
        rolling.append(float(np.std(r[i - window : i], ddof=1)))
    if len(rolling) < 20:
        return None
    current = rolling[-1]
    return float(sum(1 for v in rolling if v <= current) / len(rolling))


def classify_vol_regime(percentile: float | None) -> str:
    if percentile is None:
        return "UNKNOWN"
    if percentile >= 0.90:
        return "EXTREME"
    if percentile >= 0.70:
        return "ELEVATED"
    if percentile <= 0.25:
        return "LOW"
    return "NORMAL"
