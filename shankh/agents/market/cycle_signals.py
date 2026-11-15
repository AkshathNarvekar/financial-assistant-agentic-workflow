"""
Market cycle signal engine.

Core signals (ZigZag swing structure, Schaff Trend Cycle, 50/200-day trend context),
contextual signals (candlestick, harmonic and Gann time-cycle patterns, volume
indicators) and the classifier that combines them into a cycle phase.

Every signal is a pure function over an OHLCV DataFrame, so it can be unit-tested and
backtested without a live API call. Each returns a score in [-1.0, +1.0]
(contractionary to expansionary pressure). classify_cycle() combines the scores with a
trend-direction x momentum-direction matrix into a phase, confidence and
transition-risk read; classify_cycle_stateful() adds minimum-dwell hysteresis and is
the version used by the live agent and the backtest.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

Phase = Literal["ACCUMULATION", "EXPANSION", "DISTRIBUTION", "CONTRACTION"]


# ---------------------------------------------------------------------------
# 1. ZigZag swing structure
# ---------------------------------------------------------------------------

@dataclass
class ZigZagResult:
    pivots: List[Dict[str, Any]]
    structure: str
    score: float
    note: str
    # Full confirmed-pivot history; `pivots` holds only the last 4. Harmonic pattern
    # detection needs 5 consecutive pivots (X-A-B-C-D).
    all_pivots: List[Dict[str, Any]] = field(default_factory=list)


def compute_zigzag(df: pd.DataFrame, pct_threshold: float = 4.0) -> ZigZagResult:
    """
    Percentage-reversal ZigZag over high/low series.

    A new pivot is confirmed once price reverses by >= pct_threshold% from the last
    confirmed pivot. The default sits above typical daily noise (~1-2% on Nifty) so
    pivots mark swings rather than single-day moves.
    """
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    dates = df["date"].to_numpy()

    if len(df) < 10:
        return ZigZagResult([], "INSUFFICIENT_DATA", 0.0, "Fewer than 10 bars available.")

    pivots: List[Dict[str, Any]] = []
    trend: Optional[str] = None  # None until bootstrapped, then "up" or "down" since last pivot
    last_pivot_price = float(df["close"].iloc[0])
    last_pivot_idx = 0

    for i in range(1, len(df)):
        if trend is None:
            # Bootstrap: wait for the first threshold-sized move from bar 0 to set the
            # initial direction. Must stay if/elif: two independent ifs let the down
            # branch overwrite the up branch's state in the same iteration, so no pivot
            # would ever confirm.
            if highs[i] >= last_pivot_price * (1 + pct_threshold / 100.0):
                trend = "up"
                last_pivot_price = highs[i]
                last_pivot_idx = i
            elif lows[i] <= last_pivot_price * (1 - pct_threshold / 100.0):
                trend = "down"
                last_pivot_price = lows[i]
                last_pivot_idx = i
        elif trend == "up":
            if highs[i] > last_pivot_price:
                last_pivot_price = highs[i]
                last_pivot_idx = i
            elif lows[i] <= last_pivot_price * (1 - pct_threshold / 100.0):
                pivots.append({
                    "date": str(pd.Timestamp(dates[last_pivot_idx]).date()),
                    "type": "HIGH",
                    "price": round(float(last_pivot_price), 2),
                })
                trend = "down"
                last_pivot_price = lows[i]
                last_pivot_idx = i
        elif trend == "down":
            if lows[i] < last_pivot_price:
                last_pivot_price = lows[i]
                last_pivot_idx = i
            elif highs[i] >= last_pivot_price * (1 + pct_threshold / 100.0):
                pivots.append({
                    "date": str(pd.Timestamp(dates[last_pivot_idx]).date()),
                    "type": "LOW",
                    "price": round(float(last_pivot_price), 2),
                })
                trend = "up"
                last_pivot_price = highs[i]
                last_pivot_idx = i

    if len(pivots) < 4:
        return ZigZagResult(pivots, "INSUFFICIENT_SWINGS", 0.0,
                             f"Only {len(pivots)} confirmed swings in window; need >= 4.",
                             all_pivots=pivots)

    last4 = pivots[-4:]
    highs_seq = [p["price"] for p in last4 if p["type"] == "HIGH"]
    lows_seq = [p["price"] for p in last4 if p["type"] == "LOW"]

    higher_highs = len(highs_seq) >= 2 and highs_seq[-1] > highs_seq[-2]
    higher_lows = len(lows_seq) >= 2 and lows_seq[-1] > lows_seq[-2]
    lower_highs = len(highs_seq) >= 2 and highs_seq[-1] < highs_seq[-2]
    lower_lows = len(lows_seq) >= 2 and lows_seq[-1] < lows_seq[-2]

    if higher_highs and higher_lows:
        structure, score = "HIGHER_HIGHS_HIGHER_LOWS", 1.0
    elif lower_highs and lower_lows:
        structure, score = "LOWER_HIGHS_LOWER_LOWS", -1.0
    elif higher_lows and lower_highs:
        structure, score = "CONTRACTING_RANGE", 0.0
    elif higher_highs and lower_lows:
        structure, score = "EXPANDING_RANGE_VOLATILE", 0.0
    else:
        structure, score = "MIXED", 0.0

    return ZigZagResult(
        pivots=last4,
        structure=structure,
        score=score,
        note=f"Last 4 confirmed swings ({pct_threshold}% reversal threshold) show {structure}.",
        all_pivots=pivots,
    )


# ---------------------------------------------------------------------------
# 2. Schaff Trend Cycle (STC)
# ---------------------------------------------------------------------------

@dataclass
class STCResult:
    value: float
    direction: str
    score: float
    note: str


def compute_stc(
    close: pd.Series,
    fast: int = 23,
    slow: int = 50,
    cycle: int = 10,
    smooth_factor: float = 0.5,
    level_weight: float = 0.5,
) -> STCResult:
    """
    Schaff Trend Cycle: a double-smoothed stochastic oscillator applied to MACD. It
    reacts to momentum turns faster than raw MACD and filters more noise than a raw
    price stochastic. Defaults are the standard 23/50/10 parameters.

    `level_weight` blends the level-vs-midline and 5-bar-slope components of the score
    (default 0.5/0.5). The default was chosen by grid search on the shared calibration
    and validation split (scripts/calibrate_stc_blend_weight.py); it is a parameter so
    that script can sweep it.
    """
    if len(close) < slow + cycle * 2:
        return STCResult(0.0, "INSUFFICIENT_DATA", 0.0,
                          f"Need >= {slow + cycle * 2} bars, have {len(close)}.")

    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow

    def _bounded_stochastic(series: pd.Series) -> pd.Series:
        """Stochastic of `series` over `cycle` bars, in [0, 100].

        In a strong sustained trend the rolling range can be (near) flat while the
        series is pinned at an extreme. Treating that 0/~0 division as 0 would report
        a reading pinned at the top as collapsed to the bottom, so the last valid
        reading is carried forward through the degenerate window instead.
        """
        ll = series.rolling(cycle).min()
        hh = series.rolling(cycle).max()
        span = hh - ll
        raw = (series - ll) / span * 100.0
        raw = raw.where(span > 1e-9)
        return raw.ffill().fillna(50.0).clip(0.0, 100.0)

    stoch1 = _bounded_stochastic(macd)
    pf = stoch1.ewm(alpha=smooth_factor, adjust=False).mean()
    stoch2 = _bounded_stochastic(pf)

    stc = stoch2.ewm(alpha=smooth_factor, adjust=False).mean()
    stc = stc.clip(0.0, 100.0)

    latest = float(stc.iloc[-1])
    prev5 = float(stc.iloc[-6]) if len(stc) >= 6 else float(stc.iloc[0])
    rising = latest > prev5

    if latest > 75.0:
        zone = "OVERBOUGHT_LATE_CYCLE_MOMENTUM"
    elif latest < 25.0:
        zone = "OVERSOLD_EARLY_CYCLE_MOMENTUM"
    else:
        zone = "NEUTRAL_MOMENTUM"

    # Score blends distance from the midline (50) with the 5-bar slope, so a rising STC
    # from 30 still reads as expansionary.
    level_component = (latest - 50.0) / 50.0
    slope_component = np.clip((latest - prev5) / 25.0, -1.0, 1.0)
    score = float(np.clip(level_weight * level_component + (1.0 - level_weight) * slope_component, -1.0, 1.0))

    return STCResult(
        value=round(latest, 2),
        direction="RISING" if rising else "FALLING",
        score=round(score, 3),
        note=f"STC={round(latest, 1)} ({zone}), {'rising' if rising else 'falling'} over last 5 bars.",
    )


# ---------------------------------------------------------------------------
# 3. Trend / MA context
# ---------------------------------------------------------------------------

@dataclass
class TrendResult:
    price_vs_sma200_pct: float
    sma50_vs_sma200_pct: float
    score: float
    note: str
    method: str = "LINEAR_FALLBACK"  # "PERCENTILE" once enough own-history exists


# Minimum own-history length (about one trading year) for a percentile score; the same
# floor is used for the P/E percentile in cycle_tools._compute_pe_percentile. The
# earlier linear score saturated at +/-1.0 once price was ~10% from its 200DMA (51.3%
# of the 2,210-stock universe sat at that ceiling), so a stock 12% above its 200DMA
# and one 90% above scored the same.
_TREND_MIN_PERCENTILE_HISTORY = 252


def compute_trend_context(close: pd.Series, short: int = 50, long: int = 200) -> TrendResult:
    """
    Trend baseline from the 50/200-day moving averages (golden/death-cross context).

    The score is a time-series percentile: the current distance from the 200DMA ranked
    against the same series' own trailing history. It adapts to each stock's
    volatility regime instead of applying one fixed band universe-wide, and a score of
    0 means "at this series' typical distance from its 200DMA", not "at the 200DMA".
    TrendResult.method records which scoring path produced a read.

    With fewer than _TREND_MIN_PERCENTILE_HISTORY points of own history the score falls
    back to a bounded linear formula (method="LINEAR_FALLBACK"). trend_context is a
    core, always-voting signal, so newer listings still get a read.
    """
    if len(close) < long:
        return TrendResult(0.0, 0.0, 0.0, f"Need >= {long} bars, have {len(close)}.")

    sma_short = close.rolling(short).mean()
    sma_long = close.rolling(long).mean()

    last_close = float(close.iloc[-1])
    last_short = float(sma_short.iloc[-1])
    last_long = float(sma_long.iloc[-1])

    price_vs_long = (last_close - last_long) / last_long * 100.0
    short_vs_long = (last_short - last_long) / last_long * 100.0

    price_vs_long_series = ((close - sma_long) / sma_long * 100.0).dropna()
    short_vs_long_series = ((sma_short - sma_long) / sma_long * 100.0).dropna()
    history_depth = min(len(price_vs_long_series), len(short_vs_long_series))

    if history_depth >= _TREND_MIN_PERCENTILE_HISTORY:
        price_pctile = float((price_vs_long_series <= price_vs_long).mean())
        short_pctile = float((short_vs_long_series <= short_vs_long).mean())
        price_component = 2.0 * price_pctile - 1.0
        short_component = 2.0 * short_pctile - 1.0
        score = float(np.clip((price_component + short_component) / 2.0, -1.0, 1.0))
        method = "PERCENTILE"
    else:
        score = float(np.clip((price_vs_long / 10.0 + short_vs_long / 10.0) / 2.0, -1.0, 1.0))
        method = "LINEAR_FALLBACK"

    note = (
        f"Price is {price_vs_long:+.1f}% vs {long}DMA; "
        f"{short}DMA is {short_vs_long:+.1f}% vs {long}DMA "
        f"({'golden' if short_vs_long > 0 else 'death'}-cross side). "
        f"Score method: {method}"
        + (f" ({history_depth}d own history)." if method == "PERCENTILE"
           else f" (only {history_depth}d own history, need {_TREND_MIN_PERCENTILE_HISTORY}).")
    )

    return TrendResult(
        price_vs_sma200_pct=round(price_vs_long, 2),
        sma50_vs_sma200_pct=round(short_vs_long, 2),
        score=round(score, 3),
        note=note,
        method=method,
    )


# ---------------------------------------------------------------------------
# 4. Candlestick recognition
# ---------------------------------------------------------------------------

@dataclass
class CandlestickResult:
    patterns: List[Dict[str, Any]]  # [{date, pattern, direction}]
    score: float
    note: str


def compute_candlestick_patterns(df: pd.DataFrame, lookback: int = 5) -> CandlestickResult:
    """
    Detects Doji, (Bullish/Bearish) Engulfing, Hammer, and Morning Star in the last
    `lookback` bars, using standard body/wick-ratio rules on daily OHLC.

    The bearish mirror patterns (Hanging Man, Evening Star) are not included, so the
    set is biased toward bullish reversals: Hammer and Morning Star are bullish-only,
    Engulfing is the only fully bidirectional pattern, and a Doji reads bearish after
    an uptrend and bullish after a downtrend. scripts/evaluate_indicators.py measures
    whether the asymmetry matters.
    """
    if len(df) < 12:
        return CandlestickResult([], 0.0, "Fewer than 12 bars available (need >= 10 for trend context + pattern bars).")

    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    dates = df["date"].to_numpy()
    n = len(df)

    def _body(i: int) -> float:
        return abs(c[i] - o[i])

    def _range(i: int) -> float:
        return max(h[i] - l[i], 1e-9)

    def _upper_wick(i: int) -> float:
        return h[i] - max(c[i], o[i])

    def _lower_wick(i: int) -> float:
        return min(c[i], o[i]) - l[i]

    def _local_trend(i: int, window: int = 10) -> int:
        """+1 if price rose over the prior `window` bars (before bar i), -1 if it
        fell by more than 1%, else 0 (flat/insufficient context)."""
        start = max(0, i - window)
        if start >= i or c[start] <= 0:
            return 0
        pct = (c[i - 1] - c[start]) / c[start] * 100.0
        if pct > 1.0:
            return 1
        if pct < -1.0:
            return -1
        return 0

    detected: List[Dict[str, Any]] = []
    start_i = max(10, n - lookback)
    for i in range(start_i, n):
        bar_date = str(pd.Timestamp(dates[i]).date())

        if _body(i) <= 0.1 * _range(i):
            trend = _local_trend(i)
            if trend > 0:
                detected.append({"idx": i, "date": bar_date, "pattern": "DOJI", "direction": "bearish"})
            elif trend < 0:
                detected.append({"idx": i, "date": bar_date, "pattern": "DOJI", "direction": "bullish"})

        if i >= 1 and _body(i - 1) > 1e-9:
            if c[i] > o[i] and c[i - 1] < o[i - 1] and o[i] <= c[i - 1] and c[i] >= o[i - 1]:
                detected.append({"idx": i, "date": bar_date, "pattern": "BULLISH_ENGULFING", "direction": "bullish"})
            elif c[i] < o[i] and c[i - 1] > o[i - 1] and o[i] >= c[i - 1] and c[i] <= o[i - 1]:
                detected.append({"idx": i, "date": bar_date, "pattern": "BEARISH_ENGULFING", "direction": "bearish"})

        body = _body(i)
        if body > 1e-9 and _lower_wick(i) >= 2.0 * body and _upper_wick(i) <= 0.3 * body and _local_trend(i) < 0:
            detected.append({"idx": i, "date": bar_date, "pattern": "HAMMER", "direction": "bullish"})

        if i >= 2:
            c1_bearish = c[i - 2] < o[i - 2] and _body(i - 2) >= 0.6 * _range(i - 2)
            star_small = _body(i - 1) <= 0.3 * _range(i - 1)
            gapped_down = max(o[i - 1], c[i - 1]) < c[i - 2]
            c3_bullish = c[i] > o[i] and _body(i) >= 0.6 * _range(i)
            closes_into_c1 = c[i] >= (o[i - 2] + c[i - 2]) / 2.0
            if c1_bearish and star_small and gapped_down and c3_bullish and closes_into_c1:
                detected.append({"idx": i, "date": bar_date, "pattern": "MORNING_STAR", "direction": "bullish"})

    if not detected:
        return CandlestickResult([], 0.0, f"No Doji/Engulfing/Hammer/Morning Star patterns in the last {lookback} bars.")

    # Recency weighting: the latest bar has full weight and older bars decay linearly
    # to a floor of 0.2.
    weighted, weight_total = 0.0, 0.0
    for d in detected:
        age = (n - 1) - d["idx"]
        w = max(0.2, 1.0 - age / max(lookback, 1))
        sign = 1.0 if d["direction"] == "bullish" else -1.0
        weighted += sign * w
        weight_total += w

    score = float(np.clip(weighted / weight_total, -1.0, 1.0)) if weight_total > 0 else 0.0
    pattern_names = ", ".join(sorted({d["pattern"] for d in detected}))
    public_patterns = [{"date": d["date"], "pattern": d["pattern"], "direction": d["direction"]} for d in detected]
    return CandlestickResult(
        patterns=public_patterns,
        score=round(score, 3),
        note=f"{len(detected)} pattern(s) in last {lookback} bars: {pattern_names}.",
    )


# ---------------------------------------------------------------------------
# 5. Harmonic patterns
# ---------------------------------------------------------------------------

@dataclass
class HarmonicResult:
    pattern: Optional[str]
    direction: Optional[str]  # "bullish" | "bearish"
    completion_ratio: Optional[float]  # AD/XA
    score: float
    note: str


# XABCD retracement/extension ratio bands. Published bands vary by source; these are
# the convention used here. Each entry gives (AB/XA range, BC/AB range, AD/XA range).
# CD/BC is not gated separately because AD/XA already constrains it given the other two.
_HARMONIC_PATTERNS: Dict[str, Dict[str, "tuple[float, float]"]] = {
    "GARTLEY":   {"ab_xa": (0.55, 0.68), "bc_ab": (0.38, 0.89), "ad_xa": (0.72, 0.85)},
    "BAT":       {"ab_xa": (0.35, 0.55), "bc_ab": (0.38, 0.89), "ad_xa": (0.82, 0.92)},
    "BUTTERFLY": {"ab_xa": (0.72, 0.85), "bc_ab": (0.38, 0.89), "ad_xa": (1.20, 1.70)},
    "CRAB":      {"ab_xa": (0.35, 0.68), "bc_ab": (0.38, 0.89), "ad_xa": (1.55, 1.70)},
    "SHARK":     {"ab_xa": (0.40, 0.68), "bc_ab": (1.05, 1.70), "ad_xa": (0.82, 1.20)},
}


def compute_harmonic_patterns(df: pd.DataFrame, pct_threshold: float = 4.0) -> HarmonicResult:
    """
    Checks whether the most recent 5 ZigZag pivots (X-A-B-C-D, from compute_zigzag so
    both indicators share one definition of a swing) form a completed Gartley, Bat,
    Butterfly, Crab or Shark pattern at D, using the ratio bands in _HARMONIC_PATTERNS.

    Only completion at the most recent pivot counts. A harmonic pattern is a
    reversal-zone call at D, so one that completed several pivots ago and was since
    invalidated reports no signal (score 0.0) rather than a stale one.
    """
    zz = compute_zigzag(df, pct_threshold=pct_threshold)
    pivots = zz.all_pivots
    if len(pivots) < 5:
        return HarmonicResult(None, None, None, 0.0,
                               f"Only {len(pivots)} confirmed swings; need >= 5 for an XABCD pattern.")

    X, A, B, C, D = (p["price"] for p in pivots[-5:])
    xa, ab, bc = abs(A - X), abs(B - A), abs(C - B)
    # AD is the A-to-D distance, not X-to-D: "D completes at the 0.786 retracement of
    # XA" means the AD leg is 0.786x the XA leg, which puts D 21.4% of XA from X.
    ad = abs(D - A)
    if xa < 1e-9 or ab < 1e-9:
        return HarmonicResult(None, None, None, 0.0, "Degenerate swing legs (near-zero move); cannot compute ratios.")

    ab_xa, bc_ab, ad_xa = ab / xa, bc / ab, ad / xa
    # D and X are the same pivot type (4 steps apart in an alternating HIGH/LOW
    # sequence), so direction comes from D's type. A numeric D-vs-X comparison would be
    # wrong for shallow completions (AD/XA < 1), where D can sit on either side of X.
    last_pivot_type = pivots[-1]["type"]
    direction = "bullish" if last_pivot_type == "LOW" else "bearish"

    for name, bands in _HARMONIC_PATTERNS.items():
        if (bands["ab_xa"][0] <= ab_xa <= bands["ab_xa"][1]
                and bands["bc_ab"][0] <= bc_ab <= bands["bc_ab"][1]
                and bands["ad_xa"][0] <= ad_xa <= bands["ad_xa"][1]):
            score = 0.8 if direction == "bullish" else -0.8
            return HarmonicResult(
                pattern=name, direction=direction, completion_ratio=round(ad_xa, 3), score=score,
                note=f"{name} pattern completed at D (AD/XA={ad_xa:.3f}); "
                     f"projects a {direction} reversal from the current swing point.",
            )

    return HarmonicResult(
        None, None, round(ad_xa, 3), 0.0,
        f"No XABCD pattern match (AB/XA={ab_xa:.3f}, BC/AB={bc_ab:.3f}, AD/XA={ad_xa:.3f}).",
    )


# ---------------------------------------------------------------------------
# 6. Gann time cycles
# ---------------------------------------------------------------------------

@dataclass
class GannTimeResult:
    active_cycle_days: Optional[int]
    reference_pivot_date: Optional[str]
    days_since_pivot: Optional[int]
    score: float
    note: str


# Gann cycle day-counts: divisions of the 360-degree annual circle (360/8, 360/4,
# 360*3/8, 360/2, 360*3/4, 360) plus two commonly cited non-360 numbers (49, 144).
# There is no single agreed formula for Gann time cycles; this is one convention.
# Days are counted in calendar days from the most recent major ZigZag pivot.
_GANN_CYCLE_DAYS = [45, 49, 90, 135, 144, 180, 270, 360]
_GANN_WINDOW_TOLERANCE_DAYS = 3


def compute_gann_time_cycles(df: pd.DataFrame, pct_threshold: float = 4.0) -> GannTimeResult:
    """
    Time-based (not price-based) reversal-window flag: is today within
    `_GANN_WINDOW_TOLERANCE_DAYS` calendar days of one of the fixed Gann cycle
    intervals counted forward from the most recent major ZigZag pivot?

    Gann time theory predicts when a reversal may occur, not its direction. The score
    is bearish if price has risen since the reference pivot (upside exhaustion) and
    bullish if it has fallen. That reading is a common retail convention, not a
    settled formula; scripts/evaluate_indicators.py reports whether it adds anything.
    """
    zz = compute_zigzag(df, pct_threshold=pct_threshold)
    pivots = zz.all_pivots
    if not pivots:
        return GannTimeResult(None, None, None, 0.0,
                               "No confirmed ZigZag pivot available as a time-cycle reference point.")

    ref = pivots[-1]
    ref_date = pd.Timestamp(ref["date"])
    latest_date = pd.Timestamp(df["date"].iloc[-1])
    days_since = (latest_date - ref_date).days

    active_cycle = next((d for d in _GANN_CYCLE_DAYS if abs(days_since - d) <= _GANN_WINDOW_TOLERANCE_DAYS), None)
    if active_cycle is None:
        return GannTimeResult(
            None, str(ref_date.date()), days_since, 0.0,
            f"{days_since} calendar days since last major pivot ({ref_date.date()}); no Gann cycle window active.",
        )

    price_then, price_now = ref["price"], float(df["close"].iloc[-1])
    trended_up = price_now > price_then
    direction_score = -0.6 if trended_up else 0.6

    return GannTimeResult(
        active_cycle_days=active_cycle,
        reference_pivot_date=str(ref_date.date()),
        days_since_pivot=days_since,
        score=direction_score,
        note=f"{days_since}d since {ref_date.date()} pivot matches the {active_cycle}-day Gann cycle window "
             f"(+/-{_GANN_WINDOW_TOLERANCE_DAYS}d); {'upside' if trended_up else 'downside'} exhaustion risk flagged.",
    )


# ---------------------------------------------------------------------------
# 7. Volume indicators
#
# Volume is already present in the OHLCV frame the other signals use, so these need
# no extra data source. They are evaluated with the same methodology as the
# candlestick, harmonic and Gann signals (scripts/evaluate_indicators.py,
# scripts/volume_experiment_report.py) before being given a vote.
# ---------------------------------------------------------------------------

@dataclass
class OBVResult:
    value: float
    z_score: float
    score: float
    note: str


def compute_obv(close: pd.Series, volume: pd.Series, window: int = 20) -> OBVResult:
    """
    On-Balance Volume: a running sum of +volume on up days and -volume on down days,
    measuring whether volume flow agrees with price direction. The score is a z-score
    of the latest OBV against its own trailing `window`-bar mean and std. The raw OBV
    level is an unbounded cumulative count with no natural [-1, +1] scale, and the
    z-score does not depend on how long OBV has been accumulating.
    """
    if len(close) < window + 2:
        return OBVResult(0.0, 0.0, 0.0, f"Need >= {window + 2} bars, have {len(close)}.")

    direction = np.sign(close.diff().fillna(0.0))
    obv = (direction * volume).cumsum()

    recent = obv.iloc[-window:]
    mean, std = float(recent.mean()), float(recent.std())
    latest = float(obv.iloc[-1])
    z = (latest - mean) / std if std > 1e-9 else 0.0
    score = float(np.clip(z / 2.0, -1.0, 1.0))

    return OBVResult(
        value=round(latest, 0),
        z_score=round(z, 3),
        score=round(score, 3),
        note=f"OBV z-score {z:+.2f} vs its own {window}-bar mean — "
             f"{'volume flow confirms' if score > 0 else 'volume flow diverges from' if score < 0 else 'volume flow neutral on'} recent price direction.",
    )


@dataclass
class CMFResult:
    value: float
    score: float
    note: str


def compute_cmf(df: pd.DataFrame, window: int = 20) -> CMFResult:
    """
    Chaikin Money Flow: volume-weighted average of where each bar closed within its
    high-low range, over `window` bars. It is bounded in [-1, +1] by construction, so
    unlike OBV it needs no normalization. Standard Chaikin definition.
    """
    if len(df) < window:
        return CMFResult(0.0, 0.0, f"Need >= {window} bars, have {len(df)}.")

    window_df = df.iloc[-window:]
    high, low, close, vol = window_df["high"], window_df["low"], window_df["close"], window_df["volume"]
    rng = (high - low).replace(0.0, np.nan)  # guard div-by-zero on a flat (high==low) bar
    mfm = ((close - low) - (high - close)) / rng
    mfm = mfm.fillna(0.0)
    mfv = mfm * vol

    total_vol = float(vol.sum())
    cmf = float(mfv.sum() / total_vol) if total_vol > 0 else 0.0
    cmf = float(np.clip(cmf, -1.0, 1.0))

    return CMFResult(
        value=round(cmf, 3),
        score=round(cmf, 3),
        note=f"CMF={cmf:+.3f} over last {window} bars — "
             f"{'buying' if cmf > 0.05 else 'selling' if cmf < -0.05 else 'balanced'} pressure.",
    )


@dataclass
class VolumeConfirmationResult:
    volume_ratio: float
    score: float
    note: str


def compute_volume_confirmed_pivot(df: pd.DataFrame, zigzag: "ZigZagResult", window: int = 20) -> VolumeConfirmationResult:
    """
    Checks whether the most recent ZigZag pivot came on above-average volume
    (conviction) or below-average volume (a low-conviction move).

    This is a modifier on ZigZag's direction, not an independent vote. A volume ratio
    has no direction of its own; the score is zigzag.score scaled by a confirmation
    strength in [0, 1]. A signal that only says how far to trust another one should
    not be able to flip a quadrant by itself, which is also why valuation and
    liquidity act as tiebreakers (see _DIRECTIONAL_SIGNALS).
    """
    if not zigzag.all_pivots or len(df) < window + 1:
        return VolumeConfirmationResult(0.0, 0.0, "No confirmed pivot or insufficient volume history.")

    last_pivot_date = pd.Timestamp(zigzag.all_pivots[-1]["date"])
    pivot_rows = df[df["date"] <= last_pivot_date]
    if pivot_rows.empty:
        return VolumeConfirmationResult(0.0, 0.0, "Pivot date not found in this window.")

    pivot_idx = pivot_rows.index[-1]
    trailing = df["volume"].iloc[max(0, pivot_idx - window):pivot_idx]
    if len(trailing) < 5 or trailing.mean() <= 0:
        return VolumeConfirmationResult(0.0, 0.0, "Insufficient trailing volume history around the pivot.")

    pivot_volume = float(df["volume"].iloc[pivot_idx])
    ratio = pivot_volume / float(trailing.mean())
    # Only adds conviction in the direction ZigZag already points (ratio > 1).
    # Below-average volume withholds confirmation; it does not vote against the move.
    confirmation_strength = float(np.clip(ratio - 1.0, 0.0, 1.0))
    score = float(np.clip(zigzag.score * confirmation_strength, -1.0, 1.0))

    return VolumeConfirmationResult(
        volume_ratio=round(ratio, 2),
        score=round(score, 3),
        note=f"Last pivot volume was {ratio:.1f}x the trailing {window}-bar average — "
             f"{'confirms' if ratio > 1 else 'does not confirm'} the {zigzag.structure} structure.",
    )


# ---------------------------------------------------------------------------
# 8. Composite classification
# ---------------------------------------------------------------------------

@dataclass
class EvidenceItem:
    signal: str
    tier: str
    reading: str
    score: float
    note: str = ""


@dataclass
class CycleClassification:
    cycle_phase: Phase
    cycle_confidence: float
    transition_risk: str
    transition_watch: str
    composite_score: float
    evidence: List[EvidenceItem] = field(default_factory=list)
    # Hysteresis state, set only by classify_cycle_stateful while a candidate phase is
    # building but not yet confirmed. It is kept out of transition_risk on purpose:
    # folding it in raised recall only by flagging "elevated" on 61-74% of evaluation
    # points, while precision lift over the base rate stayed at ~0.94-0.96 (baseline
    # 0.96). transition_risk therefore stays the magnitude-based read and this field is
    # informational (live agent and dashboard).
    pending_phase: Optional[Phase] = None
    dwell_progress: Optional[str] = None  # e.g. "3/14": candidate readings so far / required
    # Raw inputs to the transition_risk bucketing, exposed so a threshold grid search can
    # re-bucket from logged history without re-running the walk-forward backtest (see
    # scripts/calibrate_transition_risk_thresholds.py).
    transition_magnitude: float = 0.0
    transition_divergence: bool = False


# Tier weights. The supporting tier (valuation, liquidity, earnings) has no clean
# backtestable daily history (see scripts/backtest_cycle_phase.py), and the contextual
# tier (candlestick, harmonic, Gann) had no effect on any phase decision across 626
# evaluation points at weight 0.1 (scripts/evaluate_indicators.py), so neither could be
# recalibrated empirically. The one testable choice, how the directional axis splits
# weight between zigzag and trend_context, was grid-searched (0.6/0.6 baseline against
# 0.9/0.3, 0.3/0.9, 1.0/0.2 and 0.2/1.0) on the calibration (<=2020) and validation
# (2021-2023) split. The two windows disagreed on the direction to shift, and the
# recall differences are within noise (8-15 independently labelled turns per window,
# so one turn moves recall by 7-13 points). The 50/50 split is kept.
_TIER_WEIGHTS = {"core": 0.6, "supporting": 0.3, "contextual": 0.1}

# Confidence is agreement scaled by evidence completeness. Plain agree/len(evidence)
# rewarded missing data: on the 2,210-stock universe, stocks without fundamentals
# (fewer items to disagree) averaged 0.735 confidence against 0.669 for stocks with
# full fundamentals, and 81% of the 417 stocks at 1.0 were thin-evidence ones.
# _MAX_EVIDENCE_WEIGHT is the tier-weight sum of the full production evidence set
# (3 core + 3 supporting signals; contextual signals are not voted in production, see
# the _MOMENTUM_SIGNALS comment below).
_MAX_EVIDENCE_WEIGHT = 3 * _TIER_WEIGHTS["core"] + 3 * _TIER_WEIGHTS["supporting"]  # = 2.7

# Axis membership for the four-pillar vote.
#   Directional axis (full vote): trend_context and zigzag. Valuation is excluded from
#     the full vote because it is a level signal, not a direction signal. Letting it
#     co-vote mislabels quadrants: a mild uptrend with rich valuation and rising
#     momentum computes to a negative directional score and reads as ACCUMULATION
#     ("basing after a decline") when the correct read is DISTRIBUTION risk (see
#     tests/unit/test_cycle_signals.py::TestFourPillarVote). Valuation (erp) is
#     therefore a tiebreaker on this axis.
#   Momentum axis (full vote): stc and earnings_momentum, both rates of change on the
#     same question (is the driving force accelerating or decelerating). Liquidity is
#     the tiebreaker on this axis.
#   The tiebreakers only nudge an axis that is near zero, so they cannot outvote a
#     clear trend or momentum read. They still let valuation and liquidity change
#     cycle_phase, not only composite_score and confidence, while keeping the phase
#     definitions in config/prompts/market_cycle.md anchored to price trend.
_DIRECTIONAL_SIGNALS = {"trend_context", "zigzag"}
_MOMENTUM_SIGNALS = {"stc", "earnings_momentum"}
_DIRECTIONAL_MODIFIER_SIGNAL = "erp"
_MOMENTUM_MODIFIER_SIGNAL = "liquidity"

# Candlestick, harmonic and Gann signals are reversal-timing signals: momentum axis,
# contextual tier. Membership does not make them vote. classify_cycle only sums
# evidence items present in the list it is given, and the live paths (cycle_tools.py,
# universe_cycle.py) never include these three; only scripts/evaluate_indicators.py
# does, for the ablation study. A signal is not voted in production until that
# evaluation shows it earns the weight.
_MOMENTUM_SIGNALS |= {"candlestick", "harmonic", "gann"}
_MODIFIER_TIEBREAK_EPSILON = 0.10  # a modifier only applies when the axis is within +/-0.10 of zero
_MODIFIER_TIEBREAK_WEIGHT = 0.15   # small nudge; cannot flip an axis that is not near zero

# OBV and CMF measure volume flow and pressure, so they get the same momentum-axis,
# contextual-tier treatment as the three above. "volume_confirmation" is zigzag.score
# scaled by a factor in [0, 1] (see compute_volume_confirmed_pivot), so it can never
# point against ZigZag and cannot cause the valuation-style mislabeling described
# above. That is why it joins the directional axis as a contextual-tier vote instead
# of using the single tiebreak slot reserved for erp.
_DIRECTIONAL_SIGNALS |= {"volume_confirmation"}
_MOMENTUM_SIGNALS |= {"obv", "cmf"}


def _axis_score(evidence: List[EvidenceItem], names: set) -> float:
    """Tier-weighted average of every evidence item whose signal name is in `names`.
    Returns 0.0 (treated as "up"/tie, matching the prior >= 0 convention) if none present."""
    items = [e for e in evidence if e.signal in names]
    if not items:
        return 0.0
    weighted_sum = sum(e.score * _TIER_WEIGHTS.get(e.tier, 0.1) for e in items)
    weight_total = sum(_TIER_WEIGHTS.get(e.tier, 0.1) for e in items)
    return weighted_sum / weight_total if weight_total > 0 else 0.0


def _apply_tiebreak_modifier(axis_score: float, evidence: List[EvidenceItem], modifier_signal: str) -> float:
    """Nudges `axis_score` toward a modifier signal's reading, but only when the axis
    is already near zero (indecisive) — a tiebreaker, never an outright vote."""
    modifier_items = [e for e in evidence if e.signal == modifier_signal]
    if modifier_items and abs(axis_score) < _MODIFIER_TIEBREAK_EPSILON:
        return axis_score + modifier_items[0].score * _MODIFIER_TIEBREAK_WEIGHT
    return axis_score


def classify_cycle(evidence: List[EvidenceItem]) -> CycleClassification:
    """
    Stateless, single-point-in-time classification. classify_cycle_stateful adds the
    hysteresis filter and is the version the live agent and backtest report.

    The phase is decided by a 2x2 direction x momentum matrix, where each axis is a
    tier-weighted vote across the signals assigned to it:
        directional up + momentum rising  -> EXPANSION
        directional up + momentum falling -> DISTRIBUTION   (topping / momentum divergence)
        directional down + momentum falling -> CONTRACTION
        directional down + momentum rising  -> ACCUMULATION (basing / momentum divergence)

    With only core-tier evidence (trend_context, stc, zigzag, as in the price-only
    backtest in scripts/backtest_cycle_phase.py) the directional axis is
    avg(trend_context, zigzag) and the momentum axis is stc.
    """
    weighted_sum = 0.0
    weight_total = 0.0
    for e in evidence:
        w = _TIER_WEIGHTS.get(e.tier, 0.1)
        weighted_sum += e.score * w
        weight_total += w
    composite_score = round(weighted_sum / weight_total, 3) if weight_total > 0 else 0.0

    directional_score = _axis_score(evidence, _DIRECTIONAL_SIGNALS)
    momentum_score = _axis_score(evidence, _MOMENTUM_SIGNALS)

    directional_score = _apply_tiebreak_modifier(directional_score, evidence, _DIRECTIONAL_MODIFIER_SIGNAL)
    momentum_score = _apply_tiebreak_modifier(momentum_score, evidence, _MOMENTUM_MODIFIER_SIGNAL)

    directional_up = directional_score >= 0
    momentum_up = momentum_score >= 0

    if directional_up and momentum_up:
        phase: Phase = "EXPANSION"
        watch = "Expansion -> Distribution"
    elif directional_up and not momentum_up:
        phase = "DISTRIBUTION"
        watch = "Distribution -> Contraction"
    elif not directional_up and not momentum_up:
        phase = "CONTRACTION"
        watch = "Contraction -> Accumulation"
    else:
        phase = "ACCUMULATION"
        watch = "Accumulation -> Expansion"

    # Agreement is measured against the axis each item feeds (the values that decided
    # `phase`), not composite_score's sign, which is an all-tier blend that does not
    # determine the phase. It is then scaled by evidence completeness (see
    # _MAX_EVIDENCE_WEIGHT) so thin evidence cannot raise confidence.
    def _reference_up(e: EvidenceItem) -> bool:
        if e.signal in _DIRECTIONAL_SIGNALS or e.signal == _DIRECTIONAL_MODIFIER_SIGNAL:
            return directional_up
        if e.signal in _MOMENTUM_SIGNALS or e.signal == _MOMENTUM_MODIFIER_SIGNAL:
            return momentum_up
        return composite_score >= 0  # defensive fallback for a signal in neither axis

    agree = sum(1 for e in evidence if (e.score >= 0) == _reference_up(e))
    agreement_fraction = agree / len(evidence) if evidence else 0.0
    completeness = min(1.0, weight_total / _MAX_EVIDENCE_WEIGHT) if _MAX_EVIDENCE_WEIGHT > 0 else 0.0
    confidence = round(agreement_fraction * completeness, 2)

    divergence = (directional_up and not momentum_up) or (not directional_up and momentum_up)
    magnitude = abs(directional_score - momentum_score)
    # Thresholds from scripts/calibrate_transition_risk_thresholds.py, searched on the
    # calibration (<=2020) / validation (2021-2023) split. Recall plateaus at
    # medium <= 0.5-0.6; lower values fire on more days without catching more turns and
    # reduce lift. 0.5 is the least aggressive value on the plateau and beat the previous
    # 0.9 on recall in both windows (0.25 vs 0.167 calibration, 0.75 vs 0.50
    # validation) with equal or better lift. The high threshold (1.35) has no effect on
    # either metric, because medium and high both count as "elevated" in the recall and
    # lift scoring, so it was left unchanged.
    if divergence and magnitude > 1.35:
        transition_risk = "high"
    elif divergence and magnitude > 0.5:
        transition_risk = "medium"
    else:
        transition_risk = "low"

    return CycleClassification(
        cycle_phase=phase,
        cycle_confidence=confidence,
        transition_risk=transition_risk,
        transition_watch=watch if transition_risk != "low" else "none",
        composite_score=composite_score,
        evidence=evidence,
        transition_magnitude=round(magnitude, 4),
        transition_divergence=divergence,
    )


# ---------------------------------------------------------------------------
# 9. Hysteresis / minimum-dwell confirmation
# ---------------------------------------------------------------------------

@dataclass
class HysteresisState:
    """Phase-confirmation state carried across evaluation points. Treated as immutable:
    apply_phase_hysteresis returns a new state instead of mutating this one, so the
    backtest loop and a live caller can each hold their own copy."""
    confirmed_phase: Optional[Phase] = None
    candidate_phase: Optional[Phase] = None
    candidate_count: int = 0


def apply_phase_hysteresis(
    raw_phase: Phase, state: HysteresisState, min_dwell: int = 3
) -> "tuple[Phase, HysteresisState, bool]":
    """
    Minimum-dwell confirmation, which suppresses whipsaw. Without it the baseline
    backtest produced 166 phase changes over 626 evaluation points (step 3 days, mean
    phase duration ~11 trading days).

    A phase change is confirmed only after the new raw phase has been read `min_dwell`
    consecutive times; until then the previously confirmed phase is reported. The only
    tunable parameter is that integer. It is counted in evaluation readings, so the
    right value depends on the reading cadence (see scripts/calibrate_min_dwell.py,
    scripts/backtest_cycle_phase.py --min-dwell and scripts/validate_cycle_classifier.py).
    Live values: universe_cycle._HYSTERESIS_MIN_DWELL (14 daily readings per stock) and
    cycle_tools._HYSTERESIS_MIN_DWELL (15 for the Nifty 50 index).

    Returns (confirmed_phase, new_state, pending). `pending` is True when a phase
    change is building (raw_phase != confirmed_phase) but has not reached min_dwell.
    """
    if state.confirmed_phase is None:
        # Bootstrap: the first raw read is confirmed immediately; there is no prior.
        return raw_phase, HysteresisState(confirmed_phase=raw_phase), False

    if raw_phase == state.confirmed_phase:
        # Back in line with the confirmed phase: cancel any in-flight candidate so a
        # stray reading cannot partially confirm a later change.
        return state.confirmed_phase, HysteresisState(confirmed_phase=state.confirmed_phase), False

    candidate_count = state.candidate_count + 1 if raw_phase == state.candidate_phase else 1

    if candidate_count >= min_dwell:
        return raw_phase, HysteresisState(confirmed_phase=raw_phase), True

    new_state = HysteresisState(
        confirmed_phase=state.confirmed_phase,
        candidate_phase=raw_phase,
        candidate_count=candidate_count,
    )
    return state.confirmed_phase, new_state, True


def classify_cycle_stateful(
    evidence: List[EvidenceItem], state: HysteresisState, min_dwell: int = 3
) -> "tuple[CycleClassification, HysteresisState]":
    """
    The phase reading to report (live agent and backtest): the classify_cycle() read
    passed through the minimum-dwell hysteresis filter. min_dwell=1 recovers the
    unfiltered axis-vote read, so the vote and the filter can be A/B tested separately
    through the same code path.
    """
    raw = classify_cycle(evidence)
    confirmed_phase, new_state, pending = apply_phase_hysteresis(raw.cycle_phase, state, min_dwell)

    # transition_risk and transition_watch stay the raw magnitude-based read; a pending
    # build is reported separately through pending_phase and dwell_progress (see the
    # comment on CycleClassification.pending_phase for why).
    is_pending_build = pending and confirmed_phase == state.confirmed_phase
    result = CycleClassification(
        cycle_phase=confirmed_phase,
        cycle_confidence=raw.cycle_confidence,
        transition_risk=raw.transition_risk,
        transition_watch=raw.transition_watch,
        composite_score=raw.composite_score,
        evidence=raw.evidence,
        pending_phase=raw.cycle_phase if is_pending_build else None,
        dwell_progress=f"{new_state.candidate_count}/{min_dwell}" if is_pending_build else None,
        transition_magnitude=raw.transition_magnitude,
        transition_divergence=raw.transition_divergence,
    )
    return result, new_state
