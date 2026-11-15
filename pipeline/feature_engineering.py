"""
pipeline/feature_engineering.py
================================
Computes 45 stationary features and 5-day horizon log-return targets.

Feature Categories:
  1. Trend           — MA/EMA ratios, crossovers, 52-week high/low ratios
  2. Momentum        — MACD, RSI, Williams %R, CCI, Stochastic %K/%D
  3. Volatility      — ATR%, Bollinger %B, 10d/20d vol, High-Low Range %
  4. Volume          — RVOL, Volume Spike, OBV Return, VWAP Ratio
  5. Price Structure — Gap Open %, Daily Return, Log Return, ROC-10
  6. Seasonality     — Day-of-Week, Month, Quarter
  7. Lag Vectors     — 1d, 2d, 3d, 5d, 10d return lags
"""

import pandas as pd
import numpy as np


def engineer_features_and_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accepts a raw OHLCV DataFrame and returns a DataFrame with all 45
    engineered stationary features and 5-day forward log-return targets.
    """
    df = df.sort_values("Date").reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["Date"])

    close  = df["Close"]
    high   = df["High"]
    low    = df["Low"]
    volume = df["Volume"]
    open_p = df["Open"]

    df["close"] = close

    # ── Group 1: Trend (Moving Average Ratios & Crossovers) ──────────────────
    ma5  = close.rolling(5).mean()
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["ma5_ratio"]       = close / (ma5  + 1e-9)
    df["ma10_ratio"]      = close / (ma10 + 1e-9)
    df["ma20_ratio"]      = close / (ma20 + 1e-9)
    df["ma50_ratio"]      = close / (ma50 + 1e-9)
    df["ema12_ratio"]     = close / (ema12 + 1e-9)
    df["ema26_ratio"]     = close / (ema26 + 1e-9)
    df["ema_crossover"]   = ema12 / (ema26 + 1e-9)
    # NEW: MA5 vs MA20 crossover signal (positive = short > medium-term trend)
    df["ma5_ma20_cross"]  = (ma5 - ma20) / (close + 1e-9)

    # NEW: 52-Week High/Low Ratios (long-term trend context)
    week52_high = close.rolling(252, min_periods=50).max()
    week52_low  = close.rolling(252, min_periods=50).min()
    df["week52_high_ratio"] = close / (week52_high + 1e-9)
    df["week52_low_ratio"]  = close / (week52_low  + 1e-9)

    # ── Group 2: Momentum Oscillators ────────────────────────────────────────
    macd_line   = (ema12 - ema26) / (close + 1e-9)
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist   = macd_line - signal_line

    df["macd_line"]       = macd_line
    df["macd_signal"]     = signal_line
    df["macd_hist"]       = macd_hist
    df["macd_hist_slope"] = macd_hist.diff()

    # RSI (14-period)
    delta = close.diff()
    gain  = delta.where(delta > 0, 0).rolling(14).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs    = gain / loss.replace(0, 1e-9)
    df["rsi_val"]  = 100 - (100 / (1 + rs))
    df["rsi_lag1"] = df["rsi_val"].shift(1)

    # NEW: Williams %R (14-period) — measures momentum relative to recent H/L range
    # Range: -100 (oversold) to 0 (overbought)
    highest_high_14 = high.rolling(14).max()
    lowest_low_14   = low.rolling(14).min()
    df["williams_r"] = -100 * (highest_high_14 - close) / (highest_high_14 - lowest_low_14 + 1e-9)

    # NEW: CCI (Commodity Channel Index, 20-period) — detects cyclical price deviations
    typical_price = (high + low + close) / 3
    tp_ma20       = typical_price.rolling(20).mean()
    tp_mad20      = typical_price.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    df["cci_20"]  = (typical_price - tp_ma20) / (0.015 * tp_mad20 + 1e-9)

    # NEW: Stochastic %K and %D (14-period) — short-term reversal signal
    lowest_low_14k  = low.rolling(14).min()
    highest_high_14k = high.rolling(14).max()
    df["stoch_k"] = 100 * (close - lowest_low_14k) / (highest_high_14k - lowest_low_14k + 1e-9)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # ── Group 3: Volatility & Bands ──────────────────────────────────────────
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low  - close.shift(1)).abs()
    tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    df["atr_pct"]  = atr / (close + 1e-9)
    df["atr_lag1"] = df["atr_pct"].shift(1)

    std20     = close.rolling(20).std()
    upper_bb  = ma20 + (2 * std20)
    lower_bb  = ma20 - (2 * std20)
    df["bb_width"]  = (upper_bb - lower_bb) / (ma20 + 1e-9)
    df["bb_pct_b"]  = (close - lower_bb) / (upper_bb - lower_bb + 1e-9)
    df["volatility_10d"] = close.pct_change().rolling(10).std()

    # NEW: 20-day volatility (longer window to capture sustained vol regimes)
    df["volatility_20d"] = close.pct_change().rolling(20).std()

    # NEW: Intraday High-Low Range % (measures daily trading range)
    df["hl_range_pct"] = (high - low) / (close + 1e-9)

    # ── Group 4: Volume Signals ───────────────────────────────────────────────
    vol_ma10 = volume.rolling(10).mean()
    df["rvol"]      = volume / (vol_ma10 + 1e-9)
    df["vol_spike"] = (volume > (2 * vol_ma10)).astype(float)

    # NEW: OBV Return — On-Balance Volume cumulative % change
    obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
    df["obv_return"] = obv.pct_change(5).fillna(0)

    # NEW: VWAP Ratio — close relative to 10-day estimated VWAP
    typical_price_vol = ((high + low + close) / 3) * volume
    vwap_10 = typical_price_vol.rolling(10).sum() / (volume.rolling(10).sum() + 1e-9)
    df["vwap_ratio"] = close / (vwap_10 + 1e-9)

    # ── Group 5: Price Structure & Gap ───────────────────────────────────────
    # NEW: Gap Open % — overnight gap signal (open vs previous close)
    df["gap_open_pct"] = (open_p - close.shift(1)) / (close.shift(1) + 1e-9) * 100

    df["daily_return"]  = close.pct_change() * 100
    df["log_return"]    = np.log(close / (close.shift(1) + 1e-9))
    df["roc_10"]        = ((close - close.shift(10)) / (close.shift(10) + 1e-9)) * 100

    # ── Group 6: Seasonality ─────────────────────────────────────────────────
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["month"]       = df["Date"].dt.month
    df["quarter"]     = df["Date"].dt.quarter

    # ── Group 7: Lag Return Vectors ──────────────────────────────────────────
    df["close_lag_1_ret"]  = close.pct_change(1)
    df["close_lag_2_ret"]  = close.pct_change(2)
    df["close_lag_3_ret"]  = close.pct_change(3)
    df["close_lag_5_ret"]  = close.pct_change(5)
    df["close_lag_10_ret"] = close.pct_change(10)

    # ── Group 8: Trend Strength & Flow (new in Review 4 revamp) ─────────────
    # ADX(14) — Average Directional Index, 14-period.
    # Reference: Indian Technical Indicators doc — "ADX > 25 confirms trend strength;
    # ADX < 20 indicates ranging market." Standard threshold in Indian equity markets.
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    dm_pos = (high.diff()).where(
        (high.diff() > 0) & (high.diff() > low.diff().abs()), 0.0
    ).fillna(0)
    dm_neg = (low.diff().abs()).where(
        (low.diff().abs() > 0) & (low.diff().abs() > high.diff()), 0.0
    ).fillna(0)
    atr14   = tr.ewm(span=14, adjust=False).mean()
    di_pos  = 100 * dm_pos.ewm(span=14, adjust=False).mean() / (atr14 + 1e-9)
    di_neg  = 100 * dm_neg.ewm(span=14, adjust=False).mean() / (atr14 + 1e-9)
    dx      = (100 * (di_pos - di_neg).abs() / (di_pos + di_neg + 1e-9))
    df["adx_14"] = dx.ewm(span=14, adjust=False).mean()

    # CMF(20) — Chaikin Money Flow, 20-period.
    # Formula: sum(MFV, 20) / sum(Volume, 20)
    # where MFV = ((Close - Low) - (High - Close)) / (High - Low) * Volume
    # Positive CMF → buying pressure; negative → selling pressure.
    hl_range = (high - low).replace(0, 1e-9)
    mfv = ((close - low) - (high - close)) / hl_range * volume
    df["cmf_20"] = mfv.rolling(20).sum() / (volume.rolling(20).sum() + 1e-9)

    # mean_reversion_proxy — 20-day lag-1 return autocorrelation.
    # NOTE: This is an APPROXIMATION of mean-reversion tendency, NOT a true
    # Hurst Exponent (which requires rescaled-range computation over many lags).
    # Interpretation: positive → trending; negative → mean-reverting.
    # Renamed from 'hurst_approx' to avoid misleading reviewers with a stats background.
    log_ret = np.log(close / (close.shift(1) + 1e-9))
    df["mean_reversion_proxy"] = log_ret.rolling(20).apply(
        lambda x: x.autocorr(lag=1) if len(x) > 2 else 0.0, raw=False
    ).fillna(0)

    # ── Targets: 5-Day Horizon Forward Log Returns ───────────────────────────
    # Predict the rolling max-high and min-low over the NEXT 5 trading days.
    # This is the stated project goal: "5-day price band forecast."
    # The rolling window captures the full range the price could reach over the
    # horizon — the high end is the best-case upside, the low end is the
    # worst-case drawdown over 5 days.
    #
    # Why log-return targets (not raw price)?
    #   log(future_max_high / close_t) is stationary and scale-invariant.
    #   We convert back to INR at inference time via: price = close * exp(logret).
    future_max_high = high.rolling(window=5).max().shift(-5)
    future_min_low  = low.rolling(window=5).min().shift(-5)

    df["target_high_logret"] = np.log(future_max_high / (close + 1e-9))
    df["target_low_logret"]  = np.log(future_min_low  / (close + 1e-9))

    return df
