"""
pipeline/config.py
==================
Central configuration module for FinAssist-Mini ML Pipeline.
All constants, directory paths, feature column definitions, and feature group mappings live here.

Feature count history:
  Stage 1–3 : 31 features
  Stage 4   : 43 features (added Williams %R, CCI, Stochastic, OBV, VWAP, gap, vol20)
  Review 4  : 46 features (added ADX-14, CMF-20, mean_reversion_proxy)
"""

import os

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

# ─── Directory Paths ───────────────────────────────────────────────────────────
NSE500_DIR = "Data NSE500 26Feb24 without outstanding shares"
MODELS_DIR = "models"
DATA_DIR   = "data"

os.makedirs(MODELS_DIR, exist_ok=True)

# ─── Expanded 45-Feature Set ───────────────────────────────────────────────────
# Stage 4 Expansion: Added Williams %R, CCI, Stochastic %K/%D, OBV Return,
# VWAP Ratio, High-Low Range %, Gap Open %, and 52-Week High/Low Ratio.

FEATURE_COLS = [
    # --- Group 1: Trend (Moving Average Ratios & Crossovers) ---
    "ma5_ratio", "ma10_ratio", "ma20_ratio", "ma50_ratio",
    "ema12_ratio", "ema26_ratio", "ema_crossover",
    "ma5_ma20_cross",       # NEW: Short-term vs medium-term crossover
    "week52_high_ratio",    # NEW: Price relative to 52-week high
    "week52_low_ratio",     # NEW: Price relative to 52-week low

    # --- Group 2: Momentum Oscillators ---
    "macd_line", "macd_signal", "macd_hist", "macd_hist_slope",
    "rsi_val", "rsi_lag1",
    "williams_r",           # NEW: Williams %R oscillator
    "cci_20",               # NEW: Commodity Channel Index (20-period)
    "stoch_k",              # NEW: Stochastic %K
    "stoch_d",              # NEW: Stochastic %D (3-period MA of %K)

    # --- Group 3: Volatility & Bands ---
    "atr_pct", "atr_lag1",
    "bb_width", "bb_pct_b",
    "volatility_10d",
    "hl_range_pct",         # NEW: Daily High-Low Range as % of close (intraday range)
    "volatility_20d",       # NEW: 20-day rolling return std (longer volatility window)

    # --- Group 4: Volume Signals ---
    "rvol", "vol_spike",
    "obv_return",           # NEW: On-Balance Volume % change (volume momentum)
    "vwap_ratio",           # NEW: Close relative to estimated VWAP

    # --- Group 5: Price Structure & Gap ---
    "gap_open_pct",         # NEW: Overnight gap (open vs. prev close)
    "daily_return", "log_return", "roc_10",

    # --- Group 6: Seasonality ---
    "day_of_week", "month", "quarter",

    # --- Group 7: Lag Return Vectors ---
    "close_lag_1_ret", "close_lag_2_ret", "close_lag_3_ret",
    "close_lag_5_ret", "close_lag_10_ret",
    # --- Group 8: Trend Strength & Flow (Review 4 — ADX/CMF/mean-reversion) ---
    "adx_14",               # NEW: Average Directional Index (14). ADX>25=trend; ADX<20=ranging.
    "cmf_20",               # NEW: Chaikin Money Flow (20). Positive=buying; negative=selling.
    "mean_reversion_proxy", # NEW: 20-day lag-1 return autocorrelation (APPROXIMATION of
                            #      mean-reversion tendency, not true Hurst Exponent).
]

# ─── Feature Groups for Ablation Study ────────────────────────────────────────
FEATURE_GROUPS = {
    "Momentum Oscillators": [
        "rsi_val", "rsi_lag1", "macd_line", "macd_signal", "macd_hist",
        "macd_hist_slope", "williams_r", "cci_20", "stoch_k", "stoch_d"
    ],
    "Volatility & Bands": [
        "atr_pct", "atr_lag1", "bb_width", "bb_pct_b",
        "volatility_10d", "volatility_20d", "hl_range_pct"
    ],
    "Volume Signals": [
        "rvol", "vol_spike", "obv_return", "vwap_ratio"
    ],
    "Lag Return Vectors": [
        "close_lag_1_ret", "close_lag_2_ret", "close_lag_3_ret",
        "close_lag_5_ret", "close_lag_10_ret"
    ],
    "Trend & Seasonality": [
        "ma5_ratio", "ma10_ratio", "ma20_ratio", "ma50_ratio",
        "ema12_ratio", "ema26_ratio", "ema_crossover",
        "ma5_ma20_cross", "week52_high_ratio", "week52_low_ratio",
        "day_of_week", "month", "quarter"
    ],
    "Price Structure & Gap": [
        "gap_open_pct", "daily_return", "log_return", "roc_10"
    ],
    "Trend Strength & Flow": [
        "adx_14", "cmf_20", "mean_reversion_proxy"
    ],
}
