# """
# bandforge.features / shankh.features  —  MODULE 1: Feature & Target Engine
# ==========================================================================

# Design contract
# ---------------
# 1.  **Every feature is scale-free.** No feature carries nominal share price,
#     share count, or rupee volume in its units. This allows pooling across
#     large caps and small caps without tree split criteria overfitting to nominal scale.

# 2.  **Every target is volatility-standardised.** Excursions are divided by a normaliser
#     known at time t: scale_H(t) = sigma_YZ20(t) * sqrt(H) [daily log-return units].
#     This eliminates trivial identity memorization (P_t -> P_t).

# 3.  **Strict 14-Feature Orthogonal Roster.** Pruned from 42 legacy features to 14
#     statistically distinct signals across 4 macroeconomic/structural pillars:
#     - Volatility Term Structure (vr_park_20_60, vr_park_5_20, vol_of_vol_20)
#     - Coiling / Squeeze Dynamics (bw_pctile_252, squeeze_days_20)
#     - Directional Momentum & Drift (trend_z20, rsi_14, mkt_breadth_20)
#     - Tail Asymmetry & Liquidity (gap_var_share_20, semivar_ratio_20, turnover_z_60,
#       amihud_z_252, ret_kurt_60, mkt_vol_expansion)

# 4.  **No lookahead anywhere.** Forward extrema are computed via sliding_window_view
#     strictly over the forward window t+1 .. t+H. The trailing H rows are NaN
#     by construction and pruned once globally.

# 5.  **No TA-Lib.** Implemented natively in numpy/pandas for transparent window semantics.
# """

# from pathlib import Path
# from typing import Iterable, Sequence

# import numpy as np
# import pandas as pd
# from numpy.lib.stride_tricks import sliding_window_view

# # Dual package import resolution: supports intra-package and standalone execution
# from shankh.config import EPS, FELLER_RANGE_CONSTANT, TRADING_DAYS, Config

# OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# # Features whose natural domain is already bounded; exempt from winsorisation
# BOUNDED_FEATURES = {
#     "squeeze_days_20",
#     "bw_pctile_252",
#     "gap_var_share_20",
#     "mkt_breadth_20",
#     "rsi_14",
# }


# # ======================================================================
# # 1.  LOADING & ADJUSTMENT
# # ======================================================================
# def load_ohlcv(path: Path | str, adjust: bool = True) -> pd.DataFrame:
#     """
#     Read one ticker CSV into a clean, chronologically sorted OHLCV frame.
#     Preserves raw unadjusted close (Close_unadj) so nominal Rupee turnover
#     and Amihud illiquidity remain invariant to historical stock splits.
#     """
#     df = pd.read_csv(path)
#     df.columns = [str(c).strip() for c in df.columns]
#     lower = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}

#     def pick(*names: str) -> str | None:
#         for n in names:
#             if n in lower:
#                 return lower[n]
#         return None

#     col_date = pick("date", "datetime", "timestamp")
#     if col_date is None:
#         raise ValueError(f"{path}: no Date column found")

#     ren = {col_date: "Date"}
#     for target, names in [
#         ("Open", ("open",)),
#         ("High", ("high",)),
#         ("Low", ("low",)),
#         ("Close", ("close",)),
#         ("Volume", ("volume", "vol")),
#         ("AdjClose", ("adjclose", "adjustedclose")),
#     ]:
#         c = pick(*names)
#         if c is not None:
#             ren[c] = target
#     df = df.rename(columns=ren)

#     missing = [c for c in OHLCV if c not in df.columns]
#     if missing:
#         raise ValueError(f"{path}: missing mandatory columns {missing}")

#     df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
#     for c in OHLCV + (["AdjClose"] if "AdjClose" in df.columns else []):
#         df[c] = pd.to_numeric(df[c], errors="coerce")

#     df = (
#         df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
#         .drop_duplicates(subset="Date", keep="last")
#         .sort_values("Date")
#         .reset_index(drop=True)
#     )

#     df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)

#     # Physical validity constraint: Low <= min(Open, Close) <= max(Open, Close) <= High
#     ok = (
#         (df["High"] >= df["Low"])
#         & (df["Close"] > 0)
#         & (df["Open"] > 0)
#         & (df["Low"] > 0)
#     )
#     df = df.loc[ok].reset_index(drop=True)

#     # Preserve unadjusted close before retroactive corporate action adjustments
#     df["Close_unadj"] = df["Close"].copy()

#     if adjust and "AdjClose" in df.columns:
#         f = (df["AdjClose"] / df["Close"]).replace([np.inf, -np.inf], np.nan).ffill().bfill()
#         f = f.fillna(1.0)
#         for c in ["Open", "High", "Low", "Close"]:
#             df[c] = df[c] * f

#     return df[["Date"] + OHLCV + ["Close_unadj"]].copy()


# # ======================================================================
# # 2.  VOLATILITY & TECHNICAL PRIMITIVES
# # ======================================================================
# def _wilder(s: pd.Series, n: int) -> pd.Series:
#     return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


# def ema(s: pd.Series, n: int) -> pd.Series:
#     return s.ewm(span=n, adjust=False, min_periods=n).mean()


# def rsi(close: pd.Series, n: int) -> pd.Series:
#     d = close.diff()
#     gain = _wilder(d.clip(lower=0.0), n)
#     loss = _wilder((-d).clip(lower=0.0), n)
#     rs = gain / (loss + EPS)
#     return 100.0 - (100.0 / (1.0 + rs))


# def true_range(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
#     pc = c.shift(1)
#     return pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


# def atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
#     return _wilder(true_range(h, l, c), n)


# def rolling_pctile(s: pd.Series, window: int) -> pd.Series:
#     """Percentile rank of current value within its own trailing window."""
#     try:
#         return s.rolling(window, min_periods=window // 2).rank(pct=True)
#     except (AttributeError, TypeError):
#         return s.rolling(window, min_periods=window // 2).apply(
#             lambda x: float((x[:-1] <= x[-1]).mean()), raw=True
#         )


# def consecutive_true(flag: pd.Series) -> pd.Series:
#     """Length of the current run of 1s, reset on every 0."""
#     f = flag.fillna(0.0).astype(float).to_numpy()
#     out = np.zeros_like(f)
#     run = 0.0
#     for i, v in enumerate(f):
#         run = run + 1.0 if v > 0 else 0.0
#         out[i] = run
#     return pd.Series(out, index=flag.index)


# def parkinson_var(h: pd.Series, l: pd.Series, n: int) -> pd.Series:
#     """Extreme-value continuous variance estimator (Parkinson 1980)."""
#     x = np.log(h / l.clip(lower=EPS)) ** 2
#     return (1.0 / (4.0 * np.log(2.0))) * x.rolling(n, min_periods=n).mean()


# def rogers_satchell_var(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
#     """Drift-independent intraday variance estimator (Rogers & Satchell 1991)."""
#     x = (
#         np.log(h / c.clip(lower=EPS)) * np.log(h / o.clip(lower=EPS))
#         + np.log(l / c.clip(lower=EPS)) * np.log(l / o.clip(lower=EPS))
#     )
#     return x.rolling(n, min_periods=n).mean().clip(lower=0.0)


# def yang_zhang_var(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
#     """Overnight-jump aware, drift-independent minimal variance estimator (Yang & Zhang 2000)."""
#     ro = np.log(o / c.shift(1).clip(lower=EPS))      # overnight jump
#     rc = np.log(c / o.clip(lower=EPS))               # open-to-close return
#     v_o = ro.rolling(n, min_periods=n).var(ddof=1)
#     v_c = rc.rolling(n, min_periods=n).var(ddof=1)
#     v_rs = rogers_satchell_var(o, h, l, c, n)
#     k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))
#     return (v_o + k * v_c + (1.0 - k) * v_rs).clip(lower=0.0)


# # ======================================================================
# # 3.  FEATURE CONSTRUCTION (14 ORTHOGONAL SIGNALS)
# # ======================================================================
# def build_features(df_in: pd.DataFrame, cfg: Config) -> pd.DataFrame:
#     """
#     Per-ticker feature block. Produces strictly dimensionless, scale-free metrics.
#     """
#     df = df_in.copy()
#     o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
#     c_raw = df["Close_unadj"] if "Close_unadj" in df.columns else c

#     r1 = np.log(c / c.shift(1).clip(lower=EPS))
#     ro = np.log(o / c.shift(1).clip(lower=EPS))
#     rc = np.log(c / o.clip(lower=EPS))

#     # ---- 1. Volatility Family & Primary Normaliser ----
#     s_p5 = np.sqrt(parkinson_var(h, l, 5))
#     s_p20 = np.sqrt(parkinson_var(h, l, 20))
#     s_p60 = np.sqrt(parkinson_var(h, l, 60))
#     s_yz20 = np.sqrt(yang_zhang_var(o, h, l, c, 20))

#     # Primary normaliser stored for downstream target construction and price-space inversion
#     df["sigma_yz20"] = s_yz20.clip(lower=cfg.vol_floor_daily, upper=cfg.vol_cap_daily)
#     df["sigma_park20_ann"] = (
#         s_p20.clip(lower=cfg.vol_floor_daily, upper=cfg.vol_cap_daily) * np.sqrt(TRADING_DAYS)
#     )

#     # Orthogonal Pillar 1: Volatility Term Structure & Uncertainty
#     df["vr_park_20_60"] = np.log((s_p20 + EPS) / (s_p60 + EPS))
#     df["vr_park_5_20"] = np.log((s_p5 + EPS) / (s_p20 + EPS))
#     df["vol_of_vol_20"] = np.log(s_p5.clip(lower=EPS)).rolling(20, min_periods=20).std(ddof=1)

#     # ---- 2. Compression & Coiling Dynamics (Pillar 2) ----
#     mid = c.rolling(20, min_periods=20).mean()
#     sd = c.rolling(20, min_periods=20).std(ddof=1)
#     bb_u, bb_l = mid + 2.0 * sd, mid - 2.0 * sd
#     bandwidth = (bb_u - bb_l) / (mid + EPS)
#     df["bw_pctile_252"] = rolling_pctile(bandwidth, 252)

#     e20 = ema(c, 20)
#     atr20 = atr(h, l, c, 20)
#     kc_u, kc_l = e20 + 1.5 * atr20, e20 - 1.5 * atr20
#     squeeze = ((bb_l > kc_l) & (bb_u < kc_u)).astype(float)
#     df["squeeze_days_20"] = (consecutive_true(squeeze) / 20.0).clip(upper=1.0)

#     # ---- 3. Directional Momentum & Drift (Pillar 3) ----
#     sig = df["sigma_yz20"]
#     df["trend_z20"] = np.log(c / e20.clip(lower=EPS)) / (sig * np.sqrt(20.0))
#     df["rsi_14"] = (rsi(c, 14) - 50.0) / 50.0

#     # Intermediate return z-score used strictly to assemble cross-sectional breadth
#     df["ret_z_20"] = r1.rolling(20, min_periods=20).sum() / (sig * np.sqrt(20.0))

#     # ---- 4. Tail Risk, Microstructure & Liquidity (Pillar 4) ----
#     gvar = (ro ** 2).rolling(20, min_periods=20).mean()
#     ivar = (rc ** 2).rolling(20, min_periods=20).mean()
#     df["gap_var_share_20"] = gvar / (gvar + ivar + EPS)

#     dn_semi = (r1.clip(upper=0.0) ** 2).rolling(20, min_periods=20).mean()
#     up_semi = (r1.clip(lower=0.0) ** 2).rolling(20, min_periods=20).mean()
#     df["semivar_ratio_20"] = np.log((dn_semi + EPS) / (up_semi + EPS))

#     # Split-invariant Rupee turnover (unadjusted close * volume)
#     turn = np.log1p(c_raw * v)
#     df["turnover_z_60"] = (
#         (turn - turn.rolling(60, min_periods=60).mean())
#         / (turn.rolling(60, min_periods=60).std(ddof=1) + EPS)
#     )

#     amihud = np.log1p(1e9 * r1.abs() / (c_raw * v).clip(lower=1.0))
#     df["amihud_z_252"] = (
#         (amihud - amihud.rolling(252, min_periods=120).mean())
#         / (amihud.rolling(252, min_periods=120).std(ddof=1) + EPS)
#     )

#     df["ret_kurt_60"] = r1.rolling(60, min_periods=60).kurt()

#     if "Close_unadj" in df.columns:
#         df = df.drop(columns=["Close_unadj"])

#     return df


# # 12 per-ticker features + 2 cross-sectional features = exactly 14 features
# PER_TICKER_FEATURES: tuple[str, ...] = (
#     "vr_park_20_60",
#     "vr_park_5_20",
#     "vol_of_vol_20",
#     "bw_pctile_252",
#     "squeeze_days_20",
#     "trend_z20",
#     "rsi_14",
#     "gap_var_share_20",
#     "semivar_ratio_20",
#     "turnover_z_60",
#     "amihud_z_252",
#     "ret_kurt_60",
# )

# CROSS_SECTIONAL_FEATURES: tuple[str, ...] = (
#     "mkt_vol_expansion",
#     "mkt_breadth_20",
# )

# ALL_FEATURES: tuple[str, ...] = PER_TICKER_FEATURES + CROSS_SECTIONAL_FEATURES


# # ======================================================================
# # 4.  TARGETS (VOLATILITY-STANDARDISED PATH REACH)
# # ======================================================================
# def forward_extremum(arr: np.ndarray, H: int, mode: str) -> np.ndarray:
#     """
#     Extremum of arr over the strictly forward window t+1 .. t+H.
#     Excludes session t. Trailing H entries are NaN by construction.
#     """
#     n = arr.shape[0]
#     out = np.full(n, np.nan, dtype=float)
#     if n <= H:
#         return out
#     win = sliding_window_view(arr[1:], H)
#     out[: n - H] = win.max(axis=1) if mode == "max" else win.min(axis=1)
#     return out


# def build_targets(df_in: pd.DataFrame, cfg: Config) -> pd.DataFrame:
#     """Attach the four standardised target families for every horizon H."""
#     df = df_in.copy()
#     c = df["Close"].to_numpy(float)
#     hi = df["High"].to_numpy(float)
#     lo = df["Low"].to_numpy(float)
#     sig = df["sigma_yz20"].to_numpy(float)
#     s_p20 = np.sqrt(parkinson_var(df["High"], df["Low"], 20)).clip(
#         lower=cfg.vol_floor_daily, upper=cfg.vol_cap_daily
#     ).to_numpy(float)

#     for H in cfg.horizons:
#         fmax = forward_extremum(hi, H, "max")
#         fmin = forward_extremum(lo, H, "min")
#         fclose = np.concatenate([c[H:], np.full(H, np.nan)])
#         scale = sig * np.sqrt(H)

#         with np.errstate(divide="ignore", invalid="ignore"):
#             df[f"y_up_{H}"] = np.log(fmax / c) / scale
#             df[f"y_dn_{H}"] = np.log(fmin / c) / scale
#             df[f"y_drift_{H}"] = np.log(fclose / c) / scale

#             # Calibrated dispersion target normalized by Feller constant sqrt(8/pi)
#             # Expectation is centered at 0.0 under standard Brownian diffusion
#             expected_range = FELLER_RANGE_CONSTANT * s_p20 * np.sqrt(H) * c
#             realised_range = fmax - fmin
#             range_floor = np.maximum(cfg.vol_floor_daily * c, EPS)
#             df[f"y_disp_{H}"] = np.log(
#                 np.maximum(realised_range, range_floor) / (expected_range + EPS)
#             )

#         # Scrub numerical infinities to protect tree split calculations
#         for col in (f"y_up_{H}", f"y_dn_{H}", f"y_drift_{H}", f"y_disp_{H}"):
#             df[col] = df[col].replace([np.inf, -np.inf], np.nan)

#         # Retain raw price-level extrema for out-of-sample containment checks
#         df[f"fwd_max_{H}"] = fmax
#         df[f"fwd_min_{H}"] = fmin
#         df[f"fwd_close_{H}"] = fclose
#         df[f"scale_{H}"] = scale

#     return df


# def target_columns(cfg: Config) -> list[str]:
#     cols = []
#     for H in cfg.horizons:
#         cols += [f"y_up_{H}", f"y_dn_{H}", f"y_drift_{H}", f"y_disp_{H}"]
#     return cols


# # ======================================================================
# # 5.  PANEL ASSEMBLY & SANITIZATION
# # ======================================================================
# def add_cross_sectional(master: pd.DataFrame) -> pd.DataFrame:
#     """
#     Date-wise cross-sectional context. All inputs are known at close of session t.
#     """
#     df = master.sort_values(["Date", "Ticker"]).copy()
#     g = df.groupby("Date", observed=True)

#     # Systemic macro market breadth and volatility expansion
#     df["mkt_breadth_20"] = g["ret_z_20"].transform(lambda s: (s > 0).mean())
#     df["mkt_vol_expansion"] = g["vr_park_5_20"].transform("median")

#     # Drop temporary intermediate columns used solely for cross-sectional aggregation
#     if "ret_z_20" in df.columns:
#         df = df.drop(columns=["ret_z_20"])

#     return df


# def sanitize(
#     df: pd.DataFrame,
#     cfg: Config,
#     feature_cols: Iterable[str] = ALL_FEATURES,
# ) -> pd.DataFrame:
#     """Replace non-finite values with NaN and winsorise unbounded features at ±5.0 sigma."""
#     df = df.copy()
#     for col in feature_cols:
#         if col not in df.columns:
#             continue
#         s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
#         if col not in BOUNDED_FEATURES:
#             s = s.clip(lower=-cfg.feature_clip, upper=cfg.feature_clip)
#         df[col] = s
#     return df


# def drop_target_tail(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
#     """
#     Drop rows where the longest horizon target is physically unobserved, once globally.
#     """
#     H = max(cfg.horizons)
#     keep = (
#         df[f"y_up_{H}"].notna()
#         & df[f"y_dn_{H}"].notna()
#         & df[f"y_drift_{H}"].notna()
#     )
#     return df.loc[keep].reset_index(drop=True)


# def build_panel(
#     tickers: Sequence[str],
#     cfg: Config,
#     verbose: bool = True,
# ) -> pd.DataFrame:
#     """
#     End-to-End Module 1 Pipeline:
#     CSVs -> per-ticker features -> targets -> cross-sectional merge -> sanitize -> trimmed panel.
#     """
#     blocks: list[pd.DataFrame] = []
#     for t in tickers:
#         path = cfg.universe_dir / f"{t}.csv"
#         try:
#             raw = load_ohlcv(path, adjust=cfg.price_col_adjust)
#             if len(raw) < cfg.min_rows:
#                 if verbose:
#                     print(f"  [skip] {t}: only {len(raw)} rows < min_rows={cfg.min_rows}")
#                 continue
#             feat = build_features(raw, cfg)
#             tgt = build_targets(feat, cfg)
#             tgt["Ticker"] = t
#             # Drop head rows to clear warmup periods for 252-bar rolling indicators
#             tgt = tgt.iloc[cfg.min_history_warmup :]
#             blocks.append(tgt)
#         except Exception as exc:  # noqa: BLE001
#             if verbose:
#                 print(f"  [skip] {t}: {exc}")

#     if not blocks:
#         raise RuntimeError("No tickers survived Module 1 panel assembly.")

#     master = pd.concat(blocks, ignore_index=True)
#     master = add_cross_sectional(master)
#     master = sanitize(master, cfg)
#     master = drop_target_tail(master, cfg)
#     master = master.sort_values(["Date", "Ticker"]).reset_index(drop=True)

#     if verbose:
#         print(
#             f"[Module 1] panel = {len(master):,} rows x "
#             f"{master['Ticker'].nunique()} tickers | "
#             f"{master['Date'].min().date()} -> {master['Date'].max().date()}"
#         )
#     return master


# # ======================================================================
# # PUBLIC API EXPORTS
# # ======================================================================
# __all__ = [
#     "load_ohlcv",
#     "build_features",
#     "build_targets",
#     "build_panel",
#     "sanitize",
#     "drop_target_tail",
#     "target_columns",
#     "forward_extremum",
#     "ALL_FEATURES",
#     "PER_TICKER_FEATURES",
#     "CROSS_SECTIONAL_FEATURES",
#     "BOUNDED_FEATURES",
#     "OHLCV",
# ]
"""
bandforge.features / shankh.features  —  MODULE 1: Feature & Target Engine
==========================================================================

Design contract
---------------
1.  **Every feature is scale-free.** No feature carries nominal share price,
    share count, or rupee volume in its units. This allows pooling across
    large caps and small caps without tree split criteria overfitting to nominal scale.

2.  **Every target is volatility-standardised.** Excursions are divided by a normaliser
    known at time t: scale_H(t) = sigma_YZ20(t) * sqrt(H) [daily log-return units].
    This eliminates trivial identity memorization (P_t -> P_t).

3.  **Strict 14-Feature Orthogonal Roster (Zero-BB Architecture).**
    All Bollinger Band formulas have been completely purged:
    - Volatility Term Structure: vr_park_20_60, vr_park_5_20, vol_of_vol_20
    - Range Compression & Coiling: vol_pctile_252, range_coiling_20
    - Directional Momentum & Drift: trend_z20, rsi_14, mkt_breadth_20
    - Tail Risk & Liquidity: gap_var_share_20, semivar_ratio_20, turnover_z_60,
      amihud_z_252, ret_kurt_60, mkt_vol_expansion

4.  **No lookahead anywhere.** Forward extrema are computed via sliding_window_view
    strictly over the forward window t+1 .. t+H. The trailing H rows are NaN
    by construction and pruned once globally.

5.  **No TA-Lib.** Implemented natively in numpy/pandas for transparent window semantics.
"""

# shankh

import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# Dual package import resolution: supports intra-package and standalone execution
try:
    from .config import EPS, FELLER_RANGE_CONSTANT, TRADING_DAYS, Config
except (ImportError, ValueError):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shankh.config import EPS, FELLER_RANGE_CONSTANT, TRADING_DAYS, Config

OHLCV = ["Open", "High", "Low", "Close", "Volume"]

# Features whose natural domain is already bounded; exempt from winsorisation
BOUNDED_FEATURES = {
    "range_coiling_20",
    "vol_pctile_252",
    "gap_var_share_20",
    "mkt_breadth_20",
    "rsi_14",
}


# ======================================================================
# 1.  LOADING & ADJUSTMENT
# ======================================================================
def load_ohlcv(path: Path | str, adjust: bool = True) -> pd.DataFrame:
    """
    Read one ticker CSV into a clean, chronologically sorted OHLCV frame.
    Preserves raw unadjusted close (Close_unadj) so nominal Rupee turnover
    and Amihud illiquidity remain invariant to historical stock splits.
    """
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}

    def pick(*names: str) -> str | None:
        for n in names:
            if n in lower:
                return lower[n]
        return None

    col_date = pick("date", "datetime", "timestamp")
    if col_date is None:
        raise ValueError(f"{path}: no Date column found")

    ren = {col_date: "Date"}
    for target, names in [
        ("Open", ("open",)),
        ("High", ("high",)),
        ("Low", ("low",)),
        ("Close", ("close",)),
        ("Volume", ("volume", "vol")),
        ("AdjClose", ("adjclose", "adjustedclose")),
    ]:
        c = pick(*names)
        if c is not None:
            ren[c] = target
    df = df.rename(columns=ren)

    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing mandatory columns {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in OHLCV + (["AdjClose"] if "AdjClose" in df.columns else []):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = (
        df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
        .drop_duplicates(subset="Date", keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)

    # Physical validity constraint: Low <= min(Open, Close) <= max(Open, Close) <= High
    ok = (
        (df["High"] >= df["Low"])
        & (df["Close"] > 0)
        & (df["Open"] > 0)
        & (df["Low"] > 0)
    )
    df = df.loc[ok].reset_index(drop=True)

    # Preserve unadjusted close before retroactive corporate action adjustments
    df["Close_unadj"] = df["Close"].copy()

    if adjust and "AdjClose" in df.columns:
        f = (df["AdjClose"] / df["Close"]).replace([np.inf, -np.inf], np.nan).ffill().bfill()
        f = f.fillna(1.0)
        for c in ["Open", "High", "Low", "Close"]:
            df[c] = df[c] * f

    return df[["Date"] + OHLCV + ["Close_unadj"]].copy()


# ======================================================================
# 2.  VOLATILITY & TECHNICAL PRIMITIVES
# ======================================================================
def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    gain = _wilder(d.clip(lower=0.0), n)
    loss = _wilder((-d).clip(lower=0.0), n)
    rs = gain / (loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def true_range(h: pd.Series, l: pd.Series, c: pd.Series) -> pd.Series:
    pc = c.shift(1)
    return pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
    return _wilder(true_range(h, l, c), n)


def rolling_pctile(s: pd.Series, window: int) -> pd.Series:
    """Percentile rank of current value within its own trailing window."""
    try:
        return s.rolling(window, min_periods=window // 2).rank(pct=True)
    except (AttributeError, TypeError):
        return s.rolling(window, min_periods=window // 2).apply(
            lambda x: float((x[:-1] <= x[-1]).mean()), raw=True
        )


def consecutive_true(flag: pd.Series) -> pd.Series:
    """Length of the current run of 1s, reset on every 0."""
    f = flag.fillna(0.0).astype(float).to_numpy()
    out = np.zeros_like(f)
    run = 0.0
    for i, v in enumerate(f):
        run = run + 1.0 if v > 0 else 0.0
        out[i] = run
    return pd.Series(out, index=flag.index)


def parkinson_var(h: pd.Series, l: pd.Series, n: int) -> pd.Series:
    """Extreme-value continuous variance estimator (Parkinson 1980)."""
    x = np.log(h / l.clip(lower=EPS)) ** 2
    return (1.0 / (4.0 * np.log(2.0))) * x.rolling(n, min_periods=n).mean()


def rogers_satchell_var(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
    """Drift-independent intraday variance estimator (Rogers & Satchell 1991)."""
    x = (
        np.log(h / c.clip(lower=EPS)) * np.log(h / o.clip(lower=EPS))
        + np.log(l / c.clip(lower=EPS)) * np.log(l / o.clip(lower=EPS))
    )
    return x.rolling(n, min_periods=n).mean().clip(lower=0.0)


def yang_zhang_var(o: pd.Series, h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
    """Overnight-jump aware, drift-independent minimal variance estimator (Yang & Zhang 2000)."""
    ro = np.log(o / c.shift(1).clip(lower=EPS))      # overnight jump
    rc = np.log(c / o.clip(lower=EPS))               # open-to-close return
    v_o = ro.rolling(n, min_periods=n).var(ddof=1)
    v_c = rc.rolling(n, min_periods=n).var(ddof=1)
    v_rs = rogers_satchell_var(o, h, l, c, n)
    k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))
    return (v_o + k * v_c + (1.0 - k) * v_rs).clip(lower=0.0)


# ======================================================================
# 3.  FEATURE CONSTRUCTION (14 ORTHOGONAL SIGNALS — ZERO BB)
# ======================================================================
def build_features(df_in: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Per-ticker feature block. Produces strictly dimensionless, scale-free metrics.
    Completely independent of Bollinger Bands.
    """
    df = df_in.copy()
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]
    c_raw = df["Close_unadj"] if "Close_unadj" in df.columns else c

    r1 = np.log(c / c.shift(1).clip(lower=EPS))
    ro = np.log(o / c.shift(1).clip(lower=EPS))
    rc = np.log(c / o.clip(lower=EPS))

    # ---- 1. Volatility Family & Primary Normaliser (Pillar 1) ----
    s_p5 = np.sqrt(parkinson_var(h, l, 5))
    s_p20 = np.sqrt(parkinson_var(h, l, 20))
    s_p60 = np.sqrt(parkinson_var(h, l, 60))
    s_yz20 = np.sqrt(yang_zhang_var(o, h, l, c, 20))

    # Primary normaliser stored for downstream target construction and price-space inversion
    df["sigma_yz20"] = s_yz20.clip(lower=cfg.vol_floor_daily, upper=cfg.vol_cap_daily)
    df["sigma_park20_ann"] = (
        s_p20.clip(lower=cfg.vol_floor_daily, upper=cfg.vol_cap_daily) * np.sqrt(TRADING_DAYS)
    )

    df["vr_park_20_60"] = np.log((s_p20 + EPS) / (s_p60 + EPS))
    df["vr_park_5_20"] = np.log((s_p5 + EPS) / (s_p20 + EPS))
    df["vol_of_vol_20"] = np.log(s_p5.clip(lower=EPS)).rolling(20, min_periods=20).std(ddof=1)

    # ---- 2. Range Compression & Diffusion Coiling (Pillar 2: Zero-BB) ----
    # Replaces bw_pctile_252: 1-year historical compression using Yang-Zhang diffusion
    df["vol_pctile_252"] = rolling_pctile(df["sigma_yz20"], 252)

    # Replaces squeeze_days_20: True Range contracted inside 20-day Donchian Channel
    atr10 = atr(h, l, c, 10)
    donchian_range20 = (h.rolling(20, min_periods=20).max() - l.rolling(20, min_periods=20).min()).clip(lower=EPS)
    coiling_flag = (atr10 < 0.35 * donchian_range20).astype(float)
    df["range_coiling_20"] = (consecutive_true(coiling_flag) / 20.0).clip(upper=1.0)

    # ---- 3. Directional Momentum & Drift (Pillar 3) ----
    e20 = ema(c, 20)
    sig = df["sigma_yz20"]
    df["trend_z20"] = np.log(c / e20.clip(lower=EPS)) / (sig * np.sqrt(20.0))
    df["rsi_14"] = (rsi(c, 14) - 50.0) / 50.0

    # Intermediate return z-score used strictly to assemble cross-sectional breadth
    df["ret_z_20"] = r1.rolling(20, min_periods=20).sum() / (sig * np.sqrt(20.0))

    # ---- 4. Tail Risk, Microstructure & Liquidity (Pillar 4) ----
    gvar = (ro ** 2).rolling(20, min_periods=20).mean()
    ivar = (rc ** 2).rolling(20, min_periods=20).mean()
    df["gap_var_share_20"] = gvar / (gvar + ivar + EPS)

    dn_semi = (r1.clip(upper=0.0) ** 2).rolling(20, min_periods=20).mean()
    up_semi = (r1.clip(lower=0.0) ** 2).rolling(20, min_periods=20).mean()
    df["semivar_ratio_20"] = np.log((dn_semi + EPS) / (up_semi + EPS))

    # Split-invariant Rupee turnover (unadjusted close * volume)
    turn = np.log1p(c_raw * v)
    df["turnover_z_60"] = (
        (turn - turn.rolling(60, min_periods=60).mean())
        / (turn.rolling(60, min_periods=60).std(ddof=1) + EPS)
    )

    amihud = np.log1p(1e9 * r1.abs() / (c_raw * v).clip(lower=1.0))
    df["amihud_z_252"] = (
        (amihud - amihud.rolling(252, min_periods=120).mean())
        / (amihud.rolling(252, min_periods=120).std(ddof=1) + EPS)
    )

    df["ret_kurt_60"] = r1.rolling(60, min_periods=60).kurt()

    if "Close_unadj" in df.columns:
        df = df.drop(columns=["Close_unadj"])

    return df


# 12 per-ticker features + 2 cross-sectional features = exactly 14 features
PER_TICKER_FEATURES: tuple[str, ...] = (
    "vr_park_20_60",
    "vr_park_5_20",
    "vol_of_vol_20",
    "vol_pctile_252",
    "range_coiling_20",
    "trend_z20",
    "rsi_14",
    "gap_var_share_20",
    "semivar_ratio_20",
    "turnover_z_60",
    "amihud_z_252",
    "ret_kurt_60",
)

CROSS_SECTIONAL_FEATURES: tuple[str, ...] = (
    "mkt_vol_expansion",
    "mkt_breadth_20",
)

ALL_FEATURES: tuple[str, ...] = PER_TICKER_FEATURES + CROSS_SECTIONAL_FEATURES


# ======================================================================
# 4.  TARGETS (VOLATILITY-STANDARDISED PATH REACH)
# ======================================================================
def forward_extremum(arr: np.ndarray, H: int, mode: str) -> np.ndarray:
    """
    Extremum of arr over the strictly forward window t+1 .. t+H.
    Excludes session t. Trailing H entries are NaN by construction.
    """
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=float)
    if n <= H:
        return out
    win = sliding_window_view(arr[1:], H)
    out[: n - H] = win.max(axis=1) if mode == "max" else win.min(axis=1)
    return out


def build_targets(df_in: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Attach the four standardised target families for every horizon H."""
    df = df_in.copy()
    c = df["Close"].to_numpy(float)
    hi = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    sig = df["sigma_yz20"].to_numpy(float)
    s_p20 = np.sqrt(parkinson_var(df["High"], df["Low"], 20)).clip(
        lower=cfg.vol_floor_daily, upper=cfg.vol_cap_daily
    ).to_numpy(float)

    for H in cfg.horizons:
        fmax = forward_extremum(hi, H, "max")
        fmin = forward_extremum(lo, H, "min")
        fclose = np.concatenate([c[H:], np.full(H, np.nan)])
        scale = sig * np.sqrt(H)

        with np.errstate(divide="ignore", invalid="ignore"):
            df[f"y_up_{H}"] = np.log(fmax / c) / scale
            df[f"y_dn_{H}"] = np.log(fmin / c) / scale
            df[f"y_drift_{H}"] = np.log(fclose / c) / scale

            # Calibrated dispersion target normalized by Feller constant sqrt(8/pi)
            expected_range = FELLER_RANGE_CONSTANT * s_p20 * np.sqrt(H) * c
            realised_range = fmax - fmin
            range_floor = np.maximum(cfg.vol_floor_daily * c, EPS)
            df[f"y_disp_{H}"] = np.log(
                np.maximum(realised_range, range_floor) / (expected_range + EPS)
            )

        for col in (f"y_up_{H}", f"y_dn_{H}", f"y_drift_{H}", f"y_disp_{H}"):
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)

        df[f"fwd_max_{H}"] = fmax
        df[f"fwd_min_{H}"] = fmin
        df[f"fwd_close_{H}"] = fclose
        df[f"scale_{H}"] = scale

    return df


def target_columns(cfg: Config) -> list[str]:
    cols = []
    for H in cfg.horizons:
        cols += [f"y_up_{H}", f"y_dn_{H}", f"y_drift_{H}", f"y_disp_{H}"]
    return cols


# ======================================================================
# 5.  PANEL ASSEMBLY & SANITIZATION
# ======================================================================
def add_cross_sectional(master: pd.DataFrame) -> pd.DataFrame:
    """
    Date-wise cross-sectional context. All inputs are known at close of session t.
    """
    df = master.sort_values(["Date", "Ticker"]).copy()
    g = df.groupby("Date", observed=True)

    df["mkt_breadth_20"] = g["ret_z_20"].transform(lambda s: (s > 0).mean())
    df["mkt_vol_expansion"] = g["vr_park_5_20"].transform("median")

    if "ret_z_20" in df.columns:
        df = df.drop(columns=["ret_z_20"])

    return df


def sanitize(
    df: pd.DataFrame,
    cfg: Config,
    feature_cols: Iterable[str] = ALL_FEATURES,
) -> pd.DataFrame:
    """Replace non-finite values with NaN and winsorise unbounded features at ±5.0 sigma."""
    df = df.copy()
    for col in feature_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if col not in BOUNDED_FEATURES:
            s = s.clip(lower=-cfg.feature_clip, upper=cfg.feature_clip)
        df[col] = s
    return df


def drop_target_tail(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Drop rows where the longest horizon target is physically unobserved, once globally.
    """
    H = max(cfg.horizons)
    keep = (
        df[f"y_up_{H}"].notna()
        & df[f"y_dn_{H}"].notna()
        & df[f"y_drift_{H}"].notna()
    )
    return df.loc[keep].reset_index(drop=True)


def build_panel(
    tickers: Sequence[str],
    cfg: Config,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    End-to-End Module 1 Pipeline:
    CSVs -> per-ticker features -> targets -> cross-sectional merge -> sanitize -> trimmed panel.
    """
    blocks: list[pd.DataFrame] = []
    for t in tickers:
        path = cfg.universe_dir / f"{t}.csv"
        try:
            raw = load_ohlcv(path, adjust=cfg.price_col_adjust)
            if len(raw) < cfg.min_rows:
                if verbose:
                    print(f"  [skip] {t}: only {len(raw)} rows < min_rows={cfg.min_rows}")
                continue
            feat = build_features(raw, cfg)
            tgt = build_targets(feat, cfg)
            tgt["Ticker"] = t
            tgt = tgt.iloc[cfg.min_history_warmup :]
            blocks.append(tgt)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  [skip] {t}: {exc}")

    if not blocks:
        raise RuntimeError("No tickers survived Module 1 panel assembly.")

    master = pd.concat(blocks, ignore_index=True)
    master = add_cross_sectional(master)
    master = sanitize(master, cfg)
    master = drop_target_tail(master, cfg)
    master = master.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    if verbose:
        print(
            f"[Module 1] panel = {len(master):,} rows x "
            f"{master['Ticker'].nunique()} tickers | "
            f"{master['Date'].min().date()} -> {master['Date'].max().date()}"
        )
    return master


# ======================================================================
# PUBLIC API EXPORTS
# ======================================================================
__all__ = [
    "load_ohlcv",
    "build_features",
    "build_targets",
    "build_panel",
    "sanitize",
    "drop_target_tail",
    "target_columns",
    "forward_extremum",
    "ALL_FEATURES",
    "PER_TICKER_FEATURES",
    "CROSS_SECTIONAL_FEATURES",
    "BOUNDED_FEATURES",
    "OHLCV",
]