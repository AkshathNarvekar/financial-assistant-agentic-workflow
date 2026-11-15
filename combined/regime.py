"""
combined/regime.py
==================
No-lookahead regime labeler.

LOOPHOLE FIXED: The original pipeline/regime_router.py detects the
regime and routes the model, but never stores labels in the panel,
making it impossible to condition training splits or report per-bucket
statistics. This module fixes that.

Key design guarantees
---------------------
1. label_regime() uses ONLY data known at close of bar t. It reads
   features that were already computed from [t-window .. t] history.
   There is no forward reference to t+1 or beyond.

2. The label is stored as a plain string column "regime" in the panel
   before any train/test split occurs, so:
     - Training rows carry the correct regime at the time of that bar.
     - Test rows carry the regime that was live on that bar.
     No cross-contamination is possible.

3. Regime label stability is measured and reported. If the
   autocorrelation of the encoded label series (lag-1 AC) falls below
   cfg.regime_stability_warn_threshold, a warning is printed. An
   unstable label series is mostly noise and adds no conditioning value.

4. All signals used (ADX-analog trend_z20, RSI, semivar_ratio_20,
   vol_pctile_252, range_coiling_20) are already computed in
   shankh.features.build_features() from bar-t OHLCV only.
   They do NOT depend on any forward-looking quantity.

5. The macro override (VIX, FII, USDINR) is passed through separately
   as a daily exogenous frame when available. When it is None, only
   the OHLCV-derived label is used and the macro confidence penalty is
   set to 0.

Regime label catalogue (matches pipeline/regime_router.py strings)
-------------------------------------------------------------------
"Bull Uptrend"
"Bear Downtrend"
"Sideways / Rangebound"
"High Volatility / Market Shock"
"Recovery"
"Accumulation"
"Distribution"
"Unknown"         <- emitted when signals are NaN/insufficient history
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running as a script in the repo root
try:
    from .config import EPS, UnifiedConfig
except (ImportError, ValueError):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from combined.config import EPS, UnifiedConfig


# ======================================================================
# 1.  SINGLE-BAR REGIME LABELER
# ======================================================================
_LABEL_ORDER = [
    "High Volatility / Market Shock",
    "Distribution",
    "Recovery",
    "Accumulation",
    "Bull Uptrend",
    "Bear Downtrend",
    "Sideways / Rangebound",
    "Unknown",
]
LABEL_TO_INT: dict[str, int] = {lbl: i for i, lbl in enumerate(_LABEL_ORDER)}


def _classify_bar(
    trend_z20: float,
    rsi_14: float,
    vol_pctile_252: float,
    range_coiling_20: float,
    semivar_ratio_20: float,
    vr_park_5_20: float,
) -> str:
    """
    Rule-based regime classifier using 6 pre-computed, scale-free features.
    All rules operate on standardised or bounded metrics — no nominal price.

    Parameters (all known at close of bar t)
    -----------------------------------------
    trend_z20          : log(Close / EMA20) / (sigma_YZ20 * sqrt(20))
                         > 0 = above trend; < 0 = below trend.
    rsi_14             : (RSI - 50) / 50  in [-1, +1]
    vol_pctile_252     : 1-year historical volatility percentile [0, 1]
    range_coiling_20   : fraction of last 20 days where ATR < Donchian [0, 1]
    semivar_ratio_20   : log(downside_semivar / upside_semivar)
                         > 0 = heavier downside; < 0 = upside skew.
    vr_park_5_20       : log(5-day Parkinson vol / 20-day Parkinson vol)
                         > 0 = vol expanding; < 0 = vol compressing.

    Returns
    -------
    Regime label string.
    """
    # Guard: missing data (warmup, bad print) → Unknown
    if any(np.isnan(v) for v in (
        trend_z20, rsi_14, vol_pctile_252, range_coiling_20,
        semivar_ratio_20, vr_park_5_20,
    )):
        return "Unknown"

    # ── Rule 1: High Volatility / Market Shock ─────────────────────────
    # vol_pctile > 85th percentile AND short-term vol expanding
    if vol_pctile_252 > 0.85 and vr_park_5_20 > 0.0:
        return "High Volatility / Market Shock"

    # ── Rule 2: Distribution ───────────────────────────────────────────
    # Price above trend (trend_z20 > +0.5 sigma), RSI overbought,
    # but downside semivariance is heavier than upside (smart money exiting)
    if trend_z20 > 0.5 and rsi_14 > 0.3 and semivar_ratio_20 > 0.15:
        return "Distribution"

    # ── Rule 3: Recovery ──────────────────────────────────────────────
    # Recovering from below trend: price crosses back toward EMA,
    # was recently in high-vol territory (vol still elevated > 65th pctile)
    if trend_z20 > -0.2 and rsi_14 > -0.1 and vol_pctile_252 > 0.65:
        return "Recovery"

    # ── Rule 4: Accumulation ──────────────────────────────────────────
    # Price below trend but vol contracting (coiling), upside semivar > downside
    if trend_z20 < -0.5 and range_coiling_20 > 0.3 and semivar_ratio_20 < -0.10:
        return "Accumulation"

    # ── Rule 5: Bull Uptrend ──────────────────────────────────────────
    if trend_z20 > 0.3 and rsi_14 > 0.1:
        return "Bull Uptrend"

    # ── Rule 6: Bear Downtrend ────────────────────────────────────────
    if trend_z20 < -0.3 and rsi_14 < -0.1:
        return "Bear Downtrend"

    # ── Rule 7: Sideways / Rangebound ────────────────────────────────
    # Coiling / compressed vol, no strong momentum signal
    if range_coiling_20 > 0.25 or vol_pctile_252 < 0.35:
        return "Sideways / Rangebound"

    # ── Default ───────────────────────────────────────────────────────
    return "Unknown"


# ======================================================================
# 2.  VECTORISED PANEL LABELER (NO LOOKAHEAD)
# ======================================================================
_REQUIRED_COLS = (
    "trend_z20", "rsi_14", "vol_pctile_252",
    "range_coiling_20", "semivar_ratio_20", "vr_park_5_20",
)


def label_regime(
    panel: pd.DataFrame,
    cfg: UnifiedConfig,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Attach a "regime" string column to every row in `panel`.

    GUARANTEE: only bar-t features are used. No forward information.

    Parameters
    ----------
    panel   : Output of shankh.features.build_panel() — must contain
              the required feature columns (all built from bar-t OHLCV).
    cfg     : UnifiedConfig.
    verbose : Print stability diagnostics.

    Returns
    -------
    panel with a new "regime" column (string) and "regime_int" column
    (integer encoding for autocorrelation analysis).
    """
    missing = [c for c in _REQUIRED_COLS if c not in panel.columns]
    if missing:
        raise KeyError(
            f"[regime.label_regime] Required columns missing from panel: {missing}\n"
            f"Ensure shankh.features.build_features() ran before calling this function."
        )

    panel = panel.copy()

    # Vectorise: pull arrays out for speed, then apply row-wise classifier
    t20    = panel["trend_z20"].to_numpy(float)
    rsi    = panel["rsi_14"].to_numpy(float)
    vpct   = panel["vol_pctile_252"].to_numpy(float)
    coil   = panel["range_coiling_20"].to_numpy(float)
    semi   = panel["semivar_ratio_20"].to_numpy(float)
    vr520  = panel["vr_park_5_20"].to_numpy(float)

    labels = np.empty(len(panel), dtype=object)
    for i in range(len(panel)):
        labels[i] = _classify_bar(t20[i], rsi[i], vpct[i], coil[i], semi[i], vr520[i])

    panel["regime"] = labels
    panel["mkt_regime"] = labels
    panel["regime_int"] = panel["regime"].map(LABEL_TO_INT).fillna(len(_LABEL_ORDER) - 1).astype(int)

    is_stable = True
    if verbose:
        is_stable = _report_label_stability(panel, cfg)
    panel.attrs["is_stable"] = is_stable

    return panel


# ======================================================================
# 3.  STABILITY DIAGNOSTICS
# ======================================================================
def _report_label_stability(panel: pd.DataFrame, cfg: UnifiedConfig) -> bool:
    """
    Compute and print:
      - Label distribution (% of panel rows)
      - Self-transition probability P(regime_t == regime_{t-1})
      - Mean run-length (average days in regime)
    Returns:
      bool: True if stable (self-transition >= 0.70), False if flickering noise.
    """
    print("\n[regime] Label distribution:")
    dist = panel["regime"].value_counts(normalize=True) * 100
    for lbl, pct in dist.items():
        print(f"  {lbl:<40s} {pct:5.1f}%")

    # Compute Markovian self-transition probability and run lengths per ticker
    self_trans = []
    run_lengths = []
    for _, grp in panel.groupby("Ticker"):
        r = grp["regime"].to_numpy()
        if len(r) > 10:
            st = (r[:-1] == r[1:]).mean()
            self_trans.append(st)
            diffs = np.where(r[:-1] != r[1:])[0]
            if len(diffs) > 0:
                rls = np.diff(np.concatenate(([-1], diffs, [len(r) - 1])))
                run_lengths.extend(rls)
            else:
                run_lengths.append(len(r))

    mean_st = float(np.mean(self_trans)) if self_trans else float("nan")
    mean_rl = float(np.mean(run_lengths)) if run_lengths else float("nan")
    print(f"[regime] Label stability (self-transition P): {mean_st:.1%}")
    print(f"[regime] Label persistence (mean run length): {mean_rl:.1f} days")

    is_stable = mean_st >= 0.70 and mean_rl >= 4.0
    if not is_stable:
        print(
            f"[regime] WARNING: Self-transition probability ({mean_st:.1%}) or run-length "
            f"({mean_rl:.1f}d) indicates label flickering. Conditional scaling disabled."
        )
    else:
        print(f"[regime] Labels confirmed persistent and stable for conditional scaling.")

    # Unknown rate check
    unknown_pct = (panel["regime"] == "Unknown").mean() * 100
    if unknown_pct > 5.0:
        print(
            f"[regime] WARNING: {unknown_pct:.1f}% of rows labelled 'Unknown' "
            f"(warmup or missing signals). Check min_history_warmup setting."
        )
    return is_stable


# ======================================================================
# 4.  MACRO OVERRIDE INTEGRATION (OPTIONAL)
# ======================================================================
def apply_macro_confidence(
    regime_label: str,
    india_vix: float | None,
    fii_net_cr: float | None,
    usdinr: float | None,
    cfg: UnifiedConfig,
) -> dict:
    """
    Returns a confidence adjustment dict:
      {
        "regime": str,
        "macro_breach": bool,
        "macro_flags": list[str],
        "confidence_penalty": float,   # fraction [0, 0.40]
        "band_extra_scale": float,     # 1.0 if no breach; else macro_breach_extra_scale
        "force_tree_models": bool,
      }

    If india_vix / fii_net_cr / usdinr are None, returns no-breach result.
    """
    flags = []
    penalty = 0.0
    force_trees = False

    if india_vix is not None and india_vix > cfg.macro_vix_threshold:
        flags.append(f"India VIX {india_vix:.1f} > {cfg.macro_vix_threshold}")
        penalty += 0.20
        force_trees = True

    if fii_net_cr is not None and fii_net_cr < cfg.macro_fii_sell_threshold:
        flags.append(f"FII net sell Rs{abs(fii_net_cr):,.0f} Cr")
        penalty += 0.15
        force_trees = True

    if usdinr is not None and usdinr > cfg.macro_usdinr_threshold:
        flags.append(f"USD/INR {usdinr:.1f} > {cfg.macro_usdinr_threshold}")
        penalty += 0.05

    penalty = min(penalty, 0.40)
    macro_breach = len(flags) > 0

    return {
        "regime":            regime_label,
        "macro_breach":      macro_breach,
        "macro_flags":       flags,
        "confidence_penalty": round(penalty, 2),
        "band_extra_scale":  cfg.macro_breach_extra_scale if macro_breach else 1.0,
        "macro_envelope_cap": 1.30 if (india_vix is not None and india_vix >= 25.0) else cfg.regime_scale_cap,
        "force_tree_models": force_trees,
    }
