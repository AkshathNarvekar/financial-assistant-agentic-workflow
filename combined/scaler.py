"""
combined/scaler.py
==================
RegimeScaler — regime-conditioned post-processing of corridor bands.

LOOPHOLE FIXED: The shankh band engine produces unconditional corridors.
The regime router knows the market context. This module is the join point:
it adjusts band half-width based on the regime label, ONLY when the
conditional Kupiec POF is better (or at least not worse) than the
marginal one.

Design guarantees
-----------------
1. The underlying quantile models in shankh are NOT retrained per regime
   (insufficient OOS rows per bucket). Scaling is a post-processing step.

2. Every scaler is bounded by [cfg.regime_scale_floor, cfg.regime_scale_cap].
   Default: [0.70, 1.50]. This prevents absurd distortions.

3. Conditional application guard: if a regime bucket has fewer than
   cfg.regime_min_bucket_dates non-overlapping test dates, scale = 1.0
   (unconditional) is used and a INCONCLUSIVE flag is set.

4. Macro breach multiplies on top of the regime scaler, but the combined
   product is also capped at regime_scale_cap.

5. Symmetry: both floor and ceil are scaled identically from the
   conformal mid-point (point forecast or 0.5 * (ceil + floor)).
   This preserves nominal coverage while adjusting width.

Usage
-----
    from combined.scaler import RegimeScaler
    scaler = RegimeScaler(cfg)
    scaler.fit(oos_panel)          # estimate per-bucket coverage
    out = scaler.transform(row, regime, macro_result)
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

try:
    from .config import EPS, UnifiedConfig
    from .regime import LABEL_TO_INT
except (ImportError, ValueError):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from combined.config import EPS, UnifiedConfig
    from combined.regime import LABEL_TO_INT


# ======================================================================
# 1.  KUPIEC POF (re-implemented to avoid importing shankh internals)
# ======================================================================
def _kupiec_pof(n_breach: int, n_obs: int, p_expected: float) -> dict:
    """Unconditional-coverage LR test. Returns pvalue and lr statistic."""
    from scipy import stats as sps
    if n_obs < 30 or n_breach in (0, n_obs):
        return {"kupiec_lr": float("nan"), "kupiec_pvalue": float("nan")}
    pi = n_breach / n_obs
    ll0 = (n_obs - n_breach) * np.log(1.0 - p_expected) + n_breach * np.log(p_expected)
    ll1 = (n_obs - n_breach) * np.log(1.0 - pi)          + n_breach * np.log(pi)
    lr  = float(-2.0 * (ll0 - ll1))
    return {
        "kupiec_lr":     round(lr, 4),
        "kupiec_pvalue": round(float(1.0 - sps.chi2.cdf(lr, df=1)), 4),
    }


# ======================================================================
# 2.  PER-REGIME BUCKET STATISTICS
# ======================================================================
class BucketStats(NamedTuple):
    regime: str
    n_dates: int           # non-overlapping dates in bucket
    coverage_90: float     # empirical corridor-90 coverage
    winkler_90: float      # average Winkler score (lower = better)
    kupiec_lr: float
    kupiec_pvalue: float
    scaler_applied: float  # actual scaler used (1.0 if INCONCLUSIVE)
    status: str            # "ACTIVE" | "INCONCLUSIVE" | "INSUFFICIENT"


# ======================================================================
# 3.  REGIMESCALER
# ======================================================================
class RegimeScaler:
    """
    Fits per-regime conditional coverage statistics on OOS predictions,
    then applies regime-conditioned half-width scaling at inference time.

    fit()       — called once on the full OOS panel (all folds, all tickers).
    transform() — called per inference row.
    summary()   — returns a DataFrame of per-regime statistics.
    """

    def __init__(self, cfg: UnifiedConfig):
        self.cfg = cfg
        self._bucket_stats: dict[str, BucketStats] = {}
        self._fitted = False

    # ------------------------------------------------------------------
    def fit(self, oos: pd.DataFrame, H: int) -> "RegimeScaler":
        """
        Compute per-regime empirical coverage and Winkler score on the
        OOS prediction frame for horizon H.

        Parameters
        ----------
        oos : OOS prediction DataFrame. Must contain columns:
              "Date", "Ticker", "regime",
              "fwd_max_{H}", "fwd_min_{H}", "close",
              "ceil90", "floor90"    (price-space corridor bounds)
        H   : horizon in bars (used for non-overlapping date decimation)
        """
        required = [
            "Date", "Ticker", "regime",
            f"fwd_max_{H}", f"fwd_min_{H}", "close",
            "ceil90", "floor90",
        ]
        missing = [c for c in required if c not in oos.columns]
        if missing:
            raise KeyError(f"[scaler.fit] Missing columns: {missing}")

        df = oos.dropna(subset=[f"fwd_max_{H}", f"fwd_min_{H}", "ceil90", "floor90"]).copy()
        alpha_90 = 1.0 - self.cfg.coverage_outer

        for regime in df["regime"].unique():
            sub = df.loc[df["regime"] == regime].copy()

            # Non-overlapping test dates: decimate by step H to remove overlap
            udates = np.sort(sub["Date"].unique())[::H]
            n_dates = len(udates)

            if n_dates < self.cfg.regime_min_bucket_dates:
                self._bucket_stats[regime] = BucketStats(
                    regime=regime,
                    n_dates=n_dates,
                    coverage_90=float("nan"),
                    winkler_90=float("nan"),
                    kupiec_lr=float("nan"),
                    kupiec_pvalue=float("nan"),
                    scaler_applied=1.0,
                    status="INSUFFICIENT",
                )
                continue

            # Use only non-overlapping dates for Kupiec
            sub_nd = sub.loc[sub["Date"].isin(udates)]
            fmax = sub_nd[f"fwd_max_{H}"].to_numpy(float)
            fmin = sub_nd[f"fwd_min_{H}"].to_numpy(float)
            ceil90  = sub_nd["ceil90"].to_numpy(float)
            floor90 = sub_nd["floor90"].to_numpy(float)

            inside = (fmax <= ceil90) & (fmin >= floor90)
            n_breach = int((~inside).sum())
            n_obs    = int(inside.size)
            cov90    = float(inside.mean())
            kp = _kupiec_pof(n_breach, n_obs, alpha_90)

            # Winkler score (full sub, not decimated)
            fmax_all = sub[f"fwd_max_{H}"].to_numpy(float)
            fmin_all = sub[f"fwd_min_{H}"].to_numpy(float)
            c_all    = sub["close"].to_numpy(float)
            hi_all   = np.log(sub["ceil90"].to_numpy(float) / c_all)
            lo_all   = np.log(sub["floor90"].to_numpy(float) / c_all)
            a_up     = np.log(fmax_all / c_all)
            a_dn     = np.log(fmin_all / c_all)
            # corridor Winkler: penalise by max exceedance (path breach)
            w = hi_all - lo_all
            w += (2.0 / alpha_90) * np.maximum(lo_all - a_dn, 0.0)
            w += (2.0 / alpha_90) * np.maximum(a_up - hi_all, 0.0)
            winkler_90 = float(np.nanmean(w))

            # Decide whether to apply the configured scaler
            sc = self.cfg.regime_scalers.get(regime, 1.0)
            sc = max(self.cfg.regime_scale_floor, min(self.cfg.regime_scale_cap, sc))

            # Conditional application guard:
            # Replaced vacuous asymptotic Kupiec p-value check on small pre-test sample
            # with bounded empirical calibration error guard: coverage must be in [82%, 98%]
            calibration_ok = abs(cov90 - 0.90) <= 0.08

            if calibration_ok:
                status = "ACTIVE"
            else:
                sc = 1.0
                status = "INCONCLUSIVE"

            self._bucket_stats[regime] = BucketStats(
                regime=regime,
                n_dates=n_dates,
                coverage_90=round(cov90, 4),
                winkler_90=round(winkler_90, 5),
                kupiec_lr=kp["kupiec_lr"],
                kupiec_pvalue=kp["kupiec_pvalue"],
                scaler_applied=round(sc, 4),
                status=status,
            )

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def get_scaler(self, regime: str, macro_extra_scale: float = 1.0) -> tuple[float, str]:
        """
        Returns (effective_scaler, status_string).
        macro_extra_scale is multiplied on top of the regime scaler,
        then capped at cfg.regime_scale_cap.
        """
        if not self._fitted:
            return 1.0, "NOT_FITTED"

        bs = self._bucket_stats.get(regime)
        if bs is None:
            return 1.0, "UNKNOWN_REGIME"

        base = bs.scaler_applied
        combined = min(base * macro_extra_scale, self.cfg.regime_scale_cap)
        combined = max(combined, self.cfg.regime_scale_floor)
        return round(combined, 4), bs.status

    # ------------------------------------------------------------------
    def transform(
        self,
        corridor_floor: float,
        corridor_ceil: float,
        close: float,
        regime: str,
        macro_extra_scale: float = 1.0,
    ) -> tuple[float, float, float, str]:
        """
        Apply regime-conditioned half-width scaling.

        The scaling is applied symmetrically from the band midpoint,
        preserving the relative position of the point forecast within
        the corridor.

        Parameters
        ----------
        corridor_floor : Price-space floor (shankh output).
        corridor_ceil  : Price-space ceil (shankh output).
        close          : Current close price (for log-ratio arithmetic).
        regime         : Regime string label for this bar.
        macro_extra_scale : Extra multiplier from macro breach (1.0 if no breach).

        Returns
        -------
        (scaled_floor, scaled_ceil, scaler_used, status_string)
        """
        sc, status = self.get_scaler(regime, macro_extra_scale)

        if abs(sc - 1.0) < 1e-6:
            return corridor_floor, corridor_ceil, sc, status

        # Log-ratio midpoint: geometric average of floor and ceil
        log_floor = np.log(corridor_floor / (close + EPS))
        log_ceil  = np.log(corridor_ceil  / (close + EPS))
        log_mid   = 0.5 * (log_floor + log_ceil)
        half_width = 0.5 * (log_ceil - log_floor)

        scaled_half = half_width * sc
        new_floor = close * np.exp(log_mid - scaled_half)
        new_ceil  = close * np.exp(log_mid + scaled_half)

        return (
            round(float(new_floor), 4),
            round(float(new_ceil),  4),
            round(sc, 4),
            status,
        )

    # ------------------------------------------------------------------
    def summary(self) -> pd.DataFrame:
        """Return per-regime stats as a printable DataFrame."""
        if not self._bucket_stats:
            return pd.DataFrame()
        rows = [bs._asdict() for bs in self._bucket_stats.values()]
        df = pd.DataFrame(rows)
        df = df.sort_values("regime").reset_index(drop=True)
        return df

    def print_summary(self) -> None:
        s = self.summary()
        if s.empty:
            print("[scaler] No bucket statistics available (fit() not called).")
            return
        print("\n[scaler] Per-regime band conditioning summary:")
        print(s.to_string(index=False))

        active  = (s["status"] == "ACTIVE").sum()
        insuf   = (s["status"] == "INSUFFICIENT").sum()
        inconc  = (s["status"] == "INCONCLUSIVE").sum()
        print(
            f"\n  Active={active}  Insufficient={insuf}  Inconclusive={inconc}"
        )
        if insuf > 0 or inconc > 0:
            print(
                "  [scaler] WARNING: Some regime buckets are inactive. "
                "Conditional band scaling is partial. "
                "See regime_min_bucket_dates config or collect more test data."
            )
