"""
combined/evaluate.py
====================
Per-regime Kupiec POF + Winkler scorecard.

LOOPHOLE FIXED: shankh.evaluate.build_scorecard() computes marginal
(averaged over all test dates) Winkler and coverage. It cannot show
whether the regime-conditioned band improves conditional coverage.
This module adds per-regime breakdown.

What this answers
-----------------
"Does the scaled band achieve better coverage in High Volatility periods
than the unconditional band, and is the difference statistically
distinguishable from sampling noise?"

Outputs
-------
1. Per-horizon, per-regime table:
   - n_dates (non-overlapping)
   - empirical coverage (unconditional & scaled)
   - Winkler score (unconditional & scaled)
   - DeltaWinkler (scaled minus unconditional; < 0 means scaling helped)
   - Kupiec POF on unconditional band
   - Kupiec POF on scaled band
   - VERDICT: IMPROVED / NO_CHANGE / WORSE / INSUFFICIENT_DATA

2. ATR baseline comparison:
   "Is the regime scaler doing anything that a simple 2x ATR band
    couldn't already do?" Measured as DeltaWinkler between regime-scaled
    corridor vs. 2x static ATR band at matched coverage.

3. Marginal scorecard (shankh's original, re-computed for consistency).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

try:
    from .config import EPS, UnifiedConfig
except (ImportError, ValueError):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from combined.config import EPS, UnifiedConfig


# ======================================================================
# 1.  PRIMITIVES (no external dependency on shankh.evaluate)
# ======================================================================
def _winkler(y_lo: np.ndarray, y_hi: np.ndarray, actual: np.ndarray, alpha: float) -> float:
    """Proper interval score: width + breach penalties. Lower is better."""
    w = y_hi - y_lo
    w += (2.0 / alpha) * np.maximum(y_lo - actual, 0.0)
    w += (2.0 / alpha) * np.maximum(actual - y_hi, 0.0)
    return float(np.nanmean(w))


def _kupiec(n_breach: int, n_obs: int, p_expected: float) -> dict:
    if n_obs < 30 or n_breach in (0, n_obs):
        return {"kupiec_lr": float("nan"), "kupiec_pvalue": float("nan")}
    pi  = n_breach / n_obs
    ll0 = (n_obs - n_breach) * np.log(1.0 - p_expected) + n_breach * np.log(p_expected)
    ll1 = (n_obs - n_breach) * np.log(1.0 - pi)          + n_breach * np.log(pi)
    lr  = float(-2.0 * (ll0 - ll1))
    return {
        "kupiec_lr":     round(lr, 4),
        "kupiec_pvalue": round(float(1.0 - sps.chi2.cdf(lr, df=1)), 4),
    }


def _nw_se(x: np.ndarray, lag: int) -> float:
    """Newey-West HAC standard error."""
    x = x[np.isfinite(x)]
    T = x.size
    if T < 5:
        return float("nan")
    d = x - x.mean()
    s = float(d @ d) / T
    for k in range(1, max(1, lag) + 1):
        if k >= T:
            break
        cov = float(d[k:] @ d[:-k]) / T
        s  += 2.0 * (1.0 - k / (lag + 1.0)) * cov
    return float(np.sqrt(max(s, 1e-18) / T))


# ======================================================================
# 2.  PER-REGIME SCORING FOR ONE HORIZON
# ======================================================================
def score_by_regime(
    oos: pd.DataFrame,
    H: int,
    cfg: UnifiedConfig,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    For each regime bucket in `oos`, compute:
      - empirical corridor-90 coverage (unconditional and scaled)
      - Winkler-90 (unconditional and scaled)
      - DeltaWinkler
      - Kupiec POF
      - Verdict

    Required OOS columns
    --------------------
    "Date", "Ticker", "regime",
    "close", f"fwd_max_{H}", f"fwd_min_{H}",
    "ceil90", "floor90",             ← unconditional shankh output
    "ceil90_scaled", "floor90_scaled" ← from combined pipeline
    (if scaled columns absent, only unconditional stats are reported)

    Returns
    -------
    DataFrame with one row per regime.
    """
    required_base = [
        "Date", "Ticker", "regime", "close",
        f"fwd_max_{H}", f"fwd_min_{H}",
        "ceil90", "floor90",
    ]
    missing = [c for c in required_base if c not in oos.columns]
    if missing:
        raise KeyError(f"[evaluate.score_by_regime] Missing columns: {missing}")

    has_scaled = ("ceil90_scaled" in oos.columns and "floor90_scaled" in oos.columns)
    alpha_90   = 1.0 - cfg.coverage_outer

    df = oos.dropna(subset=[f"fwd_max_{H}", f"fwd_min_{H}", "ceil90", "floor90"]).copy()
    rows = []

    regimes = sorted(df["regime"].unique())
    for regime in regimes:
        sub = df.loc[df["regime"] == regime].copy()

        # Non-overlapping dates for Kupiec
        udates  = np.sort(sub["Date"].unique())[::H]
        n_dates = len(udates)
        sub_nd  = sub.loc[sub["Date"].isin(udates)]

        if n_dates < 10:
            rows.append({
                "regime": regime,
                "n_dates": n_dates,
                "verdict": "INSUFFICIENT_DATA",
            })
            continue

        c    = sub["close"].to_numpy(float)
        fmax = sub[f"fwd_max_{H}"].to_numpy(float)
        fmin = sub[f"fwd_min_{H}"].to_numpy(float)

        # Log-ratio space (comparable across stocks)
        a_up    = np.log(fmax / (c + EPS))
        a_dn    = np.log(fmin / (c + EPS))
        hi_unc  = np.log(sub["ceil90"].to_numpy(float)  / (c + EPS))
        lo_unc  = np.log(sub["floor90"].to_numpy(float) / (c + EPS))

        # Kupiec on non-overlapping subset
        fmax_nd  = sub_nd[f"fwd_max_{H}"].to_numpy(float)
        fmin_nd  = sub_nd[f"fwd_min_{H}"].to_numpy(float)
        ceil_nd  = sub_nd["ceil90"].to_numpy(float)
        floor_nd = sub_nd["floor90"].to_numpy(float)
        inside_unc = (fmax_nd <= ceil_nd) & (fmin_nd >= floor_nd)
        cov_unc  = float(inside_unc.mean())
        kp_unc   = _kupiec(int((~inside_unc).sum()), int(inside_unc.size), alpha_90)
        wink_unc = _winkler(lo_unc, hi_unc, np.maximum(a_up, a_dn), alpha_90)

        rec: dict = {
            "regime":         regime,
            "n_dates":        n_dates,
            "n_rows":         len(sub),
            "coverage_90_unc": round(cov_unc, 4),
            "winkler_90_unc":  round(wink_unc, 5),
            "kupiec_lr_unc":   kp_unc["kupiec_lr"],
            "kupiec_pv_unc":   kp_unc["kupiec_pvalue"],
        }

        # ── Scaled comparison ──────────────────────────────────────────
        if has_scaled:
            hi_sc  = np.log(sub["ceil90_scaled"].to_numpy(float)  / (c + EPS))
            lo_sc  = np.log(sub["floor90_scaled"].to_numpy(float) / (c + EPS))
            ceil_sc_nd  = sub_nd["ceil90_scaled"].to_numpy(float)
            floor_sc_nd = sub_nd["floor90_scaled"].to_numpy(float)
            inside_sc = (fmax_nd <= ceil_sc_nd) & (fmin_nd >= floor_sc_nd)
            cov_sc    = float(inside_sc.mean())
            kp_sc     = _kupiec(int((~inside_sc).sum()), int(inside_sc.size), alpha_90)
            wink_sc   = _winkler(lo_sc, hi_sc, np.maximum(a_up, a_dn), alpha_90)
            delta_w   = wink_sc - wink_unc

            # Bootstrap CI on DeltaWinkler (block bootstrap, block=H)
            diffs = (
                (hi_sc - lo_sc + (2/alpha_90) * (np.maximum(lo_sc - a_dn, 0) + np.maximum(a_up - hi_sc, 0)))
                - (hi_unc - lo_unc + (2/alpha_90) * (np.maximum(lo_unc - a_dn, 0) + np.maximum(a_up - hi_unc, 0)))
            )
            # Newey-West SE for overlapping series
            se_dw = _nw_se(diffs, lag=max(1, H - 1))
            ci_lo = delta_w - 1.96 * se_dw
            ci_hi = delta_w + 1.96 * se_dw

            if delta_w < 0 and ci_hi < 0:
                verdict = "IMPROVED"          # scaling statistically helps
            elif delta_w > 0 and ci_lo > 0:
                verdict = "WORSE"             # scaling statistically hurts
            else:
                verdict = "NO_CHANGE"         # CI spans zero

            rec.update({
                "coverage_90_sc": round(cov_sc, 4),
                "winkler_90_sc":  round(wink_sc, 5),
                "delta_winkler":  round(delta_w, 5),
                "delta_winkler_ci": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
                "kupiec_lr_sc":   kp_sc["kupiec_lr"],
                "kupiec_pv_sc":   kp_sc["kupiec_pvalue"],
                "verdict":        verdict,
            })
        else:
            rec["verdict"] = "NO_SCALED_OUTPUT"

        rows.append(rec)

    result = pd.DataFrame(rows)
    if verbose:
        _print_regime_table(result, H)
    return result


# ======================================================================
# 3.  ATR BASELINE COMPARISON
# ======================================================================
def compare_atr_baseline(
    oos: pd.DataFrame,
    H: int,
    cfg: UnifiedConfig,
    atr_multiplier: float = 2.0,
    verbose: bool = True,
) -> dict:
    """
    Computes DeltaWinkler between the (scaled) corridor and a simple
    static 2x ATR band at matched nominal coverage.

    This is the sanity check: if the regime layer merely replicates
    what 2x ATR already does (widen when ATR is high, narrow when low),
    DeltaWinkler should be ~0.

    Required columns: "sigma_yz20" (the YZ20 vol normaliser from shankh
    features, already in the panel).
    """
    if "sigma_yz20" not in oos.columns:
        return {"error": "sigma_yz20 not in OOS frame; cannot compute ATR baseline"}

    df  = oos.dropna(subset=[f"fwd_max_{H}", f"fwd_min_{H}", "sigma_yz20"]).copy()
    c   = df["close"].to_numpy(float)
    atr = df["sigma_yz20"].to_numpy(float) * np.sqrt(H) * atr_multiplier
    alpha = 1.0 - cfg.coverage_outer

    atr_ceil  = np.log1p(atr)    # log-return ceiling
    atr_floor = np.log1p(-atr.clip(max=0.99) )

    fmax = df[f"fwd_max_{H}"].to_numpy(float)
    fmin = df[f"fwd_min_{H}"].to_numpy(float)
    a_up = np.log(fmax / (c + EPS))
    a_dn = np.log(fmin / (c + EPS))
    # Use path breach target (max of upside/downside exceedance)
    actual = np.where(np.abs(a_up) > np.abs(a_dn), a_up, a_dn)

    wink_atr = _winkler(atr_floor, atr_ceil, actual, alpha)

    result = {
        "atr_multiplier":   atr_multiplier,
        "winkler_atr_2xATR": round(wink_atr, 5),
    }

    if "ceil90_scaled" in df.columns and "floor90_scaled" in df.columns:
        hi_sc = np.log(df["ceil90_scaled"].to_numpy(float)  / (c + EPS))
        lo_sc = np.log(df["floor90_scaled"].to_numpy(float) / (c + EPS))
        wink_sc = _winkler(lo_sc, hi_sc, actual, alpha)
        delta   = wink_sc - wink_atr
        result["winkler_scaled_corridor"] = round(wink_sc, 5)
        result["delta_vs_atr_baseline"]   = round(delta, 5)
        result["note"] = (
            "Negative DeltaWinkler means the scaled corridor beats the 2x ATR band. "
            "DeltaWinkler near 0 means the regime scaling adds nothing beyond ATR."
        )

    if verbose:
        print(f"\n[evaluate] ATR baseline comparison (H={H}):")
        for k, v in result.items():
            if k != "note":
                print(f"  {k}: {v}")
        if "note" in result:
            print(f"  note: {result['note']}")

    return result


# ======================================================================
# 4.  CONFORMAL BASELINE (b1c) & BBC DECOUPLING AUDIT
# ======================================================================
def compare_b1c_baseline(
    oos: pd.DataFrame,
    H: int,
    cfg: UnifiedConfig,
    verbose: bool = True,
) -> dict:
    """
    Benchmarks regime-scaled corridor vs shankh's conformalized baseline (b1c)
    at matched nominal coverage.
    """
    need = [f"fwd_max_{H}", f"fwd_min_{H}", "close", "b1c_ceil90", "b1c_floor90"]
    if not all(c in oos.columns for c in need):
        return {"note": "b1c baseline columns not in OOS frame; skipping matched-coverage b1c benchmark."}

    df = oos.dropna(subset=need).copy()
    c = df["close"].to_numpy(float)
    fmax = df[f"fwd_max_{H}"].to_numpy(float)
    fmin = df[f"fwd_min_{H}"].to_numpy(float)
    a_up = np.log(fmax / (c + EPS))
    a_dn = np.log(fmin / (c + EPS))
    actual = np.where(np.abs(a_up) > np.abs(a_dn), a_up, a_dn)
    alpha = 1.0 - cfg.coverage_outer

    b1c_hi = np.log(df["b1c_ceil90"].to_numpy(float) / (c + EPS))
    b1c_lo = np.log(df["b1c_floor90"].to_numpy(float) / (c + EPS))
    wink_b1c = _winkler(b1c_lo, b1c_hi, actual, alpha)

    res = {
        "horizon": H,
        "winkler_b1c": round(wink_b1c, 5),
    }

    if "ceil90_scaled" in df.columns and "floor90_scaled" in df.columns:
        sc_hi = np.log(df["ceil90_scaled"].to_numpy(float) / (c + EPS))
        sc_lo = np.log(df["floor90_scaled"].to_numpy(float) / (c + EPS))
        wink_sc = _winkler(sc_lo, sc_hi, actual, alpha)
        delta_vs_b1c = wink_sc - wink_b1c
        res["winkler_scaled"] = round(wink_sc, 5)
        res["delta_winkler_vs_b1c"] = round(delta_vs_b1c, 5)
        res["verdict_vs_b1c"] = "BEATS_B1C" if delta_vs_b1c < 0 else "TRAILS_B1C"
        res["note"] = (
            "Negative delta means regime-scaled corridor achieves lower (better) "
            "Winkler score than the conformalized baseline at matched coverage."
        )

    if verbose:
        print(f"\n[evaluate] Conformal baseline b1c comparison (H={H}):")
        for k, v in res.items():
            if k != "note":
                print(f"  {k}: {v}")

    return res


def run_bbc_audit(
    oos: pd.DataFrame,
    H: int,
    verbose: bool = True,
) -> dict:
    """Executes Bollinger Band Decoupling Audit (shankh.bbc)."""
    try:
        from shankh.bbc import print_bb_correlation
        return print_bb_correlation(oos, H=H)
    except Exception as e:
        return {"error": str(e)}


# ======================================================================
# 5.  FULL SCORECARD
# ======================================================================
def build_regime_scorecard(
    oos: dict[int, pd.DataFrame],
    cfg: UnifiedConfig,
    verbose: bool = True,
) -> dict[int, pd.DataFrame]:
    """
    Run per-regime scoring, baseline comparisons, and BBC audit for every configured horizon.
    """
    import json
    dirs = cfg.dirs()
    scores = {}
    for H in cfg.horizons:
        if H not in oos:
            continue
        df = score_by_regime(oos[H], H, cfg, verbose=verbose)
        path = dirs["eval"] / f"regime_scorecard_h{H}.csv"
        df.to_csv(path, index=False)
        if verbose:
            print(f"[evaluate] Regime scorecard H={H} saved -> {path}")

        # ATR Baseline
        atr_result = compare_atr_baseline(oos[H], H, cfg, verbose=verbose)
        (dirs["eval"] / f"atr_baseline_h{H}.json").write_text(json.dumps(atr_result, indent=2))

        # b1c Conformal Baseline
        b1c_result = compare_b1c_baseline(oos[H], H, cfg, verbose=verbose)
        (dirs["eval"] / f"b1c_baseline_h{H}.json").write_text(json.dumps(b1c_result, indent=2))

        # Bollinger Band Decoupling Audit
        bbc_result = run_bbc_audit(oos[H], H, verbose=verbose)
        (dirs["eval"] / f"bbc_audit_h{H}.json").write_text(json.dumps(bbc_result, indent=2, default=str))

        scores[H] = df
    return scores


# ======================================================================
# 5.  PRINT HELPERS
# ======================================================================
def _print_regime_table(df: pd.DataFrame, H: int) -> None:
    print(f"\n[evaluate] Per-regime scorecard (H={H}):")
    cols_avail = [c for c in [
        "regime", "n_dates", "coverage_90_unc", "winkler_90_unc",
        "coverage_90_sc", "winkler_90_sc", "delta_winkler",
        "delta_winkler_ci", "kupiec_pv_unc", "kupiec_pv_sc", "verdict",
    ] if c in df.columns]
    print(df[cols_avail].to_string(index=False))
