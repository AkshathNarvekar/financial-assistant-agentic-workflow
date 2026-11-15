# """
# bandforge.eda / shankh.eda  —  MODULE 2: Screening, Stationarity & Pruning Engine
# =================================================================================

# Two critical operational responsibilities:

# 1.  **Module 2a — Universe Screening & Turnover Stratification**
#     - Scans the raw universe directory.
#     - Filters by minimum history (>= 1,250 daily bars ~ 5 years).
#     - Filters by liquidity floor (median daily turnover >= 1 Crore INR).
#     - Filters by zero-volume bar tolerance (<= 2%).
#     - Generates stratified quintile sampling across log-turnover strata.

# 2.  **Module 2b — Stationarity Gating & Aggressive Redundancy Pruning**
#     - Enforces ADF unit-root stationarity gating (alpha = 0.05).
#     - Computes feature-target Spearman rank correlations (corridor reach, dispersion, drift).
#     - Identifies and collapses collinear feature pairs (|rho| >= spearman_threshold, default 0.70).
#     - Strictly enforces the hard ceiling (max_retained_features = 14) requested by the lead analyst
#       to eliminate leaf dilution and prevent persistence collapse.
# """

# # shankh

# from typing import Sequence

# import numpy as np
# import pandas as pd
# from scipy import stats as sps

# from shankh.config import EPS, Config
# from shankh.features import ALL_FEATURES, load_ohlcv


# # ======================================================================
# # 1.  MODULE 2a: UNIVERSE SCREENING & STRATIFICATION
# # ======================================================================
# def build_manifest(cfg: Config, verbose: bool = True) -> pd.DataFrame:
#     """
#     Scan the universe directory and compile a summary audit manifest of all CSV files.
#     """
#     paths = sorted(cfg.universe_dir.glob(cfg.file_glob))
#     if not paths:
#         raise FileNotFoundError(
#             f"No files matching '{cfg.file_glob}' found in universe directory: {cfg.universe_dir}"
#         )

#     records = []
#     for p in paths:
#         ticker = p.stem.upper()
#         try:
#             raw = load_ohlcv(p, adjust=False)
#             if raw.empty:
#                 continue

#             n_rows = len(raw)
#             zero_vol_frac = float((raw["Volume"] <= 0).mean())
#             turnover = raw["Close_unadj"] * raw["Volume"]
#             med_turnover = float(turnover.median())
#             mean_turnover = float(turnover.mean())

#             records.append(
#                 {
#                     "Ticker": ticker,
#                     "Path": str(p),
#                     "n_rows": n_rows,
#                     "start_date": str(raw["Date"].min().date()),
#                     "end_date": str(raw["Date"].max().date()),
#                     "zero_vol_frac": round(zero_vol_frac, 4),
#                     "median_turnover_inr": round(med_turnover, 2),
#                     "mean_turnover_inr": round(mean_turnover, 2),
#                 }
#             )
#         except Exception as exc:  # noqa: BLE001
#             if verbose:
#                 print(f"  [manifest skip] {ticker}: {exc}")

#     manifest = pd.DataFrame(records)
#     if verbose:
#         print(f"[Module 2a] built universe manifest for {len(manifest):,} tickers.")
#     return manifest


# def screen(manifest: pd.DataFrame, cfg: Config) -> pd.DataFrame:
#     """
#     Apply institutional liquidity and history criteria:
#     - n_rows >= cfg.min_rows (1,250 bars)
#     - zero_vol_frac <= cfg.max_zero_volume_frac (2%)
#     - median_turnover_inr >= cfg.min_median_turnover (1 Crore INR/day)
#     """
#     if manifest.empty:
#         raise ValueError("Manifest is empty; cannot execute screening.")

#     c_rows = manifest["n_rows"] >= cfg.min_rows
#     c_vol = manifest["zero_vol_frac"] <= cfg.max_zero_volume_frac
#     c_liq = manifest["median_turnover_inr"] >= cfg.min_median_turnover

#     passed = manifest.loc[c_rows & c_vol & c_liq].copy()
#     passed["log_median_turnover"] = np.log(passed["median_turnover_inr"].clip(lower=1.0))
#     passed = passed.sort_values("median_turnover_inr", ascending=False).reset_index(drop=True)
#     return passed


# def stratified_sample(manifest: pd.DataFrame, cfg: Config, verbose: bool = True) -> list[str]:
#     """
#     Partition eligible tickers into quintiles of log median daily turnover and
#     sample an equal allocation per stratum to prevent large-cap liquidity bias.
#     """
#     if manifest.empty:
#         raise RuntimeError("No tickers passed screening criteria.")

#     n_available = len(manifest)
#     target_tickers = min(cfg.max_tickers, n_available)

#     # If universe is smaller than requested strata, return all available tickers
#     if n_available <= cfg.n_strata:
#         selected = manifest["Ticker"].tolist()
#         if verbose:
#             print(f"[Module 2a] screened pool <= {cfg.n_strata}; using all {len(selected)} tickers.")
#         return sorted(selected)

#     df = manifest.copy()
#     try:
#         df["stratum"] = pd.qcut(
#             df["log_median_turnover"],
#             q=cfg.n_strata,
#             labels=False,
#             duplicates="drop",
#         )
#     except ValueError:
#         df["stratum"] = pd.cut(
#             df["log_median_turnover"],
#             bins=cfg.n_strata,
#             labels=False,
#         )

#     rng = np.random.default_rng(cfg.seed)
#     per_stratum = target_tickers // cfg.n_strata
#     remainder = target_tickers % cfg.n_strata

#     sampled_tickers: list[str] = []
#     strata = sorted(df["stratum"].dropna().unique())

#     for idx, s in enumerate(strata):
#         sub = df.loc[df["stratum"] == s]
#         k = per_stratum + (1 if idx < remainder else 0)
#         n_take = min(k, len(sub))
#         if n_take > 0:
#             picks = rng.choice(sub["Ticker"].to_numpy(), size=n_take, replace=False)
#             sampled_tickers.extend(picks.tolist())

#     # Fallback to ensure max_tickers is reached if some strata were underpopulated
#     if len(sampled_tickers) < target_tickers:
#         unselected = df.loc[~df["Ticker"].isin(sampled_tickers), "Ticker"].to_numpy()
#         needed = target_tickers - len(sampled_tickers)
#         if len(unselected) > 0:
#             extra = rng.choice(unselected, size=min(needed, len(unselected)), replace=False)
#             sampled_tickers.extend(extra.tolist())

#     final_tickers = sorted(sampled_tickers)
#     if verbose:
#         print(
#             f"[Module 2a] selected {len(final_tickers)} tickers stratified across "
#             f"{len(strata)} turnover quintiles (target: {cfg.max_tickers})."
#         )
#     return final_tickers


# # ======================================================================
# # 2.  MODULE 2b: STATIONARITY GATING & 14-FEATURE CEILING PRUNING
# # ======================================================================
# def check_stationarity_adf(series: pd.Series, alpha: float = 0.05) -> bool:
#     """
#     Augmented Dickey-Fuller (ADF) unit-root test.
#     Returns True if stationary (p-value < alpha), rejecting the unit root null.
#     """
#     clean = series.dropna().to_numpy(float)
#     if len(clean) < 100:
#         return True

#     # Subsample to 5,000 observations if extremely long to avoid numerical slowdown
#     if len(clean) > 5000:
#         clean = clean[-5000:]

#     try:
#         from statsmodels.tsa.stattools import adfuller

#         res = adfuller(clean, maxlag=10, autolag="AIC")
#         p_val = float(res[1])
#         return p_val < alpha
#     except ImportError:
#         # Fallback heuristic: check bounded empirical variance if statsmodels is not installed
#         var_total = float(np.var(clean))
#         var_diff = float(np.var(np.diff(clean)))
#         return var_total > EPS and (var_diff / (var_total + EPS)) > 0.05
#     except Exception:  # noqa: BLE001
#         return True


# def run_eda(
#     panel: pd.DataFrame,
#     cfg: Config,
#     feature_cols: Sequence[str] = ALL_FEATURES,
#     verbose: bool = True,
# ) -> dict:
#     """
#     Execute Stationarity Gating, Target Coupling Ranking, and Spearman Redundancy
#     Clustering. Strictly enforces cfg.max_retained_features (<= 14 signals).
#     """
#     if panel.empty:
#         raise ValueError("Cannot run EDA on an empty panel.")

#     # 1. Deterministic sample cap for correlation efficiency
#     df = panel.copy()
#     if len(df) > cfg.eda_sample_rows:
#         df = df.sample(n=cfg.eda_sample_rows, random_state=cfg.seed)

#     primary_h = 5 if 5 in cfg.horizons else cfg.horizons[0]
#     y_up_col = f"y_up_{primary_h}"
#     y_dn_col = f"y_dn_{primary_h}"
#     y_disp_col = f"y_disp_{primary_h}"
#     y_drift_col = f"y_drift_{primary_h}"

#     # Verify required targets exist
#     for target in (y_up_col, y_dn_col, y_disp_col, y_drift_col):
#         if target not in df.columns:
#             raise KeyError(f"Target column '{target}' missing from panel during EDA.")

#     # 2. Stationarity Gating
#     stationary_features: list[str] = []
#     non_stationary_features: list[str] = []

#     for f in feature_cols:
#         if f not in df.columns:
#             continue
#         is_stat = check_stationarity_adf(df[f], alpha=cfg.adf_alpha)
#         if is_stat:
#             stationary_features.append(f)
#         else:
#             non_stationary_features.append(f)

#     if verbose and non_stationary_features:
#         print(f"[Module 2b] rejected non-stationary features: {non_stationary_features}")

#     # 3. Target Coupling & Econometric Scoring
#     records = []
#     y_up = df[y_up_col].to_numpy(float)
#     y_dn = df[y_dn_col].to_numpy(float)
#     y_disp = df[y_disp_col].to_numpy(float)
#     y_drift = df[y_drift_col].to_numpy(float)

#     for f in stationary_features:
#         x = df[f].to_numpy(float)
#         m = np.isfinite(x) & np.isfinite(y_disp) & np.isfinite(y_drift)
#         if m.sum() < 200:
#             continue

#         r_up = float(sps.spearmanr(x[m], y_up[m]).statistic)
#         r_dn = float(sps.spearmanr(x[m], y_dn[m]).statistic)
#         r_disp = float(sps.spearmanr(x[m], y_disp[m]).statistic)
#         r_drift = float(sps.spearmanr(x[m], y_drift[m]).statistic)

#         # Corridor score: prioritizes dispersion dynamics and asymmetric path reach
#         score_corridor = max(abs(r_disp), 0.5 * (abs(r_up) + abs(r_dn)))
#         # Drift score: directional timing alpha
#         score_drift = abs(r_drift)

#         records.append(
#             {
#                 "feature": f,
#                 "score_corridor": round(score_corridor, 6),
#                 "score_drift": round(score_drift, 6),
#                 "score_total": round(score_corridor + score_drift, 6),
#                 "rho_up": round(r_up, 6),
#                 "rho_dn": round(r_dn, 6),
#                 "rho_disp": round(r_disp, 6),
#                 "rho_drift": round(r_drift, 6),
#                 "n_tickers": int(df["Ticker"].nunique()),
#             }
#         )

#     score_df = pd.DataFrame(records).sort_values("score_total", ascending=False).reset_index(drop=True)

#     # 4. Aggressive Pairwise Spearman Redundancy Pruning (|rho| >= spearman_threshold)
#     features_pool = score_df["feature"].tolist()
#     corr_df = df[features_pool].corr(method="spearman").abs()

#     dropped_redundant: dict[str, str] = {}
#     retained_candidates: list[str] = []

#     for f in features_pool:
#         if f in dropped_redundant:
#             continue
#         retained_candidates.append(f)
#         # Identify all correlated twin signals in the remaining candidate pool
#         correlated_twins = corr_df.loc[f].loc[corr_df.loc[f] >= cfg.spearman_threshold].index.tolist()
#         for twin in correlated_twins:
#             if twin != f and twin not in dropped_redundant:
#                 dropped_redundant[twin] = f  # Dropped twin because it is redundant with f

#     # 5. Strict Enforcment of the Hard Ceiling (<= cfg.max_retained_features)
#     final_retained = retained_candidates[: cfg.max_retained_features]

#     # Save summary report artifact
#     report_path = cfg.dirs()["reports"] / "feature_eda_summary.csv"
#     score_df.to_csv(report_path, index=False)

#     if verbose:
#         print(f"[Module 2b] stationarity passed: {len(stationary_features)} features.")
#         print(f"[Module 2b] pruned {len(dropped_redundant)} collinear twins (|rho| >= {cfg.spearman_threshold:.2f}).")
#         print(
#             f"[Module 2b] final retained roster ({len(final_retained)} features, "
#             f"hard ceiling = {cfg.max_retained_features}):\n  -> {final_retained}"
#         )

#     return {
#         "retained": final_retained,
#         "scores": score_df,
#         "dropped_redundant": dropped_redundant,
#         "dropped_non_stationary": non_stationary_features,
#         "manifest_report": report_path,
#     }
"""
bandforge.eda / shankh.eda  —  MODULE 2: Screening, Stationarity & Pruning Engine
=================================================================================

Two critical operational responsibilities:

1.  **Module 2a — Universe Screening & Turnover Stratification**
    - Scans the raw universe directory.
    - Filters by minimum history (>= 1,250 daily bars ~ 5 years).
    - Filters by liquidity floor (median daily turnover >= 1 Crore INR).
    - Filters by zero-volume bar tolerance (<= 2%).
    - Generates stratified quintile sampling across log-turnover strata.

2.  **Module 2b — Stationarity Gating & Aggressive Redundancy Pruning**
    - Enforces ADF unit-root stationarity gating (alpha = 0.05).
    - Computes feature-target Spearman rank correlations (corridor reach, dispersion, drift).
    - Identifies and collapses collinear feature pairs (|rho| >= spearman_threshold, default 0.70).
    - Strictly enforces the hard ceiling (max_retained_features = 14) to eliminate leaf dilution
      and prevent persistence collapse.
"""

# shankh

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

# Dual package import resolution: supports intra-package and standalone execution
try:
    from .config import EPS, Config
    from .features import ALL_FEATURES, load_ohlcv
except (ImportError, ValueError):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shankh.config import EPS, Config
    from shankh.features import ALL_FEATURES, load_ohlcv


# ======================================================================
# 1.  MODULE 2a: UNIVERSE SCREENING & STRATIFICATION
# ======================================================================
def build_manifest(cfg: Config, verbose: bool = True) -> pd.DataFrame:
    """
    Scan the universe directory and compile a summary audit manifest of all CSV files.
    """
    paths = sorted(cfg.universe_dir.glob(cfg.file_glob))
    if not paths:
        raise FileNotFoundError(
            f"No files matching '{cfg.file_glob}' found in universe directory: {cfg.universe_dir}"
        )

    records = []
    for p in paths:
        ticker = p.stem.upper()
        try:
            raw = load_ohlcv(p, adjust=False)
            if raw.empty:
                continue

            n_rows = len(raw)
            zero_vol_frac = float((raw["Volume"] <= 0).mean())
            turnover = raw["Close_unadj"] * raw["Volume"]
            med_turnover = float(turnover.median())
            mean_turnover = float(turnover.mean())

            records.append(
                {
                    "Ticker": ticker,
                    "Path": str(p),
                    "n_rows": n_rows,
                    "start_date": str(raw["Date"].min().date()),
                    "end_date": str(raw["Date"].max().date()),
                    "zero_vol_frac": round(zero_vol_frac, 4),
                    "median_turnover_inr": round(med_turnover, 2),
                    "mean_turnover_inr": round(mean_turnover, 2),
                }
            )
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  [manifest skip] {ticker}: {exc}")

    manifest = pd.DataFrame(records)
    if verbose:
        print(f"[Module 2a] built universe manifest for {len(manifest):,} tickers.")
    return manifest


def screen(manifest: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Apply institutional liquidity and history criteria:
    - n_rows >= cfg.min_rows (1,250 bars)
    - zero_vol_frac <= cfg.max_zero_volume_frac (2%)
    - median_turnover_inr >= cfg.min_median_turnover (1 Crore INR/day)
    """
    if manifest.empty:
        raise ValueError("Manifest is empty; cannot execute screening.")

    c_rows = manifest["n_rows"] >= cfg.min_rows
    c_vol = manifest["zero_vol_frac"] <= cfg.max_zero_volume_frac
    c_liq = manifest["median_turnover_inr"] >= cfg.min_median_turnover

    passed = manifest.loc[c_rows & c_vol & c_liq].copy()
    passed["log_median_turnover"] = np.log(passed["median_turnover_inr"].clip(lower=1.0))
    passed = passed.sort_values("median_turnover_inr", ascending=False).reset_index(drop=True)
    return passed


def stratified_sample(manifest: pd.DataFrame, cfg: Config, verbose: bool = True) -> list[str]:
    """
    Partition eligible tickers into quintiles of log median daily turnover and
    sample an equal allocation per stratum to prevent large-cap liquidity bias.
    """
    if manifest.empty:
        raise RuntimeError("No tickers passed screening criteria.")

    n_available = len(manifest)
    target_tickers = min(cfg.max_tickers, n_available)

    if n_available <= cfg.n_strata:
        selected = manifest["Ticker"].tolist()
        if verbose:
            print(f"[Module 2a] screened pool <= {cfg.n_strata}; using all {len(selected)} tickers.")
        return sorted(selected)

    df = manifest.copy()
    try:
        df["stratum"] = pd.qcut(
            df["log_median_turnover"],
            q=cfg.n_strata,
            labels=False,
            duplicates="drop",
        )
    except ValueError:
        df["stratum"] = pd.cut(
            df["log_median_turnover"],
            bins=cfg.n_strata,
            labels=False,
        )

    rng = np.random.default_rng(cfg.seed)
    per_stratum = target_tickers // cfg.n_strata
    remainder = target_tickers % cfg.n_strata

    sampled_tickers: list[str] = []
    strata = sorted(df["stratum"].dropna().unique())

    for idx, s in enumerate(strata):
        sub = df.loc[df["stratum"] == s]
        k = per_stratum + (1 if idx < remainder else 0)
        n_take = min(k, len(sub))
        if n_take > 0:
            picks = rng.choice(sub["Ticker"].to_numpy(), size=n_take, replace=False)
            sampled_tickers.extend(picks.tolist())

    if len(sampled_tickers) < target_tickers:
        unselected = df.loc[~df["Ticker"].isin(sampled_tickers), "Ticker"].to_numpy()
        needed = target_tickers - len(sampled_tickers)
        if len(unselected) > 0:
            extra = rng.choice(unselected, size=min(needed, len(unselected)), replace=False)
            sampled_tickers.extend(extra.tolist())

    final_tickers = sorted(sampled_tickers)
    if verbose:
        print(
            f"[Module 2a] selected {len(final_tickers)} tickers stratified across "
            f"{len(strata)} turnover quintiles (target: {cfg.max_tickers})."
        )
    return final_tickers


# ======================================================================
# 2.  MODULE 2b: STATIONARITY GATING & 14-FEATURE CEILING PRUNING
# ======================================================================
def check_stationarity_adf(series: pd.Series, alpha: float = 0.05) -> bool:
    """
    Augmented Dickey-Fuller (ADF) unit-root test.
    Returns True if stationary (p-value < alpha), rejecting the unit root null.
    """
    clean = series.dropna().to_numpy(float)
    if len(clean) < 100:
        return True

    if len(clean) > 5000:
        clean = clean[-5000:]

    try:
        from statsmodels.tsa.stattools import adfuller

        res = adfuller(clean, maxlag=10, autolag="AIC")
        p_val = float(res[1])
        return p_val < alpha
    except ImportError:
        var_total = float(np.var(clean))
        var_diff = float(np.var(np.diff(clean)))
        return var_total > EPS and (var_diff / (var_total + EPS)) > 0.05
    except Exception:  # noqa: BLE001
        return True


def run_eda(
    panel: pd.DataFrame,
    cfg: Config,
    feature_cols: Sequence[str] = ALL_FEATURES,
    verbose: bool = True,
) -> dict:
    """
    Execute Stationarity Gating, Target Coupling Ranking, and Spearman Redundancy
    Clustering. Strictly enforces cfg.max_retained_features (<= 14 signals).
    """
    if panel.empty:
        raise ValueError("Cannot run EDA on an empty panel.")

    df = panel.copy()
    if len(df) > cfg.eda_sample_rows:
        df = df.sample(n=cfg.eda_sample_rows, random_state=cfg.seed)

    primary_h = 5 if 5 in cfg.horizons else cfg.horizons[0]
    y_up_col = f"y_up_{primary_h}"
    y_dn_col = f"y_dn_{primary_h}"
    y_disp_col = f"y_disp_{primary_h}"
    y_drift_col = f"y_drift_{primary_h}"

    for target in (y_up_col, y_dn_col, y_disp_col, y_drift_col):
        if target not in df.columns:
            raise KeyError(f"Target column '{target}' missing from panel during EDA.")

    # 1. Stationarity Gating
    stationary_features: list[str] = []
    non_stationary_features: list[str] = []

    for f in feature_cols:
        if f not in df.columns:
            continue
        is_stat = check_stationarity_adf(df[f], alpha=cfg.adf_alpha)
        if is_stat:
            stationary_features.append(f)
        else:
            non_stationary_features.append(f)

    if verbose and non_stationary_features:
        print(f"[Module 2b] rejected non-stationary features: {non_stationary_features}")

    # 2. Target Coupling & Econometric Scoring
    records = []
    y_up = df[y_up_col].to_numpy(float)
    y_dn = df[y_dn_col].to_numpy(float)
    y_disp = df[y_disp_col].to_numpy(float)
    y_drift = df[y_drift_col].to_numpy(float)

    for f in stationary_features:
        x = df[f].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y_disp) & np.isfinite(y_drift)
        if m.sum() < 200:
            continue

        r_up = float(sps.spearmanr(x[m], y_up[m]).statistic)
        r_dn = float(sps.spearmanr(x[m], y_dn[m]).statistic)
        r_disp = float(sps.spearmanr(x[m], y_disp[m]).statistic)
        r_drift = float(sps.spearmanr(x[m], y_drift[m]).statistic)

        score_corridor = max(abs(r_disp), 0.5 * (abs(r_up) + abs(r_dn)))
        score_drift = abs(r_drift)

        records.append(
            {
                "feature": f,
                "score_corridor": round(score_corridor, 6),
                "score_drift": round(score_drift, 6),
                "score_total": round(score_corridor + score_drift, 6),
                "rho_up": round(r_up, 6),
                "rho_dn": round(r_dn, 6),
                "rho_disp": round(r_disp, 6),
                "rho_drift": round(r_drift, 6),
                "n_tickers": int(df["Ticker"].nunique()),
            }
        )

    score_df = pd.DataFrame(records).sort_values("score_total", ascending=False).reset_index(drop=True)

    # 3. Aggressive Pairwise Spearman Redundancy Pruning (|rho| >= spearman_threshold)
    features_pool = score_df["feature"].tolist()
    corr_df = df[features_pool].corr(method="spearman").abs()

    dropped_redundant: dict[str, str] = {}
    retained_candidates: list[str] = []

    for f in features_pool:
        if f in dropped_redundant:
            continue
        retained_candidates.append(f)
        correlated_twins = corr_df.loc[f].loc[corr_df.loc[f] >= cfg.spearman_threshold].index.tolist()
        for twin in correlated_twins:
            if twin != f and twin not in dropped_redundant:
                dropped_redundant[twin] = f

    # 4. Strict Enforcement of the Hard Ceiling (<= cfg.max_retained_features)
    final_retained = retained_candidates[: cfg.max_retained_features]

    report_path = cfg.dirs()["reports"] / "feature_eda_summary.csv"
    score_df.to_csv(report_path, index=False)

    if verbose:
        print(f"[Module 2b] stationarity passed: {len(stationary_features)} features.")
        print(f"[Module 2b] pruned {len(dropped_redundant)} collinear twins (|rho| >= {cfg.spearman_threshold:.2f}).")
        print(
            f"[Module 2b] final retained roster ({len(final_retained)} features, "
            f"hard ceiling = {cfg.max_retained_features}):\n  -> {final_retained}"
        )

    return {
        "retained": final_retained,
        "scores": score_df,
        "dropped_redundant": dropped_redundant,
        "dropped_non_stationary": non_stationary_features,
        "manifest_report": report_path,
    }


# ======================================================================
# PUBLIC API EXPORTS
# ======================================================================
__all__ = [
    "build_manifest",
    "screen",
    "stratified_sample",
    "check_stationarity_adf",
    "run_eda",
]