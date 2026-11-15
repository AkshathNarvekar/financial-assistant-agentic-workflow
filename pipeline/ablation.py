"""
pipeline/ablation.py
====================
Feature Ablation Study Engine and 5-Fold Walk-Forward Cross-Validation.

ablation.py answers the question:
  "What is the cost of removing each feature group from the model?"

walk_forward_cv.py answers the question:
  "How stable is the model across different time periods?"
"""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

from pipeline.model_evaluator import evaluate_model_with_tradeoffs
from pipeline.config import FEATURE_GROUPS


def run_ablation_study(
    X, y_high, y_low, close_prices,
    feature_cols: list,
) -> list:
    """
    Runs a systematic feature ablation study by:
      1. Training a Gradient Boosting baseline on all 45 features.
      2. Iteratively dropping each FEATURE_GROUP and measuring MAPE delta.

    Returns
    -------
    list of dicts: [{ feature_group, removed_count, mape, delta_mape, impact_severity }]
    """
    split_idx = int(len(X) * 0.8)
    X_train, X_test         = X.iloc[:split_idx], X.iloc[split_idx:]
    y_high_train, y_high_test = y_high.iloc[:split_idx], y_high.iloc[split_idx:]
    y_low_train,  y_low_test  = y_low.iloc[:split_idx],  y_low.iloc[split_idx:]
    test_close = close_prices.iloc[split_idx:]

    base_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, random_state=42)

    baseline = evaluate_model_with_tradeoffs(
        "Baseline (All Features)", base_model,
        X_train, y_high_train, y_low_train,
        X_test,  y_high_test,  y_low_test,
        test_close, feature_cols,
    )
    baseline_mape = baseline["avg_mape"]

    results = [{
        "feature_group":    f"All {len(feature_cols)} Features (Baseline)",
        "removed_count":    0,
        "mape":             baseline_mape,
        "delta_mape":       "0.00%",
        "impact_severity":  "Baseline Target",
    }]

    for group_name, cols_to_drop in FEATURE_GROUPS.items():
        subset_cols = [c for c in feature_cols if c not in cols_to_drop]
        X_tr_sub = X_train[subset_cols]
        X_te_sub = X_test[subset_cols]

        sub = evaluate_model_with_tradeoffs(
            f"No {group_name}", base_model,
            X_tr_sub, y_high_train, y_low_train,
            X_te_sub, y_high_test,  y_low_test,
            test_close, subset_cols,
        )
        diff = round(sub["avg_mape"] - baseline_mape, 2)
        diff_str  = f"+{diff:.2f}%" if diff >= 0 else f"{diff:.2f}%"
        severity  = ("High Impact Drop" if diff > 0.3 else
                     "Moderate Impact"  if diff > 0.05 else
                     "Low Impact")

        results.append({
            "feature_group":   f"Without {group_name}",
            "removed_count":   len(cols_to_drop),
            "mape":            sub["avg_mape"],
            "delta_mape":      diff_str,
            "impact_severity": severity,
        })

    return results


def run_walk_forward_cv(
    X, y_high, y_low, close_prices,
    feature_cols: list,
    n_splits: int = 5,
) -> dict:
    """
    Evaluates Gradient Boosting across n_splits sequential walk-forward folds
    using sklearn's TimeSeriesSplit — no temporal data leakage.

    Returns
    -------
    dict: { fold_results, mean_cv_mape, stability_variance_std, stability_rating }
    """
    tscv       = TimeSeriesSplit(n_splits=n_splits)
    base_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, random_state=42)

    fold_results = []
    mapes        = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_te         = X.iloc[train_idx], X.iloc[test_idx]
        y_h_tr, y_h_te     = y_high.iloc[train_idx], y_high.iloc[test_idx]
        y_l_tr, y_l_te     = y_low.iloc[train_idx],  y_low.iloc[test_idx]
        te_close           = close_prices.iloc[test_idx]

        res       = evaluate_model_with_tradeoffs(
            f"Fold {fold_idx}", base_model,
            X_tr, y_h_tr, y_l_tr,
            X_te, y_h_te, y_l_te,
            te_close, feature_cols,
        )
        mapes.append(res["avg_mape"])
        fold_results.append({
            "fold":          f"Fold {fold_idx}",
            "train_samples": len(train_idx),
            "test_samples":  len(test_idx),
            "mae":           res["avg_mae"],
            "mape_pct":      res["avg_mape"],
        })

    std_mape    = round(float(np.std(mapes)),  2)
    avg_cv_mape = round(float(np.mean(mapes)), 2)

    return {
        "fold_results":            fold_results,
        "mean_cv_mape":            avg_cv_mape,
        "stability_variance_std":  std_mape,
        "stability_rating":        (
            f"High Stability (sigma={std_mape}%)" if std_mape < 0.5 else
            f"Moderate Stability (sigma={std_mape}%)"
        ),
    }
