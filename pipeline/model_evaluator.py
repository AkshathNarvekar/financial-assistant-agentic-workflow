"""
pipeline/model_evaluator.py
============================
Trains a single candidate model and measures accuracy + execution trade-offs.

Returns a dict containing:
  - MAE, RMSE, MAPE for high and low price prediction
  - Training time (seconds)
  - Inference latency (milliseconds)
  - Parameter description string
  - Overfitting status (Minimal / Moderate / High)
  - Trained model_high and model_low objects
"""

import time
import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_model_with_tradeoffs(
    model_name: str,
    base_model,
    X_train, y_high_train, y_low_train,
    X_test,  y_high_test,  y_low_test,
    test_close_prices,
    feature_cols: list,
) -> dict:
    """
    Fits two cloned models (one for high log-return, one for low log-return),
    reconstructs price-space predictions, and measures all accuracy and
    execution trade-off metrics.

    Parameters
    ----------
    model_name       : Human-readable label string.
    base_model       : Unfitted sklearn-compatible estimator.
    X_train/X_test   : Feature matrices (stationary ratios).
    y_high/y_low     : 5-day forward log-return targets.
    test_close_prices: Test-split close prices for price reconstruction.
    feature_cols     : Feature column list (for coef_ extraction on LR).

    Returns
    -------
    dict with keys: model_name, model_high, model_low, mae_high, mae_low,
                    avg_mae, rmse_high, rmse_low, avg_rmse, mape_high,
                    mape_low, avg_mape, train_time_sec, inference_latency_ms,
                    param_desc, overfit_status, confidence_pct, risk_label.

    confidence_pct
        Derived from avg_mape as: max(50, min(95, 100 - avg_mape * 10)).
        Reflects historical walk-forward validation spread -- NOT a live,
        condition-specific probability. This distinction must be stated in
        any report shown to reviewers (per project guardrails against
        presenting outputs as investment advice).

    risk_label
        Categorical risk level based on avg_mape:
          "Low"    : avg_mape < 2.0%
          "Medium" : 2.0% <= avg_mape < 5.0%
          "High"   : avg_mape >= 5.0%
    """
    # ── 1. Train ──────────────────────────────────────────────────────────────
    t0 = time.time()
    model_h = clone(base_model)
    model_h.fit(X_train, y_high_train)
    model_l = clone(base_model)
    model_l.fit(X_train, y_low_train)
    train_time_sec = round(time.time() - t0, 3)

    # ── 2. Inference Latency ─────────────────────────────────────────────────
    single_sample = X_test.iloc[[-1]]
    t_inf0 = time.time()
    _ = model_h.predict(single_sample)
    _ = model_l.predict(single_sample)
    inference_latency_ms = round((time.time() - t_inf0) * 1000, 2)

    # ── 3. Overfitting Ratio ─────────────────────────────────────────────────
    train_preds_h = model_h.predict(X_train)
    train_preds_l = model_l.predict(X_train)
    train_mape = (
        np.mean(np.abs((y_high_train - train_preds_h) / (np.abs(y_high_train) + 1e-4))) +
        np.mean(np.abs((y_low_train  - train_preds_l) / (np.abs(y_low_train)  + 1e-4)))
    ) / 2 * 100

    # ── 4. Price-Space Accuracy (reconstruct from log-returns) ───────────────
    pred_logret_h = model_h.predict(X_test)
    pred_logret_l = model_l.predict(X_test)

    preds_high_price  = test_close_prices.values * np.exp(pred_logret_h)
    preds_low_price   = test_close_prices.values * np.exp(pred_logret_l)
    actual_high_price = test_close_prices.values * np.exp(y_high_test.values)
    actual_low_price  = test_close_prices.values * np.exp(y_low_test.values)

    mae_h  = mean_absolute_error(actual_high_price, preds_high_price)
    mae_l  = mean_absolute_error(actual_low_price,  preds_low_price)
    rmse_h = np.sqrt(mean_squared_error(actual_high_price, preds_high_price))
    rmse_l = np.sqrt(mean_squared_error(actual_low_price,  preds_low_price))
    mape_h = np.mean(np.abs((actual_high_price - preds_high_price) / (actual_high_price + 1e-9))) * 100
    mape_l = np.mean(np.abs((actual_low_price  - preds_low_price)  / (actual_low_price  + 1e-9))) * 100

    avg_mae  = round(float((mae_h  + mae_l)  / 2), 2)
    avg_rmse = round(float((rmse_h + rmse_l) / 2), 2)
    avg_mape = round(float((mape_h + mape_l) / 2), 2)

    # ── Fix #3a: Empirical percentile CI (replaces 1.96 * MAE Gaussian stub) ─
    # Compute signed residuals in price space, then read the actual 2.5th/97.5th
    # percentiles from the empirical distribution — no normality assumption needed.
    residuals_h = preds_high_price - actual_high_price   # signed: + means we over-predicted
    residuals_l = preds_low_price  - actual_low_price

    # Combined residual pool for the band (high and low models jointly)
    all_residuals = np.concatenate([residuals_h, residuals_l])
    ci_p2_5  = float(np.percentile(all_residuals, 2.5))
    ci_p97_5 = float(np.percentile(all_residuals, 97.5))

    # NOTE: empirical_hit_rate_pct is NOT computed here because this function
    # has no knowledge of atr_scale (computed later in train_forecast_model.py).
    # Computing hit-rate on the pre-scaling band and then displaying confidence
    # against the ATR-scaled band would be measuring two different things.
    # Hit-rate is computed in train_forecast_model.py after atr_scale is known,
    # so the reported confidence always matches the band actually shown to users.
    # (Reviewer fix: Bug #3 / interaction bug between Fix #3 and Fix #5)

    # ── 5. Overfitting Classification ────────────────────────────────────────
    overfit_ratio  = round(float(train_mape / (avg_mape + 1e-9)), 2)
    overfit_status = ("Minimal"  if overfit_ratio > 0.7 else
                      "Moderate" if overfit_ratio > 0.4 else "High")

    # ── 6. Complexity Description ────────────────────────────────────────────
    if "Linear" in model_name:
        param_desc = f"{len(feature_cols)} features"
    elif "XGBoost" in model_name:
        param_desc = "100 trees (d=6, lr=0.05) + L1/L2 reg"
    elif "LightGBM" in model_name:
        param_desc = "100 trees (d=6, lr=0.05, leaf-wise)"
    elif "Forest" in model_name:
        param_desc = "100 trees (d=15)"
    else:
        param_desc = "100 trees (lr=0.05)"

    # ── Fix #4 (reviewer): Confidence placeholder — real calibrated confidence
    # is computed in train_forecast_model.py after atr_scale is applied to the
    # CI band. Storing a MAPE-derived placeholder here so the dict schema is
    # consistent for non-KEY_SYMBOLS stocks that don't go through the full
    # ATR-scaling path. It will be overwritten for KEY_SYMBOLS.
    # Formula: max(50, min(95, 100 - mape*10)) — honest about being MAPE-derived,
    # not a calibrated hit-rate.
    confidence_pct = round(max(50.0, min(95.0, 100.0 - avg_mape * 10.0)), 1)

    # Risk label derived from MAPE:
    #   Low    → MAPE < 1.5%
    #   Medium → MAPE < 3.5%
    #   High   → MAPE >= 3.5%
    if avg_mape < 1.5:
        risk_label = "Low"
    elif avg_mape < 3.5:
        risk_label = "Medium"
    else:
        risk_label = "High"

    return {
        "model_name":           model_name,
        "model_high":           model_h,
        "model_low":            model_l,
        "mae_high":             round(float(mae_h),  2),
        "mae_low":              round(float(mae_l),  2),
        "avg_mae":              avg_mae,
        "rmse_high":            round(float(rmse_h), 2),
        "rmse_low":             round(float(rmse_l), 2),
        "avg_rmse":             avg_rmse,
        "mape_high":            round(float(mape_h), 2),
        "mape_low":             round(float(mape_l), 2),
        "avg_mape":             avg_mape,
        "train_time_sec":       train_time_sec,
        "inference_latency_ms": inference_latency_ms,
        "param_desc":           param_desc,
        "overfit_status":       overfit_status,
        "confidence_pct":       confidence_pct,        # MAPE-derived placeholder
        "risk_label":           risk_label,
        # Fix #3: Raw empirical residual percentiles — used by train_forecast_model.py
        # to construct the ATR-scaled band. Do NOT use these directly as a CI
        # without applying atr_scale first.
        "ci_residual_p2_5":    round(ci_p2_5,  2),
        "ci_residual_p97_5":   round(ci_p97_5, 2),
        # Raw price arrays stored for hit-rate computation after ATR scaling
        "preds_high_price":    preds_high_price,
        "preds_low_price":     preds_low_price,
        "actual_high_price":   actual_high_price,
        "actual_low_price":    actual_low_price,
        "n_test_samples":      len(X_test),
    }
