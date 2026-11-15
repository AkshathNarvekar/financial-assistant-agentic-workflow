"""
combined/smoke_test.py
======================
Run from the repo root:
    python -m combined.smoke_test

Tests every module in the combined package without requiring real data.
Validates: imports, config, regime labeler, scaler, evaluate primitives.
"""

import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def section(title: str) -> None:
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def ok(msg: str) -> None:
    print(f"  [OK]  {msg}")


def fail(msg: str, exc: Exception) -> None:
    print(f"  [FAIL]  {msg}")
    traceback.print_exc()
    sys.exit(1)


# ──────────────────────────────────────────────────────────────────────
section("1. Imports")
try:
    from combined.config import UnifiedConfig
    ok("combined.config.UnifiedConfig")
    from combined.regime import label_regime, apply_macro_confidence, LABEL_TO_INT
    ok("combined.regime")
    from combined.scaler import RegimeScaler
    ok("combined.scaler.RegimeScaler")
    from combined.evaluate import score_by_regime, compare_atr_baseline
    ok("combined.evaluate")
except Exception as e:
    fail("import failed", e)


# ──────────────────────────────────────────────────────────────────────
section("2. UnifiedConfig")
try:
    cfg = UnifiedConfig()
    assert cfg.coverage_inner < cfg.coverage_outer < 1.0
    assert cfg.regime_scale_floor <= 1.0 <= cfg.regime_scale_cap
    ok(f"Default config: horizons={cfg.horizons}, seed={cfg.seed}")

    # Scaler bounds clamping
    cfg2 = UnifiedConfig(regime_scalers={"High Volatility / Market Shock": 99.0})
    assert cfg2.regime_scalers["High Volatility / Market Shock"] == cfg2.regime_scale_cap
    ok(f"Scaler clamping works (99.0 -> {cfg2.regime_scale_cap})")
except Exception as e:
    fail("UnifiedConfig", e)


# ──────────────────────────────────────────────────────────────────────
section("3. to_shankh_config()")
try:
    shankh_cfg = cfg.to_shankh_config()
    assert shankh_cfg.horizons == cfg.horizons
    assert shankh_cfg.seed == cfg.seed
    ok(f"Shankh config synced: horizons={shankh_cfg.horizons}")
except Exception as e:
    fail("to_shankh_config", e)


# ──────────────────────────────────────────────────────────────────────
section("4. Regime labeler (synthetic panel)")
try:
    # Build a synthetic panel with required feature columns
    N = 300
    rng = np.random.default_rng(42)

    panel = pd.DataFrame({
        "Date":             pd.date_range("2022-01-01", periods=N, freq="B"),
        "Ticker":           "TEST",
        "close":            100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, N))),
        "trend_z20":        rng.normal(0, 1, N),
        "rsi_14":           rng.uniform(-1, 1, N),
        "vol_pctile_252":   rng.uniform(0, 1, N),
        "range_coiling_20": rng.uniform(0, 1, N),
        "semivar_ratio_20": rng.normal(0, 0.5, N),
        "vr_park_5_20":     rng.normal(0, 0.3, N),
        "sigma_yz20":       np.abs(rng.normal(0.012, 0.003, N)),
    })

    labelled = label_regime(panel, cfg, verbose=True)
    assert "regime" in labelled.columns
    assert "regime_int" in labelled.columns
    unique_labels = labelled["regime"].unique()
    ok(f"label_regime() produced {len(unique_labels)} unique regimes: {sorted(unique_labels)}")

    # No lookahead check: labelling does not use any _target_ or _fwd_ column
    fwd_cols = [c for c in labelled.columns if "fwd_" in c or "y_up" in c or "y_dn" in c]
    assert len(fwd_cols) == 0, f"Forward columns should not exist: {fwd_cols}"
    ok("No forward-looking columns in labelled panel")
except Exception as e:
    fail("regime labeler", e)


# ──────────────────────────────────────────────────────────────────────
section("5. Macro confidence")
try:
    result = apply_macro_confidence("Bull Uptrend", india_vix=25.0, fii_net_cr=-3000, usdinr=86.0, cfg=cfg)
    assert result["macro_breach"] is True
    assert result["force_tree_models"] is True
    assert result["band_extra_scale"] == cfg.macro_breach_extra_scale
    ok(f"VIX+FII breach: penalty={result['confidence_penalty']}, extra_scale={result['band_extra_scale']}")

    result2 = apply_macro_confidence("Sideways / Rangebound", india_vix=15.0, fii_net_cr=500, usdinr=83.0, cfg=cfg)
    assert result2["macro_breach"] is False
    assert result2["band_extra_scale"] == 1.0
    ok("No breach: extra_scale=1.0")
except Exception as e:
    fail("macro confidence", e)


# ──────────────────────────────────────────────────────────────────────
section("6. RegimeScaler fit + transform")
try:
    N = 500
    rng = np.random.default_rng(7)
    regimes = rng.choice(
        ["Bull Uptrend", "Bear Downtrend", "Sideways / Rangebound",
         "High Volatility / Market Shock", "Unknown"],
        size=N,
    )
    dates = pd.date_range("2022-01-01", periods=N, freq="B")

    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))
    oos_df = pd.DataFrame({
        "Date":          dates,
        "Ticker":        "TEST",
        "regime":        regimes,
        "close":         close,
        "fwd_max_5":     close * (1 + rng.uniform(0.0, 0.05, N)),
        "fwd_min_5":     close * (1 - rng.uniform(0.0, 0.05, N)),
        "ceil90":        close * 1.04,
        "floor90":       close * 0.96,
    })

    scaler = RegimeScaler(cfg)
    scaler.fit(oos_df, H=5)
    summary = scaler.summary()
    ok(f"fit() completed. Buckets: {len(summary)}")

    # Transform a single bar
    f_sc, c_sc, sc_val, status = scaler.transform(
        corridor_floor=95.0,
        corridor_ceil=105.0,
        close=100.0,
        regime="High Volatility / Market Shock",
        macro_extra_scale=1.10,
    )
    assert f_sc < 95.01, f"High vol floor should be lower (wider): {f_sc}"
    assert c_sc > 104.99, f"High vol ceil should be higher (wider): {c_sc}"
    ok(f"transform() High-Vol: floor={f_sc:.2f}, ceil={c_sc:.2f}, sc={sc_val}, status={status}")

    # Sideways should narrow (if ACTIVE)
    f_sw, c_sw, sc_sw, st_sw = scaler.transform(95.0, 105.0, 100.0, "Sideways / Rangebound")
    ok(f"transform() Sideways:  floor={f_sw:.2f}, ceil={c_sw:.2f}, sc={sc_sw}, status={st_sw}")
except Exception as e:
    fail("RegimeScaler", e)


# ──────────────────────────────────────────────────────────────────────
section("7. evaluate.score_by_regime (synthetic OOS)")
try:
    N = 600
    rng = np.random.default_rng(99)
    regimes = rng.choice(["Bull Uptrend", "High Volatility / Market Shock", "Sideways / Rangebound"], N)
    dates = pd.date_range("2022-01-01", periods=N, freq="B")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, N)))
    oos_df = pd.DataFrame({
        "Date":          dates,
        "Ticker":        "TEST",
        "regime":        regimes,
        "close":         close,
        "fwd_max_5":     close * (1 + rng.uniform(0.0, 0.04, N)),
        "fwd_min_5":     close * (1 - rng.uniform(0.0, 0.04, N)),
        "ceil90":        close * 1.04,
        "floor90":       close * 0.96,
        "ceil90_scaled": close * 1.05,
        "floor90_scaled": close * 0.95,
        "sigma_yz20":    np.abs(rng.normal(0.012, 0.003, N)),
    })

    from combined.config import UnifiedConfig as UC
    result = score_by_regime(oos_df, H=5, cfg=UC(regime_min_bucket_dates=10), verbose=True)
    assert len(result) > 0
    ok(f"score_by_regime() returned {len(result)} rows")

    atr = compare_atr_baseline(oos_df, H=5, cfg=UC(), verbose=True)
    assert "winkler_atr_2xATR" in atr
    ok(f"ATR baseline: winkler={atr['winkler_atr_2xATR']:.5f}")
except Exception as e:
    fail("evaluate", e)


# ──────────────────────────────────────────────────────────────────────
section("SUMMARY")
print("\n  All smoke tests passed. The combined package is importable")
print("  and its core logic is working correctly on synthetic data.")
print("  Run the full pipeline with real data:")
print("    python -m combined.pipeline --universe-dir ./data/universe --out ./combined_out")
