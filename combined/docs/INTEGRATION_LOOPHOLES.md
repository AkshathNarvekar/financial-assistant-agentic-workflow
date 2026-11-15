# Integration Loophole Checklist

All gaps identified in the pre-build integration analysis.
Each row shows what was wrong, where it is fixed, and what is still open.

---

## Fixed in `combined/`

| # | Loophole | Where fixed | How |
|---|----------|-------------|-----|
| 1 | Regime labels never stored in panel | `combined/regime.py` -> `label_regime()` | Attaches "regime" and "regime_int" to every panel row before any train/test split |
| 2 | Labels used time-t+H data (lookahead risk) | `combined/regime.py` | Classifier reads only `trend_z20`, `rsi_14`, `vol_pctile_252`, `range_coiling_20`, `semivar_ratio_20`, `vr_park_5_20` all built from bar-t OHLCV only |
| 3 | Label stability never measured | `combined/regime.py` -> `_report_label_stability()` | Computes lag-1 autocorrelation per ticker, averages, warns if below `cfg.regime_stability_warn_threshold=0.50` |
| 4 | Band width regime-agnostic | `combined/scaler.py` -> `RegimeScaler` | Post-processes corridor floor/ceil symmetrically in log-space using regime-specific scalers |
| 5 | No per-regime Kupiec POF | `combined/evaluate.py` -> `score_by_regime()` | Decimates by step H for non-overlapping dates, runs Kupiec LR test per bucket |
| 6 | No Winkler breakdown by regime | `combined/evaluate.py` -> `score_by_regime()` | Reports winkler_90_unc, winkler_90_sc, delta_winkler with Newey-West CI |
| 7 | `CorridorAgentTool.forecast()` has no regime input | `combined/pipeline.py` -> `RegimeAwareCorridorTool` | Wraps base tool, adds `regime_conditioned` block to every horizon JSON output |
| 8 | Scaler could create extreme distortions | `combined/config.py` | regime_scale_floor=0.70, regime_scale_cap=1.50; all scalers clamped in __post_init__ |
| 9 | Small bucket problem (few test dates) | `combined/scaler.py` -> `BucketStats` | If n_dates < cfg.regime_min_bucket_dates=60, status=INSUFFICIENT and scaler=1.0 |
| 10 | Kupiec rejection = scaler makes it worse | `combined/scaler.py` | If kupiec_pvalue < 0.01, status=INCONCLUSIVE and scaler=1.0 |
| 11 | ATR proxy masquerade | `combined/evaluate.py` -> `compare_atr_baseline()` | Computes DeltaWinkler between regime-scaled corridor and 2x static ATR band |
| 12 | Macro override only in router, never in bands | `combined/regime.py` -> `apply_macro_confidence()` | Returns band_extra_scale applied as multiplier on top of regime scaler, capped at regime_scale_cap |
| 13 | shankh not importable from combined | `combined/config.py` -> `to_shankh_config()` | Returns a fully-populated shankh.Config from UnifiedConfig; shankh runs unchanged |

---

## Still Open (require real data to close)

| # | Issue | What to do |
|---|-------|-----------|
| A | Regime scalers are defaults, not empirically validated | Run on real NSE-500 data, inspect regime_scorecard_h*.csv. If all verdicts are NO_CHANGE or WORSE, set all scalers to 1.0. |
| B | Stability warning fires on random synthetic data (lag-1 AC = 0.02) | Expected on i.i.d. synthetic features. On real OHLCV, trends persist for days so AC should be much higher. |
| C | ATR proxies are the dominant regime signals | Wire India VIX daily feed as an external signal in macro_frame for independent conditioning. |
| D | cross_validate() uses one universal model per horizon | Per-regime model training needs many more OOS rows per bucket. Defer until sufficient data. |
| E | min_history_warmup=260 may cause high Unknown% | Increase or reduce if Unknown% > 10% on real data. Unknown rows use scaler=1.0. |

---

## How to run

```bash
# Smoke test (no data required, ~6 seconds)
python -m combined.smoke_test

# Full pipeline (real data)
python -m combined.pipeline \
    --universe-dir "Data NSE500 26Feb24 without outstanding shares" \
    --out ./combined_out \
    --max-tickers 25 \
    --ticker TCS.NS

# With macro CSV (columns: Date, india_vix, fii_net_cr, usdinr)
python -m combined.pipeline \
    --universe-dir "Data NSE500 26Feb24 without outstanding shares" \
    --out ./combined_out \
    --macro-csv ./data/macro_state.csv
```

## Output artefacts

```
combined_out/
  config.json
  datasets/
    panel_with_regime.parquet        # panel with regime + regime_int columns
    oos_h1_unconditional.parquet     # raw shankh OOS output
    oos_h5_regime_scaled.parquet     # + floor90_scaled, ceil90_scaled, regime_scaler_*
  eval_results/
    regime_scorecard_h1.csv          # per-regime Kupiec + Winkler
    regime_scorecard_h5.csv
    atr_baseline_h5.json             # DeltaWinkler vs 2x ATR
    scaler_summary.csv               # per-regime scaler status
    sample_regime_payload.json       # full agent JSON with regime_conditioned block
    corridor_scorecard.csv           # shankh marginal scorecard
  reports/
    universe_manifest.csv
    retained_features.json
    trained_tickers.txt
```
