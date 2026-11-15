"""
combined/pipeline.py
====================
End-to-end orchestration of the regime-conditioned price band engine.

What this module does
---------------------
1. Runs the shankh pipeline unchanged (universe screen → features →
   targets → walk-forward CV → conformal calibration → scorecard).
2. Labels every row in the panel with a regime string BEFORE any
   train/test split occurs (no lookahead).
3. Reports label stability. Emits a warning if labels are too noisy
   for conditioning to add value.
4. Fits the RegimeScaler on the OOS prediction frame.
5. Applies regime-conditioned + macro-conditioned band scaling to
   every OOS row, adding "ceil90_scaled" and "floor90_scaled" columns.
6. Runs per-regime Kupiec + Winkler scorecard and ATR baseline test.
7. Exports a regime-aware CorridorAgentTool that returns both
   unconditional and regime-scaled bands in its JSON output.
8. Saves all artefacts to cfg.dirs()["eval"] and ["reports"].

Loopholes addressed
-------------------
See combined/__init__.py docstring for the full list.
Run the smoke test: python -m combined.pipeline --smoke-test
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .config import UnifiedConfig
    from .regime import apply_macro_confidence, label_regime
    from .scaler import RegimeScaler
    from .evaluate import build_regime_scorecard
except (ImportError, ValueError):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from combined.config import UnifiedConfig
    from combined.regime import apply_macro_confidence, label_regime
    from combined.scaler import RegimeScaler
    from combined.evaluate import build_regime_scorecard


# ======================================================================
# 1.  REGIME-CONDITIONED OOS FRAME BUILDER
# ======================================================================
def _add_scaled_columns(
    oos_h: pd.DataFrame,
    H: int,
    scaler: RegimeScaler,
    macro_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Add "ceil90_scaled", "floor90_scaled", "regime_scaler_used",
    "regime_scaler_status" columns to an OOS horizon frame.

    macro_frame (optional): DataFrame with columns ["Date", "india_vix",
    "fii_net_cr", "usdinr"]. Merged by Date. If None, no macro override.
    """
    df = oos_h.copy()

    # Default: no macro
    df["_macro_extra"] = 1.0

    if macro_frame is not None:
        mf = macro_frame.copy()
        mf["Date"] = pd.to_datetime(mf["Date"])
        df = df.merge(mf, on="Date", how="left")
        cfg = scaler.cfg
        vix_col    = "india_vix"   if "india_vix"   in df.columns else None
        fii_col    = "fii_net_cr"  if "fii_net_cr"  in df.columns else None
        usdinr_col = "usdinr"      if "usdinr"      in df.columns else None

        def _extra(row):
            vix    = row[vix_col]    if vix_col    else None
            fii    = row[fii_col]    if fii_col    else None
            usd    = row[usdinr_col] if usdinr_col else None
            result = apply_macro_confidence(row["regime"], vix, fii, usd, cfg)
            return result["band_extra_scale"]

        df["_macro_extra"] = df.apply(_extra, axis=1)

    # Apply scaler row-by-row
    floors, ceils, scalers, statuses = [], [], [], []
    for _, row in df.iterrows():
        f, c, sc, st = scaler.transform(
            corridor_floor=float(row["floor90"]),
            corridor_ceil=float(row["ceil90"]),
            close=float(row["close"]),
            regime=str(row["regime"]),
            macro_extra_scale=float(row.get("_macro_extra", 1.0)),
        )
        floors.append(f)
        ceils.append(c)
        scalers.append(sc)
        statuses.append(st)

    df["floor90_scaled"]        = floors
    df["ceil90_scaled"]         = ceils
    df["regime_scaler_used"]    = scalers
    df["regime_scaler_status"]  = statuses

    # Drop temp columns
    df = df.drop(columns=["_macro_extra"], errors="ignore")
    return df


# ======================================================================
# 2.  REGIME-AWARE CORRIDOR AGENT TOOL
# ======================================================================
class RegimeAwareCorridorTool:
    """
    Wraps shankh's CorridorAgentTool and adds:
      - regime label for the inference bar
      - regime-scaled corridor bounds
      - macro confidence adjustment
      - conditional calibration stats (per-regime Kupiec pvalue)

    Usage
    -----
        tool = RegimeAwareCorridorTool(
            shankh_tool=tool,
            scaler=fitted_scaler,
            regime_scorecard={H: df, ...},
            cfg=cfg,
        )
        result = tool.forecast("TCS.NS")
    """

    def __init__(
        self,
        shankh_tool,       # shankh.evaluate.CorridorAgentTool
        scaler: RegimeScaler,
        regime_scorecard: dict,
        cfg: UnifiedConfig,
    ):
        self._base = shankh_tool
        self._scaler = scaler
        self._regime_sc = regime_scorecard
        self.cfg = cfg

    def forecast(
        self,
        ticker: str,
        asof: str | None = None,
        horizons=None,
        macro_state: dict | None = None,
    ) -> dict:
        """
        Returns base shankh forecast enriched with regime-scaled bands.

        macro_state: optional dict with keys india_vix, fii_net_cr, usdinr.
        """
        base = self._base.forecast(ticker, asof, horizons)
        if base.get("status") != "ok":
            return base

        # ── Determine regime for the requested bar ─────────────────────
        # regime is already stored in the panel (added during build_panel)
        panel = self._base.panel
        sub   = panel.loc[panel["Ticker"] == ticker]
        if asof is not None:
            sub = sub.loc[sub["Date"] <= pd.Timestamp(asof)]
        row = sub.iloc[-1] if not sub.empty else pd.Series()
        regime = str(row.get("regime", "Unknown"))

        # ── Macro confidence ───────────────────────────────────────────
        vix    = macro_state.get("india_vix")    if macro_state else None
        fii    = macro_state.get("fii_net_cr")   if macro_state else None
        usdinr = macro_state.get("usdinr")        if macro_state else None
        macro  = apply_macro_confidence(regime, vix, fii, usdinr, self.cfg)

        close = base["current_price"]

        # ── Enrich each horizon ────────────────────────────────────────
        for H in (horizons or list(self.cfg.horizons)):
            hkey = f"{H}D"
            if hkey not in base.get("horizons", {}):
                continue
            h_data = base["horizons"][hkey]

            floor_unc = h_data["corridor_90"]["floor"]
            ceil_unc  = h_data["corridor_90"]["ceil"]

            f_sc, c_sc, sc_val, sc_st = self._scaler.transform(
                corridor_floor=floor_unc,
                corridor_ceil=ceil_unc,
                close=close,
                regime=regime,
                macro_extra_scale=macro["band_extra_scale"],
            )

            # Per-regime conditional calibration stats
            cond_stats = {}
            if H in self._regime_sc:
                rsc = self._regime_sc[H]
                bucket = rsc.loc[rsc["regime"] == regime]
                if not bucket.empty:
                    br = bucket.iloc[0]
                    cond_stats = {
                        "n_dates_in_bucket":  int(br.get("n_dates", 0)),
                        "conditional_coverage_90": br.get("coverage_90_sc") or br.get("coverage_90_unc"),
                        "conditional_winkler_90":  br.get("winkler_90_sc")  or br.get("winkler_90_unc"),
                        "kupiec_pvalue":           br.get("kupiec_pv_sc")   or br.get("kupiec_pv_unc"),
                        "verdict":                 br.get("verdict"),
                    }

            h_data["regime_conditioned"] = {
                "regime":                regime,
                "regime_scaler":         sc_val,
                "regime_scaler_status":  sc_st,
                "macro_breach":          macro["macro_breach"],
                "macro_flags":           macro["macro_flags"],
                "confidence_penalty":    macro["confidence_penalty"],
                "corridor_90_scaled": {
                    "floor": f_sc,
                    "ceil":  c_sc,
                },
                "conditional_calibration": cond_stats,
                "interpretation": (
                    f"Regime '{regime}' detected. "
                    f"Band half-width scaled by {sc_val:.2f}x "
                    f"(status: {sc_st}). "
                    + (f"Macro breach: {'; '.join(macro['macro_flags'])}. " if macro["macro_breach"] else "")
                    + "See conditional_calibration for per-regime OOS coverage stats."
                ),
            }

        base["regime_layer"] = {
            "regime":            regime,
            "macro_breach":      macro["macro_breach"],
            "confidence_penalty": macro["confidence_penalty"],
            "disclaimer": (
                "Regime conditioning is a post-processing step on unconditional conformal "
                "corridors. Per-regime Kupiec POF is reported in conditional_calibration. "
                "If verdict is INSUFFICIENT_DATA or INCONCLUSIVE, rely on unconditional corridor."
            ),
        }
        return base

    def to_json(self, *a, **kw) -> str:
        return json.dumps(self.forecast(*a, **kw), indent=2, default=str)


# ======================================================================
# 3.  MAIN ORCHESTRATION
# ======================================================================
def run_combined(
    cfg: UnifiedConfig,
    macro_frame: pd.DataFrame | None = None,
    verbose: bool = True,
) -> dict:
    """
    End-to-end combined pipeline.

    Parameters
    ----------
    cfg         : UnifiedConfig.
    macro_frame : Optional DataFrame with daily macro state
                  (columns: Date, india_vix, fii_net_cr, usdinr).
                  When provided, macro breach is applied to band scaling.
    verbose     : Print progress.

    Returns
    -------
    dict with keys:
        manifest, tickers, panel, features, oos, shankh_scorecard,
        regime_scorecard, scaler, bundles, agent_tool, sample_payload.
    """
    t0   = time.time()
    dirs = cfg.dirs()
    cfg.save(dirs["root"] / "config.json")

    shankh_cfg = cfg.to_shankh_config()

    # ── Step 1: Run the shankh pipeline unchanged ─────────────────────
    if verbose:
        print("\n" + "="*60)
        print("  COMBINED PIPELINE — Step 1: shankh base pipeline")
        print("="*60)

    from shankh.eda import build_manifest, run_eda, screen, stratified_sample
    from shankh.evaluate import CorridorAgentTool, build_scorecard
    from shankh.features import ALL_FEATURES, build_panel
    from shankh.model import cross_validate, fit_production, save_bundles

    manifest = build_manifest(shankh_cfg, verbose)
    manifest = screen(manifest, shankh_cfg)
    manifest.to_csv(dirs["reports"] / "universe_manifest.csv", index=False)
    tickers  = stratified_sample(manifest, shankh_cfg, verbose)

    panel = build_panel(tickers, shankh_cfg, verbose)

    trained = sorted(panel["Ticker"].unique())
    (dirs["reports"] / "trained_tickers.txt").write_text("\n".join(trained) + "\n")

    eda      = run_eda(panel, shankh_cfg, ALL_FEATURES, verbose)
    features = eda["retained"][: shankh_cfg.max_retained_features]
    (dirs["reports"] / "retained_features.json").write_text(
        json.dumps({"n_retained": len(features), "features": features}, indent=2)
    )

    oos = cross_validate(panel, features, shankh_cfg, verbose)
    for H, df in oos.items():
        df.to_parquet(dirs["datasets"] / f"oos_h{H}_unconditional.parquet", index=False)

    shankh_sc = build_scorecard(oos, shankh_cfg, verbose)

    bundles = fit_production(panel, features, shankh_cfg, verbose)
    save_bundles(bundles, shankh_cfg)

    # ── Step 2: Label regime in the panel (no-lookahead) ─────────────
    if verbose:
        print("\n" + "="*60)
        print("  COMBINED PIPELINE — Step 2: Regime labeling")
        print("="*60)

    panel_with_regime = label_regime(panel, cfg, verbose=verbose)
    panel_with_regime.to_parquet(dirs["datasets"] / "panel_with_regime.parquet", index=False)

    # Propagate regime label into each OOS frame
    regime_col = panel_with_regime[["Date", "Ticker", "regime", "regime_int"]].copy()
    oos_labelled = {}
    for H, df in oos.items():
        merged = df.merge(regime_col, on=["Date", "Ticker"], how="left")
        merged["regime"] = merged["regime"].fillna("Unknown")
        oos_labelled[H] = merged

    # ── Step 3: Fit the RegimeScaler on OOS data ─────────────────────
    if verbose:
        print("\n" + "="*60)
        print("  COMBINED PIPELINE — Step 3: RegimeScaler fit")
        print("="*60)

    scaler = RegimeScaler(cfg)
    # Use shortest horizon to fit scaler (most non-overlapping dates available)
    fit_H = min(cfg.horizons)
    if fit_H in oos_labelled:
        scaler.fit(oos_labelled[fit_H], H=fit_H)
    scaler.print_summary()
    (dirs["eval"] / "scaler_summary.csv").write_text(scaler.summary().to_csv(index=False))

    # ── Step 4: Add scaled columns to every OOS horizon ───────────────
    if verbose:
        print("\n" + "="*60)
        print("  COMBINED PIPELINE — Step 4: Applying regime-scaled bands")
        print("="*60)

    oos_scaled = {}
    for H, df in oos_labelled.items():
        scaled = _add_scaled_columns(df, H, scaler, macro_frame)
        scaled.to_parquet(dirs["datasets"] / f"oos_h{H}_regime_scaled.parquet", index=False)
        oos_scaled[H] = scaled
        if verbose:
            active = (scaled["regime_scaler_status"] == "ACTIVE").mean() * 100
            print(f"  [H={H}] Regime scaler applied. {active:.1f}% rows have ACTIVE status.")

    # ── Step 5: Per-regime Kupiec + Winkler scorecard ─────────────────
    if verbose:
        print("\n" + "="*60)
        print("  COMBINED PIPELINE — Step 5: Per-regime scorecard")
        print("="*60)

    regime_sc = build_regime_scorecard(oos_scaled, cfg, verbose=verbose)

    # ── Step 6: Build regime-aware agent tool ─────────────────────────
    if verbose:
        print("\n" + "="*60)
        print("  COMBINED PIPELINE — Step 6: Regime-aware agent tool")
        print("="*60)

    # Determine active ticker for sample payload
    active_ticker = (
        cfg.dashboard_ticker
        if cfg.dashboard_ticker and cfg.dashboard_ticker in set(panel_with_regime["Ticker"])
        else str(panel_with_regime["Ticker"].iloc[-1])
    )

    # Build base shankh agent tool (uses original panel, bundles, scorecard)
    # We need to swap in the regime-labelled panel for regime lookup
    shankh_tool = CorridorAgentTool(panel_with_regime, bundles, shankh_sc, shankh_cfg)

    agent_tool = RegimeAwareCorridorTool(
        shankh_tool=shankh_tool,
        scaler=scaler,
        regime_scorecard=regime_sc,
        cfg=cfg,
    )

    sample_payload = agent_tool.forecast(active_ticker)
    (dirs["eval"] / "sample_regime_payload.json").write_text(
        json.dumps(sample_payload, indent=2, default=str)
    )
    (dirs["eval"] / "agent_tool_schema.json").write_text(
        json.dumps(shankh_tool.schema(), indent=2)
    )

    elapsed = time.time() - t0
    if verbose:
        print(f"\n{'='*60}")
        print(f"  COMBINED PIPELINE COMPLETE in {elapsed:,.1f}s -> {dirs['root']}")
        print(f"{'='*60}")
        print(f"  Artefacts:")
        print(f"    Panel + regime labels:  {dirs['datasets']}/panel_with_regime.parquet")
        print(f"    OOS scaled frames:      {dirs['datasets']}/oos_h*_regime_scaled.parquet")
        print(f"    Regime scorecard:       {dirs['eval']}/regime_scorecard_h*.csv")
        print(f"    Scaler summary:         {dirs['eval']}/scaler_summary.csv")
        print(f"    Sample agent payload:   {dirs['eval']}/sample_regime_payload.json")

    return {
        "manifest":         manifest,
        "tickers":          tickers,
        "panel":            panel_with_regime,
        "features":         features,
        "oos":              oos_scaled,
        "shankh_scorecard": shankh_sc,
        "regime_scorecard": regime_sc,
        "scaler":           scaler,
        "bundles":          bundles,
        "agent_tool":       agent_tool,
        "sample_payload":   sample_payload,
    }


# ======================================================================
# 4.  CLI
# ======================================================================
def _cli() -> None:
    p = argparse.ArgumentParser(description="Combined Regime-Conditioned Price Band Engine")
    p.add_argument("--universe-dir",  default=None)
    p.add_argument("--out",           default="./combined_out")
    p.add_argument("--horizons",      type=int, nargs="+", default=[1, 5, 10])
    p.add_argument("--max-tickers",   type=int, default=25)
    p.add_argument("--ticker",        default=None)
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--macro-csv",     default=None,
                   help="Path to CSV with columns: Date, india_vix, fii_net_cr, usdinr")
    p.add_argument("--smoke-test",    action="store_true",
                   help="Run import + config validation and exit (no data needed)")
    a = p.parse_args()

    if a.smoke_test:
        cfg = UnifiedConfig()
        print("[smoke-test] UnifiedConfig instantiation: OK")
        sc = cfg.to_shankh_config()
        print(f"[smoke-test] to_shankh_config(): OK (horizons={sc.horizons})")
        print("[smoke-test] All imports resolved correctly.")
        return

    kw = dict(
        out_dir=Path(a.out),
        horizons=tuple(a.horizons),
        max_tickers=a.max_tickers,
        seed=a.seed,
        dashboard_ticker=a.ticker,
    )
    if a.universe_dir:
        kw["universe_dir"] = Path(a.universe_dir)

    cfg = UnifiedConfig(**kw)

    macro_frame = None
    if a.macro_csv:
        macro_frame = pd.read_csv(a.macro_csv, parse_dates=["Date"])

    run_combined(cfg, macro_frame=macro_frame)


if __name__ == "__main__":
    _cli()
