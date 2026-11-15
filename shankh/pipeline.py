"""
bandforge.pipeline / shankh.pipeline — End-to-End Orchestration
===============================================================

Orchestrates the core quantitative engine:
1. Universe Screening & Liquidity Stratification (Module 2a)
2. Feature Construction & Target Normalization (Module 1: 14 Orthogonal Signals)
3. Stationarity Gating, Relevance & Redundancy Pruning (Module 2b: <=14 Ceiling)
4. Purged/Embargoed Walk-Forward Cross-Validation & Production Fit (Module 3)
5. Metric Scorecard, Econometric Baselines & Agent Tooling (Module 4)
6. Interactive Diagnostic Corridor Dashboard (Module 5)

Usage:
    python -m bandforge.pipeline --universe-dir data/universe --out bandforge_out \
        --max-tickers 25 --horizons 1 5 10 --ticker TCS.NS
"""

# shankh

import argparse
import json
import time
from pathlib import Path

from shankh.config import Config
from shankh.eda import build_manifest, run_eda, screen, stratified_sample
from shankh.evaluate import CorridorAgentTool, build_scorecard
from shankh.features import ALL_FEATURES, build_panel
from shankh.model import cross_validate, fit_production, save_bundles


def run_pipeline(cfg: Config, verbose: bool = True) -> dict:
    t0 = time.time()
    dirs = cfg.dirs()
    cfg.save(dirs["root"] / "config.json")

    # ---------------- Module 2a: Universe selection ----------------
    manifest = build_manifest(cfg, verbose)
    manifest = screen(manifest, cfg)
    manifest.to_csv(dirs["reports"] / "universe_manifest.csv", index=False)
    tickers = stratified_sample(manifest, cfg, verbose)

    # ---------------- Module 1: Features & Targets (14-Feature Stack) ----------------
    panel = build_panel(tickers, cfg, verbose)
    panel.to_parquet(dirs["datasets"] / "panel_master.parquet", index=False)

    # Log tickers that successfully survived history warmup and cleaning
    trained = sorted(panel["Ticker"].unique())
    trained_file = dirs["reports"] / "trained_tickers.txt"
    trained_file.write_text("\n".join(trained) + "\n")
    if verbose:
        print(f"[pipeline] active universe ({len(trained)} tickers) -> {trained_file}")

    # ---------------- Module 2b: Stationarity & EDA Redundancy Pruning ----------------
    eda = run_eda(panel, cfg, ALL_FEATURES, verbose)
    features = eda["retained"][: cfg.max_retained_features]

    # Save auditable feature manifest
    feature_meta = {
        "n_retained": len(features),
        "features": features,
        "spearman_threshold": cfg.spearman_threshold,
        "max_ceiling": cfg.max_retained_features,
    }
    (dirs["reports"] / "retained_features.json").write_text(
        json.dumps(feature_meta, indent=2)
    )
    if verbose:
        print(f"[pipeline] active feature roster ({len(features)} signals): {features}")

    # ---------------- Module 3: Purged Walk-Forward Cross Validation ----------------
    oos = cross_validate(panel, features, cfg, verbose)
    for H, df in oos.items():
        df.to_parquet(dirs["datasets"] / f"oos_predictions_h{H}.parquet", index=False)

    # ---------------- Module 4: Econometric Scorecard & Baselines ----------------
    scorecard = build_scorecard(oos, cfg, verbose)

    # ---------------- Module 3b: Production Refit & Conformal Calibration ----------------
    bundles = fit_production(panel, features, cfg, verbose)
    save_bundles(bundles, cfg)

    # ---------------- Module 4b: LLM Agent Tool Export ----------------
    tool = CorridorAgentTool(panel, bundles, scorecard, cfg)

    # Unified ticker resolution across agent export and dashboard
    if cfg.dashboard_ticker and cfg.dashboard_ticker in set(panel["Ticker"]):
        active_ticker = cfg.dashboard_ticker
    else:
        # Resolve to most liquid or latest available ticker consistently
        active_ticker = str(panel["Ticker"].iloc[-1])

    payload = tool.forecast(active_ticker)
    (dirs["eval"] / "agent_tool_sample_payload.json").write_text(
        json.dumps(payload, indent=2, default=str)
    )
    (dirs["eval"] / "agent_tool_schema.json").write_text(
        json.dumps(tool.schema(), indent=2)
    )

    # ---------------- Module 5: Interactive Diagnostic Dashboard ----------------
    fig_path = None
    try:
        from shankh.dashboard import build_dashboard

        fig_path = build_dashboard(
            oos,
            cfg,
            ticker=active_ticker,
            year=cfg.dashboard_year,
            verbose=verbose,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[pipeline] WARNING: dashboard rendering failed: {exc}")

    if verbose:
        print(f"\n[pipeline] complete in {time.time() - t0:,.1f}s -> {dirs['root']}")

    return {
        "manifest": manifest,
        "tickers": tickers,
        "panel": panel,
        "eda": eda,
        "features": features,
        "oos": oos,
        "scorecard": scorecard,
        "bundles": bundles,
        "agent_tool": tool,
        "sample_payload": payload,
        "dashboard": fig_path,
    }


def _cli() -> None:
    p = argparse.ArgumentParser(description="BE1 Price Band & Volatility Corridor Engine")
    p.add_argument("--universe-dir", default=None, help="Directory containing raw ticker CSVs")
    p.add_argument("--out", default="./bandforge_out", help="Output artifact directory")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 10], help="Forward horizons in bars")
    p.add_argument("--max-tickers", type=int, default=25, help="Number of tickers in stratified sample")
    p.add_argument("--max-features", type=int, default=14, help="Maximum retained features ceiling")
    p.add_argument("--spearman-threshold", type=float, default=0.70, help="Collinearity pruning threshold")
    p.add_argument("--min-rows", type=int, default=1250, help="Minimum bars of history required per ticker")
    p.add_argument("--min-turnover", type=float, default=1.0e7, help="Liquidity floor (INR/day)")
    p.add_argument("--backend", default="auto", choices=["auto", "catboost", "lightgbm", "sklearn"])
    p.add_argument("--n-estimators", type=int, default=450, help="Tree iterations per ensemble")
    p.add_argument("--learning-rate", type=float, default=0.025, help="Gradient booster shrinkage")
    p.add_argument("--min-child-samples", type=int, default=60, help="Minimum leaf sample floor")
    p.add_argument("--point-depth", type=int, default=3, help="Max depth for point drift regressor")
    p.add_argument("--colsample-bytree", type=float, default=0.85, help="Feature bagging ratio")
    p.add_argument("--test-block", type=int, default=126, help="Trading bars per test fold (~6 months)")
    p.add_argument("--cal-block", type=int, default=252, help="Trading bars for conformal calibration (~1 year)")
    p.add_argument("--min-fit-days", type=int, default=504, help="Trading bars minimum for fit window (~2 years)")
    p.add_argument("--ticker", default=None, help="Target ticker for reporting/dashboard")
    p.add_argument("--year", type=int, default=None, help="Year filter for reporting")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    cfg_kwargs = {
        "out_dir": Path(a.out),
        "horizons": tuple(a.horizons),
        "max_tickers": a.max_tickers,
        "max_retained_features": a.max_features,
        "spearman_threshold": a.spearman_threshold,
        "min_rows": a.min_rows,
        "min_median_turnover": a.min_turnover,
        "backend": a.backend,
        "n_estimators": a.n_estimators,
        "learning_rate": a.learning_rate,
        "min_child_samples": a.min_child_samples,
        "point_max_depth": a.point_depth,
        "colsample_bytree": a.colsample_bytree,
        "test_block": a.test_block,
        "cal_block": a.cal_block,
        "min_fit_days": a.min_fit_days,
        "seed": a.seed,
        "dashboard_ticker": a.ticker,
        "dashboard_year": a.year,
    }
    if a.universe_dir is not None:
        cfg_kwargs["universe_dir"] = Path(a.universe_dir)

    cfg = Config(**cfg_kwargs)
    run_pipeline(cfg)


if __name__ == "__main__":
    _cli()