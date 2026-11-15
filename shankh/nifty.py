"""
run_nifty50_eval.py  —  Nifty 50 In-Depth Ticker-Wise Quantitative Audit
========================================================================

Executes an exhaustive, multi-tier audit across the Nifty 50 index:
1. Master Scorecard: 25+ metrics per constituent (coverage, ECE, width, BB decoupling).
2. Annualized Breach Analytics: Upper/Lower breaches per year and trading-day failure rates.
3. Penetration Severity: Average and peak percentage excursion beyond breached boundaries.
4. Regime-Conditional Breakdown: Performance in COMPRESSION, NEUTRAL, and EXPANSION states.
5. Isolated Workspace Export:
   - `<out>/nifty50/reports/` (CSV scorecards, annual tables, regime files)
   - `<out>/nifty50/ticker_audits/` (Detailed per-ticker JSON audit cards)
   - `<out>/nifty50/figures/` (Interactive Plotly HTML diagnostic charts)

Usage:
    python run_nifty50_eval.py --universe-dir data/universe --out bandforge_out --horizon 5
    python run_nifty50_eval.py --horizon 10 --years 3
    python run_nifty50_eval.py --horizon 1 --no-plots
"""

# shankh

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as sps

# Dual package import resolution
try:
    from shankh.config import EPS, Config
    from shankh.eval_unseen import build_unseen_panel
    from shankh.model import load_bundles, predict_bundle
except (ImportError, ValueError):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from shankh.config import EPS, Config
    from shankh.eval_unseen import build_unseen_panel
    from shankh.model import load_bundles, predict_bundle

NIFTY50_CONSTITUENTS = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJAJFINSV.NS", "BAJFINANCE.NS", "BEL.NS", "BHARTIARTL.NS",
    "BPCL.NS", "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS",
    "INFY.NS", "ITC.NS", "JSWSTEEL.NS", "KOTAKBANK.NS", "LT.NS",
    "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS", "SHRIRAMFIN.NS",
    "SUNPHARMA.NS", "TATACONSUM.NS", "TATAMOTORS.NS", "TATASTEEL.NS", "TCS.NS",
    "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS", "WIPRO.NS",
]

PALETTE = {
    "price": "#0f172a",
    "session_hl": "#94a3b8",
    "point": "#d97706",
    "band90": "rgba(99, 102, 241, 0.12)",
    "band90_border": "rgba(99, 102, 241, 0.45)",
    "band68": "rgba(99, 102, 241, 0.22)",
    "band68_border": "rgba(99, 102, 241, 0.70)",
    "bb_line": "#64748b",
    "bb_fill": "rgba(100, 116, 139, 0.07)",
    "reach_fill": "rgba(5, 150, 105, 0.12)",
    "reach_line": "#059669",
    "terminal_close": "#0284c7",
    "breach_hi": "#dc2626",
    "breach_lo": "#b91c1c",
    "w_pred": "#6366f1",
    "w_real": "#059669",
    "w_bb": "#64748b",
    "grid": "rgba(148, 163, 184, 0.14)",
}


def resolve_ticker_path(universe_dir: Path, symbol: str) -> Path | None:
    candidates = [
        universe_dir / f"{symbol}.csv",
        universe_dir / f"{symbol.replace('.NS', '')}.csv",
        universe_dir / f"{symbol.lower()}.csv",
        universe_dir / f"{symbol.lower().replace('.ns', '')}.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def init_workspace(base_out_dir: Path) -> dict[str, Path]:
    root = base_out_dir / "nifty50"
    d = {
        "root": root,
        "reports": root / "reports",
        "ticker_audits": root / "ticker_audits",
        "figures": root / "figures",
    }
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def longest_consecutive_run(bool_series: np.ndarray) -> int:
    """Computes the maximum consecutive run of True values."""
    max_run = current_run = 0
    for v in bool_series:
        if v:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 0
    return max_run


def plot_ticker_dashboard(
    df: pd.DataFrame,
    horizon: int,
    ticker: str,
    save_path: Path,
    lookback_years: float = 2.0,
    bb_window: int = 20,
    bb_k: float = 1.645,
) -> Path:
    d = df.sort_values("Date").copy()
    d["Date"] = pd.to_datetime(d["Date"])

    close = d["close"].to_numpy(float)
    bb_std = d["close"].rolling(bb_window, min_periods=max(2, bb_window // 2)).std(ddof=1).to_numpy(float)
    d["bb_upper"] = close + (bb_k * bb_std * np.sqrt(horizon / 1.0))
    d["bb_lower"] = close - (bb_k * bb_std * np.sqrt(horizon / 1.0))

    full_min = d["Date"].min()
    full_max = d["Date"].max()
    view_start = max(full_min, full_max - pd.DateOffset(days=int(lookback_years * 365.25)))

    title_html = (
        f"<b>{ticker}</b> — {horizon}D Corridor Audit vs. Baseline {bb_window}D BB ({bb_k:g}σ)<br>"
        f"<span style='font-size: 11px; color: #475569;'>"
        f"Default View: Last {lookback_years:g}Y ({view_start.strftime('%d %b %Y')} to {full_max.strftime('%d %b %Y')}) "
        f"| Full History: {full_min.strftime('%d %b %Y')} to {full_max.strftime('%d %b %Y')}</span>"
    )

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.74, 0.26],
        subplot_titles=["", f"Corridor Width (% spot): Pred 90% vs Baseline {bb_window}D BB vs Realized {horizon}D Reach"],
    )

    # Row 1 Traces
    fig.add_trace(go.Scatter(x=d["Date"], y=d["close"], mode="lines", name="Close (t)",
                             line=dict(color=PALETTE["price"], width=1.8),
                             hovertemplate="Spot Close: %{y:.2f}<extra></extra>"), row=1, col=1)

    if "High" in d.columns:
        fig.add_trace(go.Scatter(x=d["Date"], y=d["High"], mode="lines", name="High (t)", visible="legendonly",
                                 line=dict(color=PALETTE["session_hl"], width=1.0, dash="dot"),
                                 hovertemplate="Session High: %{y:.2f}<extra></extra>"), row=1, col=1)
    if "Low" in d.columns:
        fig.add_trace(go.Scatter(x=d["Date"], y=d["Low"], mode="lines", name="Low (t)", visible="legendonly",
                                 line=dict(color=PALETTE["session_hl"], width=1.0, dash="dot"),
                                 hovertemplate="Session Low: %{y:.2f}<extra></extra>"), row=1, col=1)

    # Bollinger Bands
    fig.add_trace(go.Scatter(x=d["Date"], y=d["bb_upper"], mode="lines",
                             line=dict(color=PALETTE["bb_line"], width=1.1, dash="dashdot"),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["Date"], y=d["bb_lower"], mode="lines", name=f"Baseline {bb_window}D BB ({bb_k:g}σ)",
                             line=dict(color=PALETTE["bb_line"], width=1.1, dash="dashdot"),
                             fill="tonexty", fillcolor=PALETTE["bb_fill"], hoverinfo="skip"), row=1, col=1)

    # Corridors
    fig.add_trace(go.Scatter(x=d["Date"], y=d["ceil90"], mode="lines", line=dict(color=PALETTE["band90_border"], width=0.8),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["Date"], y=d["floor90"], mode="lines", name="Pred 90% Corridor",
                             line=dict(color=PALETTE["band90_border"], width=0.8), fill="tonexty",
                             fillcolor=PALETTE["band90"], hoverinfo="skip"), row=1, col=1)

    fig.add_trace(go.Scatter(x=d["Date"], y=d["ceil68"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["Date"], y=d["floor68"], mode="lines", name="Pred 68% Corridor", line=dict(width=0),
                             fill="tonexty", fillcolor=PALETTE["band68"], hoverinfo="skip"), row=1, col=1)

    fig.add_trace(go.Scatter(x=d["Date"], y=d["point"], mode="lines", name="Pred Drift",
                             line=dict(color=PALETTE["point"], width=1.5, dash="dash"),
                             hovertemplate="Pred Drift: %{y:.2f}<extra></extra>"), row=1, col=1)

    fig.add_trace(go.Scatter(x=d["Date"], y=d[f"fwd_max_{horizon}"], mode="lines",
                             name=f"Realized Max High (t+1..t+{horizon})",
                             line=dict(color=PALETTE["reach_line"], width=1.2, dash="dash"),
                             hovertemplate="Realized Forward Max: %{y:.2f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["Date"], y=d[f"fwd_min_{horizon}"], mode="lines",
                             name=f"Realized Min Low (t+1..t+{horizon})",
                             line=dict(color=PALETTE["reach_line"], width=1.2, dash="dash"),
                             fill="tonexty", fillcolor=PALETTE["reach_fill"],
                             hovertemplate="Realized Forward Min: %{y:.2f}<extra></extra>"), row=1, col=1)

    fig.add_trace(go.Scatter(x=d["Date"], y=d[f"fwd_close_{horizon}"], mode="lines",
                             name=f"Realized Close (t+{horizon})",
                             line=dict(color=PALETTE["terminal_close"], width=1.4, dash="dot"),
                             hovertemplate="Realized Close @ t+H: %{y:.2f}<extra></extra>"), row=1, col=1)

    # Breaches
    is_hi = d[f"fwd_max_{horizon}"] > d["ceil90"]
    is_lo = d[f"fwd_min_{horizon}"] < d["floor90"]
    br_hi = d.loc[is_hi]
    br_lo = d.loc[is_lo]

    if not br_hi.empty:
        fig.add_trace(go.Scatter(x=br_hi["Date"], y=br_hi[f"fwd_max_{horizon}"], mode="markers",
                                 name=f"Upper Breach (n={len(br_hi)})",
                                 marker=dict(color=PALETTE["breach_hi"], size=7, symbol="triangle-up"),
                                 hovertemplate="Upper Breach: %{y:.2f} on %{x|%d %b %Y}<extra></extra>"), row=1, col=1)
    if not br_lo.empty:
        fig.add_trace(go.Scatter(x=br_lo["Date"], y=br_lo[f"fwd_min_{horizon}"], mode="markers",
                                 name=f"Lower Breach (n={len(br_lo)})",
                                 marker=dict(color=PALETTE["breach_lo"], size=7, symbol="triangle-down"),
                                 hovertemplate="Lower Breach: %{y:.2f} on %{x|%d %b %Y}<extra></extra>"), row=1, col=1)

    # Row 2 Traces (Width)
    w_pred = (d["ceil90"] - d["floor90"]) / close * 100.0
    w_real = (d[f"fwd_max_{horizon}"] - d[f"fwd_min_{horizon}"]) / close * 100.0
    w_bb = (d["bb_upper"] - d["bb_lower"]) / close * 100.0

    fig.add_trace(go.Scatter(x=d["Date"], y=w_real, mode="lines", name="Realized Reach %",
                             line=dict(color=PALETTE["w_real"], width=1.5),
                             hovertemplate="Realized Reach: %{y:.2f}%<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=d["Date"], y=w_bb, mode="lines", name=f"Baseline {bb_window}D BB Width %",
                             line=dict(color=PALETTE["w_bb"], width=1.3, dash="dashdot"),
                             hovertemplate=f"Baseline {bb_window}D BB Width: %{{y:.2f}}%<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=d["Date"], y=w_pred, mode="lines", name="Pred 90% Width %",
                             line=dict(color=PALETTE["w_pred"], width=1.5),
                             hovertemplate="Pred 90% Width: %{y:.2f}%<extra></extra>"), row=2, col=1)

    fig.update_layout(
        title=dict(text=title_html, x=0.5, y=0.985, xanchor="center", yanchor="top", font=dict(size=14)),
        height=940, template="plotly_white", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=10.5)),
        margin=dict(l=70, r=40, t=165, b=60),
    )
    fig.update_xaxes(
        range=[view_start.strftime("%Y-%m-%d"), full_max.strftime("%Y-%m-%d")],
        rangeslider=dict(visible=False),
        rangeselector=dict(
            buttons=list([
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(count=2, label="2Y", step="year", stepmode="backward"),
                dict(count=5, label="5Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ]),
            bgcolor="#f8fafc", activecolor="#e2e8f0", font=dict(size=10, color="#1e293b"), x=0.0, y=1.00
        ),
        gridcolor=PALETTE["grid"], row=1, col=1
    )
    fig.update_xaxes(range=[view_start.strftime("%Y-%m-%d"), full_max.strftime("%Y-%m-%d")], gridcolor=PALETTE["grid"], row=2, col=1)
    fig.update_yaxes(title_text="Price (INR)", row=1, col=1, gridcolor=PALETTE["grid"])
    fig.update_yaxes(title_text="Width (% spot)", row=2, col=1, gridcolor=PALETTE["grid"])

    fig.write_html(str(save_path), include_plotlyjs="cdn")
    return save_path


def run_detailed_nifty50_audit(
    cfg: Config,
    horizon: int = 5,
    bb_window: int = 20,
    bb_k: float = 1.645,
    lookback_years: float = 2.0,
    make_plots: bool = True,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    t0 = time.time()
    workspace = init_workspace(cfg.out_dir)
    bundles = load_bundles(cfg)

    if horizon not in bundles:
        raise RuntimeError(f"Horizon bundle H={horizon} not found in {cfg.dirs()['models']}.")

    bundle = bundles[horizon]
    panel_path = cfg.dirs()["datasets"] / "panel_master.parquet"
    if panel_path.exists():
        master_panel = pd.read_parquet(panel_path)
        base_tickers = set(master_panel["Ticker"].unique())
    else:
        master_panel = pd.DataFrame()
        base_tickers = set()

    if verbose:
        print(f"\n{'='*115}")
        print(f"SHANKH QUANT ENGINE — DETAILED NIFTY 50 TICKER-WISE QUANTITATIVE AUDIT")
        print(f"Horizon: H={horizon}D | BB Window: {bb_window}D ({bb_k:g}σ) | Generate Plots: {make_plots}")
        print(f"Destination Workspace: {workspace['root']}")
        print(f"{'='*115}\n")

    master_records = []
    annual_records = []
    regime_records = []

    for idx, symbol in enumerate(NIFTY50_CONSTITUENTS, 1):
        csv_path = resolve_ticker_path(cfg.universe_dir, symbol)
        if csv_path is None:
            if verbose:
                print(f"[{idx:02d}/50] [SKIP] {symbol:<14} -> File not found.")
            continue

        try:
            # 1. Acquire Context
            if symbol in base_tickers and not master_panel.empty:
                sub = master_panel.loc[master_panel["Ticker"] == symbol].copy()
                is_holdout = False
            else:
                _, sub = build_unseen_panel(symbol, cfg, allow_short=True, verbose=False)
                is_holdout = True

            # 2. Model Predictions
            pred = predict_bundle(bundle, sub)
            keep = [
                "Date", "Ticker", "High", "Low", "Close",
                f"fwd_max_{horizon}", f"fwd_min_{horizon}", f"fwd_close_{horizon}",
                f"y_up_{horizon}", f"y_dn_{horizon}", f"y_drift_{horizon}",
                f"scale_{horizon}", "sigma_yz20",
            ]
            tst = sub[[c for c in keep if c in sub.columns]].reset_index(drop=True)
            merged = pred.merge(tst, on=["Date", "Ticker"], suffixes=("", "_actual"))
            df = merged.dropna(subset=[f"fwd_max_{horizon}", f"fwd_min_{horizon}", "ceil90", "floor90"]).copy()

            n_obs = len(df)
            if n_obs < 50:
                if verbose:
                    print(f"[{idx:02d}/50] [SKIP] {symbol:<14} -> Insufficient valid rows ({n_obs}).")
                continue

            years_evaluated = n_obs / 252.0

            # 3. Bollinger Band Calculation
            close = df["close"].to_numpy(float)
            bb_std = df["close"].rolling(bb_window, min_periods=max(2, bb_window // 2)).std(ddof=1).to_numpy(float)
            bb_upper = close + (bb_k * bb_std * np.sqrt(horizon / 1.0))
            bb_lower = close - (bb_k * bb_std * np.sqrt(horizon / 1.0))

            w_model_pct = (df["ceil90"] - df["floor90"]).to_numpy(float) / close * 100.0
            w_bb_pct = (bb_upper - bb_lower) / close * 100.0

            # 4. Breach Mechanics & Severity Calculations
            fmax = df[f"fwd_max_{horizon}"].to_numpy(float)
            fmin = df[f"fwd_min_{horizon}"].to_numpy(float)
            ceil90 = df["ceil90"].to_numpy(float)
            floor90 = df["floor90"].to_numpy(float)

            is_hi = fmax > ceil90
            is_lo = fmin < floor90
            is_both = is_hi & is_lo
            is_any = is_hi | is_lo

            n_tot = int(is_any.sum())
            n_hi = int(is_hi.sum())
            n_lo = int(is_lo.sum())
            n_both = int(is_both.sum())

            # Breach frequencies and annualizations
            pct_tot = (n_tot / n_obs) * 100.0
            pct_hi = (n_hi / n_obs) * 100.0
            pct_lo = (n_lo / n_obs) * 100.0

            annual_tot = n_tot / years_evaluated
            annual_hi = n_hi / years_evaluated
            annual_lo = n_lo / years_evaluated

            emp_cov_90 = (1.0 - (n_tot / n_obs)) * 100.0
            ece_90 = abs((emp_cov_90 / 100.0) - 0.9000) * 100.0

            # Breach Penetration Depth (% excursion beyond boundary)
            pen_hi = ((fmax[is_hi] - ceil90[is_hi]) / (ceil90[is_hi] + EPS)) * 100.0 if n_hi > 0 else np.array([0.0])
            pen_lo = ((floor90[is_lo] - fmin[is_lo]) / (floor90[is_lo] + EPS)) * 100.0 if n_lo > 0 else np.array([0.0])

            mean_pen_hi = float(np.mean(pen_hi))
            max_pen_hi = float(np.max(pen_hi))
            mean_pen_lo = float(np.mean(pen_lo))
            max_pen_lo = float(np.max(pen_lo))

            max_streak = longest_consecutive_run(is_any)

            # 5. Width & Decoupling
            valid_w = np.isfinite(w_model_pct) & np.isfinite(w_bb_pct)
            if valid_w.sum() > 20:
                sp_res = sps.spearmanr(w_model_pct[valid_w], w_bb_pct[valid_w])
                corr_bb = float(getattr(sp_res, "statistic", sp_res[0]))
            else:
                corr_bb = 1.0

            mean_w_model = float(np.mean(w_model_pct[valid_w]))
            mean_w_bb = float(np.mean(w_bb_pct[valid_w]))
            width_ratio_bb = mean_w_model / (mean_w_bb + EPS)
            width_advantage = (1.0 - width_ratio_bb) * 100.0

            bb_mirror = bool(corr_bb > 0.85 and width_ratio_bb >= 0.98)
            decoupled = bool(corr_bb < 0.80)

            # 6. Regime Breakdown (COMPRESSION vs NEUTRAL vs EXPANSION)
            regime_col = df["regime"] if "regime" in df.columns else pd.Series(["NEUTRAL"] * n_obs)
            for reg in ["COMPRESSION", "NEUTRAL", "EXPANSION"]:
                m_reg = (regime_col == reg).to_numpy()
                n_reg = int(m_reg.sum())
                if n_reg > 0:
                    cov_reg = float((1.0 - is_any[m_reg].mean()) * 100.0)
                    w_reg = float(w_model_pct[m_reg].mean())
                else:
                    cov_reg, w_reg = np.nan, np.nan
                regime_records.append(
                    {
                        "Ticker": symbol,
                        "Regime": reg,
                        "Bars": n_reg,
                        "Share_%": round((n_reg / n_obs) * 100.0, 1),
                        "Coverage_90_%": round(cov_reg, 2),
                        "Width_Model_%": round(w_reg, 2),
                    }
                )

            # 7. Plots
            plot_file = None
            if make_plots:
                safe_ticker = symbol.lower().replace(".", "_")
                plot_dest = workspace["figures"] / f"{safe_ticker}_h{horizon}.html"
                try:
                    plot_ticker_dashboard(
                        df, horizon, symbol, plot_dest,
                        lookback_years=lookback_years,
                        bb_window=bb_window, bb_k=bb_k
                    )
                    plot_file = str(plot_dest.name)
                except Exception as p_exc:  # noqa: BLE001
                    print(f"    [plot warning] {symbol}: {p_exc}")

            # 8. Store Granular Ticker Audit JSON Card
            ticker_audit_card = {
                "ticker": symbol,
                "type": "Holdout" if is_holdout else "BaseTrain",
                "sample_info": {
                    "start_date": str(df["Date"].min().date()),
                    "end_date": str(df["Date"].max().date()),
                    "total_bars": n_obs,
                    "years_evaluated": round(years_evaluated, 2),
                },
                "path_containment": {
                    "nominal_target_%": 90.0,
                    "empirical_coverage_%": round(emp_cov_90, 2),
                    "calibration_error_%": round(ece_90, 2),
                    "status": "PASS" if emp_cov_90 >= 88.5 else "UNDER",
                },
                "breach_analytics": {
                    "total_breaches": n_tot,
                    "total_breach_rate_%": round(pct_tot, 2),
                    "annual_breaches_per_year": round(annual_tot, 1),
                    "upper_breaches": n_hi,
                    "upper_breach_rate_%": round(pct_hi, 2),
                    "upper_breaches_per_year": round(annual_hi, 1),
                    "lower_breaches": n_lo,
                    "lower_breach_rate_%": round(pct_lo, 2),
                    "lower_breaches_per_year": round(annual_lo, 1),
                    "simultaneous_double_breaches": n_both,
                    "max_consecutive_breach_streak_days": max_streak,
                },
                "penetration_severity": {
                    "mean_upper_penetration_%": round(mean_pen_hi, 2),
                    "max_upper_penetration_%": round(max_pen_hi, 2),
                    "mean_lower_penetration_%": round(mean_pen_lo, 2),
                    "max_lower_penetration_%": round(max_pen_lo, 2),
                },
                "bollinger_band_decoupling": {
                    "width_model_%": round(mean_w_model, 2),
                    "width_bb_%": round(mean_w_bb, 2),
                    "width_ratio_vs_bb": round(width_ratio_bb, 3),
                    "width_advantage_%": round(width_advantage, 1),
                    "correlation_with_bb_width": round(corr_bb, 3),
                    "decoupling_status": "DECOUPLED" if decoupled else ("MIRROR" if bb_mirror else "OK"),
                },
            }
            audit_dest = workspace["ticker_audits"] / f"{symbol.lower().replace('.', '_')}_audit_h{horizon}.json"
            audit_dest.write_text(json.dumps(ticker_audit_card, indent=2))

            # Master table record
            master_records.append(
                {
                    "Ticker": symbol,
                    "Type": "Holdout" if is_holdout else "BaseTrain",
                    "Bars": n_obs,
                    "Years": round(years_evaluated, 1),
                    "PICP_90_%": round(emp_cov_90, 2),
                    "ECE_90_%": round(ece_90, 2),
                    "Tot_Breaches": n_tot,
                    "Tot_Breach_%": round(pct_tot, 2),
                    "Breaches/Yr": round(annual_tot, 1),
                    "Upper/Yr": round(annual_hi, 1),
                    "Lower/Yr": round(annual_lo, 1),
                    "Double_Breaches": n_both,
                    "Max_Streak_Days": max_streak,
                    "Mean_Up_Pen_%": round(mean_pen_hi, 1),
                    "Mean_Dn_Pen_%": round(mean_pen_lo, 1),
                    "Width_Model_%": round(mean_w_model, 2),
                    "Width_BB_%": round(mean_w_bb, 2),
                    "WidthRatio_vs_BB": round(width_ratio_bb, 3),
                    "Width_Adv_%": round(width_advantage, 1),
                    "Corr_width_BB": round(corr_bb, 3),
                    "Status": "DECOUPLED" if decoupled else ("MIRROR" if bb_mirror else "OK"),
                }
            )

            # Annual breach summary record
            annual_records.append(
                {
                    "Ticker": symbol,
                    "Years_Tested": round(years_evaluated, 1),
                    "Total_Trading_Days": n_obs,
                    "Total_Breaches/Yr": round(annual_tot, 1),
                    "Total_Breach_Rate_%": round(pct_tot, 2),
                    "Upper_Breaches/Yr": round(annual_hi, 1),
                    "Upper_Breach_Rate_%": round(pct_hi, 2),
                    "Lower_Breaches/Yr": round(annual_lo, 1),
                    "Lower_Breach_Rate_%": round(pct_lo, 2),
                    "Simultaneous/Yr": round(n_both / years_evaluated, 2),
                    "Nominal_Budget/Yr": 25.2,
                }
            )

            if verbose:
                tag = "OK" if emp_cov_90 >= 88.5 else "UNDER"
                plot_str = f"| Plot -> {plot_file}" if plot_file else ""
                print(
                    f"[{idx:02d}/50] [DONE] {symbol:<14} | {years_evaluated:>4.1f}Y ({n_obs:>5}b) | "
                    f"PICP: {emp_cov_90:>5.1f}% [{tag}] | "
                    f"Annual Breaches: {annual_tot:>4.1f}/yr (Up:{annual_hi:>4.1f} Dn:{annual_lo:>4.1f}) | "
                    f"Width: {width_advantage:>+5.1f}% vs BB | "
                    f"BB_corr: {corr_bb:>+5.2f} {plot_str}"
                )

        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[{idx:02d}/50] [ERROR] {symbol:<14} -> {exc}")

    if not master_records:
        raise RuntimeError("No Nifty 50 constituents were successfully evaluated.")

    master_df = pd.DataFrame(master_records).sort_values("Ticker").reset_index(drop=True)
    annual_df = pd.DataFrame(annual_records).sort_values("Total_Breaches/Yr", ascending=False).reset_index(drop=True)
    regime_df = pd.DataFrame(regime_records).sort_values(["Ticker", "Regime"]).reset_index(drop=True)

    # Save all structured reports into nifty50/reports/
    master_csv = workspace["reports"] / f"nifty50_master_scorecard_h{horizon}.csv"
    annual_csv = workspace["reports"] / f"nifty50_annual_breach_analytics_h{horizon}.csv"
    regime_csv = workspace["reports"] / f"nifty50_regime_breakdown_h{horizon}.csv"
    summary_json = workspace["reports"] / f"nifty50_executive_summary_h{horizon}.json"

    master_df.to_csv(master_csv, index=False)
    annual_df.to_csv(annual_csv, index=False)
    regime_df.to_csv(regime_csv, index=False)

    # Portfolio level metadata
    tot_obs = int(master_df["Bars"].sum())
    tot_breaches = int(master_df["Tot_Breaches"].sum())
    tot_hi = int((annual_df["Upper_Breach_Rate_%"] * annual_df["Total_Trading_Days"] / 100.0).sum())
    tot_lo = int((annual_df["Lower_Breach_Rate_%"] * annual_df["Total_Trading_Days"] / 100.0).sum())
    mean_cov = float(master_df["PICP_90_%"].mean())
    mean_w_adv = float(master_df["Width_Adv_%"].mean())
    mean_corr = float(master_df["Corr_width_BB"].mean())
    n_dec = int((master_df["Status"] == "DECOUPLED").sum())
    n_mirr = int((master_df["Status"] == "MIRROR").sum())

    exec_summary = {
        "evaluation_scope": {
            "constituents_tested": len(master_df),
            "total_trading_bars": tot_obs,
            "average_years_per_ticker": round(master_df["Years"].mean(), 2),
            "horizon_days": horizon,
        },
        "path_enclosure_performance": {
            "nominal_target_%": 90.0,
            "index_mean_coverage_%": round(mean_cov, 2),
            "total_breach_rate_%": round((tot_breaches / tot_obs) * 100.0, 2),
            "total_breaches": tot_breaches,
            "total_upper_breaches": tot_hi,
            "total_lower_breaches": tot_lo,
            "mean_upper_breaches_per_stock_year": round(annual_df["Upper_Breaches/Yr"].mean(), 1),
            "mean_lower_breaches_per_stock_year": round(annual_df["Lower_Breaches/Yr"].mean(), 1),
            "mean_total_breaches_per_stock_year": round(annual_df["Total_Breaches/Yr"].mean(), 1),
            "nominal_budget_breaches_per_stock_year": 25.2,
        },
        "bollinger_band_decoupling": {
            "mean_width_advantage_%": round(mean_w_adv, 2),
            "mean_correlation_with_bb": round(mean_corr, 3),
            "decoupled_constituents": f"{n_dec}/{len(master_df)} ({(n_dec/len(master_df))*100:.1f}%)",
            "mirrored_constituents": f"{n_mirr}/{len(master_df)}",
        },
        "execution_time_seconds": round(time.time() - t0, 1),
    }
    summary_json.write_text(json.dumps(exec_summary, indent=2))

    # Terminal formatting: 1. Master Scorecard
    print(f"\n\n{'='*130}")
    print(f"NIFTY 50 MASTER SCORECARD (H={horizon}D) — 50 TICKER CROSS-SECTION")
    print(f"{'='*130}")
    cols_scorecard = [
        "Ticker", "Type", "Years", "PICP_90_%", "Tot_Breach_%", "Breaches/Yr",
        "Upper/Yr", "Lower/Yr", "Mean_Up_Pen_%", "Mean_Dn_Pen_%",
        "WidthRatio_vs_BB", "Width_Adv_%", "Corr_width_BB", "Status"
    ]
    print(master_df[cols_scorecard].to_string(index=False))

    # Terminal formatting: 2. Annual Breach Frequency Table
    print(f"\n\n{'='*130}")
    print(f"NIFTY 50 ANNUAL BREACH FREQUENCY & RATE BREAKDOWN (H={horizon}D)")
    print(f"{'='*130}")
    cols_annual = [
        "Ticker", "Years_Tested", "Total_Breaches/Yr", "Total_Breach_Rate_%",
        "Upper_Breaches/Yr", "Upper_Breach_Rate_%", "Lower_Breaches/Yr", "Lower_Breach_Rate_%", "Nominal_Budget/Yr"
    ]
    print(annual_df[cols_annual].head(15).to_string(index=False))
    print(f"  [... {len(annual_df)-15} remaining tickers saved in {annual_csv.name} ...]")

    # Terminal summary block
    print(f"\n{'-'*130}")
    print(f"PORTFOLIO-LEVEL AUDIT SUMMARY ({len(master_df)} Stocks Evaluated Across {tot_obs:,} Bars):")
    print(f"  • Index Mean 90% Path Coverage:         {mean_cov:.2f}% (Nominal Target: 90.00%)")
    print(f"  • Annual Average Breaches per Stock:    {annual_df['Total_Breaches/Yr'].mean():.1f} days / yr (Nominal Budget: 25.2 days / yr)")
    print(f"  • Upper Violations per Stock:           {annual_df['Upper_Breaches/Yr'].mean():.1f} days / yr ({annual_df['Upper_Breach_Rate_%'].mean():.2f}% trading-day rate)")
    print(f"  • Lower Violations per Stock:           {annual_df['Lower_Breaches/Yr'].mean():.1f} days / yr ({annual_df['Lower_Breach_Rate_%'].mean():.2f}% trading-day rate)")
    print(f"  • Average Width Savings vs. BB:         {mean_w_adv:+.1f}% tighter than Bollinger Bands")
    print(f"  • Average Correlation with BB Width:    {mean_corr:+.3f} (Decoupled: {n_dec}/{len(master_df)} | Mirrored: {n_mirr}/{len(master_df)})")
    print(f"  • Master Reports Generated:             {master_csv}")
    print(f"                                          {annual_csv}")
    print(f"                                          {regime_csv}")
    print(f"                                          {summary_json}")
    print(f"  • Granular Ticker JSON Audits (50):     {workspace['ticker_audits']}/")
    if make_plots:
        print(f"  • Interactive Dashboards Saved (50):    {workspace['figures']}/")
    print(f"  • Total Execution Time:                 {time.time() - t0:.1f}s")
    print(f"{'='*130}\n")

    return {
        "master": master_df,
        "annual": annual_df,
        "regime": regime_df,
    }


def _cli() -> None:
    p = argparse.ArgumentParser(description="Detailed Ticker-Wise Quantitative Evaluation over Nifty 50")
    p.add_argument("--universe-dir", default="./data/universe", help="Directory containing ticker CSV files")
    p.add_argument("--out", default="./bandforge_out", help="Project output artifact directory")
    p.add_argument("--horizon", type=int, default=10, help="Forecast horizon H in trading bars")
    p.add_argument("--bb-window", type=int, default=10, help="Bollinger Band rolling window (default: 20)")
    p.add_argument("--bb-k", type=float, default=1.645, help="Bollinger Band standard deviation multiplier (default: 1.645)")
    p.add_argument("--years", type=float, default=2.0, help="Default lookback years displayed on interactive charts (default: 2.0)")
    p.add_argument("--no-plots", action="store_true", help="Skip generating Plotly HTML charts to accelerate run")
    args = p.parse_args()

    cfg = Config(
        universe_dir=Path(args.universe_dir),
        out_dir=Path(args.out),
        horizons=(args.horizon,),
    )
    run_detailed_nifty50_audit(
        cfg,
        horizon=args.horizon,
        bb_window=args.bb_window,
        bb_k=args.bb_k,
        lookback_years=args.years,
        make_plots=not args.no_plots,
        verbose=True,
    )


if __name__ == "__main__":
    _cli()