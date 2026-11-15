"""
shankh.diagnostics / bandforge.diagnostics — Skill vs. Persistence Diagnostics
==============================================================================

A price-level chart of "predicted close" vs "actual close" is structurally
deceiving on daily equity bars. The explanation for a forecast that "looks 99%
perfect" is NOT alpha: it is that the point model has collapsed to
persistence (point_t ~= close_t), and close_t ~= close_{t+H} because short-term
returns are small relative to the nominal price scale.

This module provides econometric tests to distinguish genuine directional
alpha from persistence collapse and unconditional secular drift:

1. `point_forecast_report()`:
   - Evaluates Theil's U, Diebold-Mariano (HLN corrected), and return-space Rank IC.
   - Disentangles dynamic timing skill from unconditional equity risk premium (ERP).
   - Computes non-overlapping effective sample sizes (N / H) to prevent autocorrelation bias.

2. `breach_rate_sanity()`:
   - Evaluates empirical path containment against nominal risk budgets.
   - Decomposes breaches into upside breakouts vs. downside violations.

3. `plot_returns_space()`:
   - Visualises predicted vs. realised returns in stationary return space,
     stripping away the unit-root price integration illusion.

Usage:
    python -m shankh.diagnostics --out bandforge_out --ticker TCS.NS --horizon 5
    python -m shankh.diagnostics --parquet bandforge_out/datasets/holdout_tcs_ns_h5.parquet --horizon 5
"""

# shankh

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats as sps

# Dual package import resolution
from shankh.config import Config
from shankh.evaluate import diebold_mariano


# ======================================================================
# 1.  ECONOMETRIC SCORECARD & PERSISTENCE TESTS
# ======================================================================
def point_forecast_report(pred: pd.DataFrame, H: int, ticker: str = "") -> dict:
    """
    Distinguishes genuine directional timing skill from persistence collapse
    and unconditional secular drift in stationary return space.
    """
    need = ["Date", "close", "point", "z_point", "scale", f"fwd_close_{H}"]
    missing = [c for c in need if c not in pred.columns]
    if missing:
        raise ValueError(
            f"pred frame is missing columns {missing}; pass the merged holdout/oos frame."
        )

    d = pred.dropna(subset=need).sort_values("Date").copy()
    close = d["close"].to_numpy(float)
    point = d["point"].to_numpy(float)
    nxt = d[f"fwd_close_{H}"].to_numpy(float)
    z = d["z_point"].to_numpy(float)
    scale = d["scale"].to_numpy(float)

    # Stationary log-return space transformations
    r_hat = z * scale  # predicted log return
    a_r = np.log(nxt / close)  # realised log return

    # Loss evaluations: model vs zero-martingale vs historical mean drift
    e_model = (r_hat - a_r) ** 2
    e_mart = a_r ** 2  # zero-return benchmark
    mean_drift = float(np.mean(a_r))
    e_drift = (a_r - mean_drift) ** 2

    theil_u_mart = float(np.sqrt(e_model.mean() / (e_mart.mean() + 1e-18)))
    theil_u_drift = float(np.sqrt(e_model.mean() / (e_drift.mean() + 1e-18)))

    # Overlapping Diebold-Mariano test with Harvey-Leybourne-Newbold small-sample correction
    per_date = (
        pd.DataFrame({"d": d["Date"].to_numpy(), "m": e_model, "b": e_mart})
        .groupby("d")
        .mean()
    )
    dm = diebold_mariano(per_date["m"].to_numpy(), per_date["b"].to_numpy(), H)

    # Price-level correlations at horizon H
    corr_same = float(np.corrcoef(point, close)[0, 1])
    corr_next = float(np.corrcoef(point, nxt)[0, 1])
    corr_naive = float(np.corrcoef(close, nxt)[0, 1])  # persistence benchmark at horizon H
    edge_over_persistence = corr_next - corr_naive

    # Return-space rank Information Coefficient (IC) and directional accuracy
    valid_r = np.isfinite(r_hat) & np.isfinite(a_r)
    if valid_r.sum() > 20:
        sp_res = sps.spearmanr(r_hat[valid_r], a_r[valid_r])
        rank_ic = float(getattr(sp_res, "statistic", sp_res[0]))
    else:
        rank_ic = 0.0

    dir_acc = (
        float(np.mean(np.sign(r_hat[valid_r]) == np.sign(a_r[valid_r])))
        if valid_r.sum() > 0
        else 0.50
    )

    # Non-overlapping effective sample size
    n_effective = max(1, len(d) // H)

    # Diagnostic verdict classification
    step_name = "t+1" if H == 1 else f"t+{H}"
    if rank_ic < 0.015 and abs(edge_over_persistence) < 0.005:
        if dm["dm_pvalue"] is not None and dm["dm_pvalue"] < 0.05 and dm.get("dm_stat", 0.0) < 0:
            verdict = (
                f"SECULAR DRIFT CAPTURE (NO TIMING ALPHA) — Model captures unconditional "
                f"equity risk premium ({mean_drift * 100:.2f}% avg {H}D move), yielding DM "
                f"significance over zero return, but Rank IC is ~0 ({rank_ic:.4f}) and price edge is zero. "
                f"It adds no dynamic timing over persistence."
            )
        else:
            verdict = (
                f"PERSISTENCE COLLAPSE — Expected for daily equity drift. The point model is "
                f"statistically indistinguishable from 'predict today's price' (Close_t). "
                f"corr(pred, {step_name}) merely reproduces corr(Close_t, {step_name}). "
                f"Tight price alignment is an illusion of scale, not skill. Suppress point forecast."
            )
    elif rank_ic >= 0.02 and edge_over_persistence > 0.005 and (dm["dm_pvalue"] or 1.0) < 0.05:
        verdict = (
            f"GENUINE DIRECTIONAL EDGE — Rank IC ({rank_ic:.4f}) and price correlation "
            f"exceed naive persistence at horizon {H} with statistical significance. "
            f"Directional hit rate = {dir_acc * 100:.1f}%."
        )
    else:
        verdict = (
            f"MARGINAL / NOISY — Point predictions show weak signal (Rank IC {rank_ic:.4f}, "
            f"Theil U {theil_u_mart:.4f}). Rely exclusively on volatility corridor bounds."
        )

    return {
        "ticker": ticker,
        "horizon": H,
        "n_obs": int(len(d)),
        "n_effective_non_overlapping": n_effective,
        "z_point_mean": round(float(z.mean()), 6),
        "z_point_std": round(float(z.std()), 6),
        "implied_avg_abs_move_pct": round(float(np.abs(r_hat).mean()) * 100.0, 4),
        "annualized_implied_drift_pct": round(
            float(z.mean() * scale.mean()) * (252.0 / H) * 100.0, 2
        ),
        "theil_u_vs_martingale": round(theil_u_mart, 4),
        "theil_u_vs_mean_drift": round(theil_u_drift, 4),
        "rank_ic": round(rank_ic, 4),
        "directional_accuracy_pct": round(dir_acc * 100.0, 2),
        "dm_stat": dm["dm_stat"],
        "dm_pvalue": dm["dm_pvalue"],
        "dm_n_periods": dm["n_periods"],
        "corr_pred_vs_close_same_day": round(corr_same, 6),
        "corr_pred_vs_close_horizon": round(corr_next, 6),
        "corr_naive_persistence_baseline": round(corr_naive, 6),
        "edge_over_naive_persistence": round(edge_over_persistence, 6),
        "verdict": verdict,
    }


def breach_rate_sanity(pred: pd.DataFrame, H: int, coverage: float = 0.90) -> dict:
    """
    Validates realized corridor breach rates against nominal risk budgets,
    decomposed into upper breakout vs lower breakdown violations.
    """
    need = [f"fwd_max_{H}", f"fwd_min_{H}", "ceil90", "floor90"]
    d = pred.dropna(subset=need)
    is_hi = d[f"fwd_max_{H}"] > d["ceil90"]
    is_lo = d[f"fwd_min_{H}"] < d["floor90"]
    breach = is_hi | is_lo

    rate = float(breach.mean())
    rate_hi = float(is_hi.mean())
    rate_lo = float(is_lo.mean())
    nominal = 1.0 - coverage

    return {
        "n_obs": int(len(d)),
        "n_breaches_total": int(breach.sum()),
        "n_breaches_upper": int(is_hi.sum()),
        "n_breaches_lower": int(is_lo.sum()),
        "breach_rate_total": round(rate, 4),
        "breach_rate_upper": round(rate_hi, 4),
        "breach_rate_lower": round(rate_lo, 4),
        "nominal_breach_rate": round(nominal, 4),
        "empirical_coverage": round(1.0 - rate, 4),
        "ratio_to_nominal": round(rate / (nominal + 1e-12), 3),
        "read": (
            "Ratio ~ 0.85-1.0 -> Correctly calibrated with conservative monotonic clamping; "
            "Ratio << 0.50 -> Suspiciously wide (over-conservative); "
            "Ratio > 1.15 -> Under-covering (corridor too narrow)."
        ),
    }


def print_report(report: dict, breach: dict | None = None) -> None:
    r = report
    H = r["horizon"]
    target_label = "t+1" if H == 1 else f"t+{H}"

    print(
        f"\n[diagnostics] {r['ticker']} H={H}D Point Forecast — Persistence vs. Skill "
        f"(n={r['n_obs']}, n_eff={r['n_effective_non_overlapping']})"
    )
    print(f"  z_point: mean={r['z_point_mean']:+.6f} sigmas | std={r['z_point_std']:.6f}")
    print(
        f"  Implied Average Move: {r['implied_avg_abs_move_pct']:.4f}% per {H}D "
        f"(~{r['annualized_implied_drift_pct']:+.2f}% annualized drift)"
    )
    print(
        f"  Return-Space Rank IC: {r['rank_ic']:+.4f} | "
        f"Directional Hit Rate: {r['directional_accuracy_pct']:.2f}%"
    )
    print(
        f"  Theil's U (Model / Martingale RMSE): {r['theil_u_vs_martingale']:.4f} "
        f"(1.0 = zero value over 'predict no change')"
    )
    print(f"  Theil's U (Model / Historical Drift): {r['theil_u_vs_mean_drift']:.4f}")
    print(
        f"  Diebold-Mariano vs Zero Return: stat={r['dm_stat']} | "
        f"p={r['dm_pvalue']} (n={r['dm_n_periods']})"
    )
    print(f"  corr(pred, Close date t)         = {r['corr_pred_vs_close_same_day']:.6f}")
    print(f"  corr(pred, Close date {target_label})       = {r['corr_pred_vs_close_horizon']:.6f}")
    print(f"  corr(Close_t, Close_{target_label}) [Naive] = {r['corr_naive_persistence_baseline']:.6f}")
    print(
        f"  Edge Over Naive Persistence      = {r['edge_over_naive_persistence']:+.6f} "
        f"({'~0 -> pred IS persistence' if abs(r['edge_over_naive_persistence']) < 0.005 else 'non-trivial'})"
    )
    print(f"\n  VERDICT: {r['verdict']}")

    if breach is not None:
        print(
            f"\n  90% Corridor Containment Check: "
            f"{breach['n_breaches_total']}/{breach['n_obs']} breaches = {breach['breach_rate_total']:.3f} "
            f"(Empirical Coverage = {breach['empirical_coverage'] * 100:.1f}% vs nominal 90.0%)"
        )
        print(
            f"  Decomposition: Upper Breaches = {breach['breach_rate_upper']:.3f} | "
            f"Lower Breaches = {breach['breach_rate_lower']:.3f}"
        )
        print(f"  Breach Ratio to Nominal: {breach['ratio_to_nominal']:.3f}")
        print(f"  Interpretation: {breach['read']}")


# ======================================================================
# 2.  RETURN-SPACE VISUALIZATION
# ======================================================================
def plot_returns_space(
    pred: pd.DataFrame,
    H: int,
    ticker: str,
    cfg: Config,
    year: int | None = None,
) -> Path:
    """
    Predicted vs realized percentage return over H sessions.
    Removes the price-level unit-root illusion to reveal true variance and timing skill.
    """
    need = ["Date", "close", "point", f"fwd_close_{H}"]
    d = pred.dropna(subset=need).sort_values("Date").copy()
    d["Date"] = pd.to_datetime(d["Date"])
    if year is not None:
        d = d.loc[d["Date"].dt.year == year]
    if d.empty:
        raise ValueError(f"No plottable rows found for {ticker} (year={year}).")

    # Percentage return conversion
    pred_ret = (d["point"] / d["close"] - 1.0) * 100.0
    actual_ret = (d[f"fwd_close_{H}"] / d["close"] - 1.0) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=actual_ret,
            mode="lines+markers",
            name=f"Actual {H}D % Return",
            marker=dict(size=3, color="#059669"),
            line=dict(color="#059669", width=1.2),
            hovertemplate="Actual Return: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=pred_ret,
            mode="lines",
            name=f"Predicted {H}D % Drift",
            line=dict(color="#d97706", width=2.0),
            hovertemplate="Predicted Drift: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line=dict(color="#64748b", width=1, dash="dash"))

    fig.update_layout(
        title=dict(
            text=f"{ticker} — {H}D Stationary Return Space (Price Integration Removed)",
            x=0.5,
            xanchor="center",
            font=dict(size=14.5),
        ),
        template="plotly_white",
        height=480,
        hovermode="x",
        yaxis_title=f"{H}-Day Return (%)",
        xaxis_title="Date",
        margin=dict(l=60, r=30, t=70, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )

    safe = ticker.lower().replace(".", "_") if ticker else "ticker"
    out = cfg.dirs()["figures"] / f"returns_space_{safe}_h{H}.html"
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out


# ======================================================================
# 3.  CLI INTERFACE
# ======================================================================
def _default_holdout_path(cfg: Config, ticker: str, H: int) -> Path:
    safe = ticker.lower().replace(".", "_")
    return cfg.dirs()["datasets"] / f"holdout_{safe}_h{H}.parquet"


def run(
    parquet: Path,
    H: int,
    ticker: str,
    cfg: Config,
    year: int | None,
    verbose: bool = True,
) -> dict:
    pred = pd.read_parquet(parquet)
    report = point_forecast_report(pred, H, ticker or parquet.stem)
    breach = breach_rate_sanity(pred, H) if f"fwd_max_{H}" in pred.columns else None
    if verbose:
        print_report(report, breach)
    fig = plot_returns_space(pred, H, ticker or parquet.stem, cfg, year)
    if verbose:
        print(f"\n[diagnostics] return-space chart saved -> {fig}")
    return {"report": report, "breach": breach, "figure": fig, "pred": pred}


def _cli() -> None:
    p = argparse.ArgumentParser(description="Point forecast persistence vs. skill diagnostics")
    p.add_argument("--out", default="./bandforge_out", help="Directory containing project artifacts")
    p.add_argument("--ticker", default="TCS.NS", help="Ticker symbol to evaluate")
    p.add_argument("--horizon", type=int, required=True, help="Forecast horizon H (e.g. 1, 5, 10)")
    p.add_argument("--parquet", default=None, help="Explicit holdout parquet path")
    p.add_argument("--year", type=int, default=None, help="Year restriction for returns chart")
    a = p.parse_args()

    cfg = Config(out_dir=Path(a.out))
    if a.parquet:
        path = Path(a.parquet)
    elif a.ticker:
        path = _default_holdout_path(cfg, a.ticker, a.horizon)
    else:
        p.error("Specify --ticker or --parquet.")
        return

    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run holdout evaluation first.")

    run(path, a.horizon, a.ticker or "", cfg, a.year)


if __name__ == "__main__":
    _cli()