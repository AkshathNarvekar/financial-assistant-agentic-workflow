"""
bandforge.dashboard / shankh.dashboard  —  MODULE 5: Interactive Diagnostic Dashboard
=====================================================================================

Diagnostic visual verification layer:
Row 1: Spot Price, High(t)/Low(t), Calibrated Corridors (68% & 90%), Drift Forecast,
       Horizon-Scaled Bollinger Bands, Realized Forward Extrema, and Independent Breaches.
Row 2: Corridor Width (% spot) vs. Baseline BB Width (%) vs. Rolling Compression Threshold.

Key Features:
* **Horizon-Scaled Bollinger Bands:** Close(t) ± 1.645 * std_20(Close) * sqrt(H).
* **Decoupling Audit:** Calculates and displays the Spearman width correlation
  between the ML corridor and Bollinger Bands directly in the chart header.
* **Simultaneous Breach Resolution:** Independent upper and lower violation markers.
"""

# shankh

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as sps

from shankh.config import Config

PALETTE = {
    # Spot Price & Session Extrema
    "price": "#0f172a",  # Jet Slate Black (spot close)
    "high_low": "#94a3b8",  # Muted Slate dot (session high/low)
    # ML Probabilistic Corridors (Indigo)
    "point": "#d97706",  # Warm Amber Gold (drift forecast)
    "band68": "rgba(99, 102, 241, 0.22)",  # Rich Indigo (68% corridor)
    "band90": "rgba(99, 102, 241, 0.10)",  # Soft Indigo (90% corridor)
    "band_border": "rgba(99, 102, 241, 0.45)",
    # Baseline Bollinger Bands (Slate Gray)
    "bb_line": "#64748b",  # Slate Gray dashdot
    "bb_fill": "rgba(100, 116, 139, 0.07)",  # Subtle Slate wash
    # Realized Market Extrema (Emerald Green)
    "actual": "#059669",  # Deep Emerald (forward extrema lines)
    "actual_band": "rgba(5, 150, 105, 0.12)",  # Mint wash (realized path envelope)
    # Breaches
    "breach_hi": "#dc2626",  # Crimson Red (upper ceiling violation)
    "breach_lo": "#b91c1c",  # Dark Crimson (lower floor violation)
    # Row 2 Synchronized Metrics
    "width": "#6366f1",  # Indigo (ML width)
    "w_bb": "#64748b",  # Slate Gray (BB width)
    "grid": "rgba(148, 163, 184, 0.15)",
}


def _horizon_slice(oos: pd.DataFrame, ticker: str, year: int | None) -> pd.DataFrame:
    d = oos.loc[oos["Ticker"] == ticker].sort_values("Date").copy()
    d["Date"] = pd.to_datetime(d["Date"])
    if year is not None:
        d = d.loc[d["Date"].dt.year == year]
    return d.reset_index(drop=True)


def build_dashboard(
    oos: dict[int, pd.DataFrame],
    cfg: Config,
    ticker: str | None = None,
    year: int | None = None,
    bb_window: int = 20,
    bb_k: float = 1.645,
    verbose: bool = True,
) -> Path:
    """
    Render the multi-horizon corridor diagnostic dashboard to an interactive HTML report
    with integrated Bollinger Band baseline comparisons and correlation metrics.
    """
    horizons = [h for h in cfg.horizons if h in oos and not oos[h].empty]
    if not horizons:
        raise ValueError("No out-of-sample frames available to plot.")

    if ticker is None:
        counts = oos[horizons[0]]["Ticker"].value_counts()
        ticker = str(counts.index[0])

    if year is None:
        yrs = pd.to_datetime(oos[horizons[0]]["Date"]).dt.year
        year = int(yrs.mode().iloc[0])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.74, 0.26],
        subplot_titles=[
            "",
            f"Corridor Width (% spot): Pred 90% vs. Baseline {bb_window}D BB vs. Compression Threshold",
        ],
    )

    base = _horizon_slice(oos[horizons[0]], ticker, year)
    if base.empty:
        raise ValueError(f"No out-of-sample rows found for {ticker} in year {year}.")

    # ---- Static Traces for Session t (Always Visible: Indices 0, 1, 2) ----
    # 0. Close (t)
    fig.add_trace(
        go.Scatter(
            x=base["Date"],
            y=base["close"],
            mode="lines",
            name="Close (t)",
            line=dict(color=PALETTE["price"], width=1.8),
            hovertemplate="Spot Close: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # 1. High (t)
    has_high = "High" in base.columns
    fig.add_trace(
        go.Scatter(
            x=base["Date"],
            y=base["High"] if has_high else base["close"],
            mode="lines",
            name="High (t)",
            line=dict(color=PALETTE["high_low"], width=0.9, dash="dot"),
            hovertemplate="Session High: %{y:.2f}<extra></extra>",
            visible=True if has_high else False,
        ),
        row=1,
        col=1,
    )

    # 2. Low (t)
    has_low = "Low" in base.columns
    fig.add_trace(
        go.Scatter(
            x=base["Date"],
            y=base["Low"] if has_low else base["close"],
            mode="lines",
            name="Low (t)",
            line=dict(color=PALETTE["high_low"], width=0.9, dash="dot"),
            hovertemplate="Session Low: %{y:.2f}<extra></extra>",
            visible=True if has_low else False,
        ),
        row=1,
        col=1,
    )

    trace_map: dict[int, list[int]] = {}
    corrs: dict[int, float] = {}

    for H in horizons:
        d = _horizon_slice(oos[H], ticker, year)
        vis = H == horizons[0]
        idx: list[int] = []

        # ---- Horizon-Scaled Bollinger Band Calculation ----
        bb_std = d["close"].rolling(bb_window, min_periods=max(2, bb_window // 2)).std(ddof=1)
        d["bb_upper"] = d["close"] + bb_k * bb_std * np.sqrt(H / 1.0)
        d["bb_lower"] = d["close"] - bb_k * bb_std * np.sqrt(H / 1.0)

        w_ml = (d["ceil90"] - d["floor90"]) / d["close"] * 100.0
        w_bb = (d["bb_upper"] - d["bb_lower"]) / d["close"] * 100.0

        # Compute rank correlation between ML corridor width and BB width
        valid_w = np.isfinite(w_ml) & np.isfinite(w_bb)
        if valid_w.sum() > 20:
            sp_res = sps.spearmanr(w_ml[valid_w], w_bb[valid_w])
            corr_val = float(getattr(sp_res, "statistic", sp_res[0]))
        else:
            corr_val = 1.0
        corrs[H] = corr_val

        # 1. Baseline Bollinger Bands (Slate Gray)
        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["bb_upper"],
                mode="lines",
                name=f"{H}D BB Upper ({bb_window}D, {bb_k:g}σ)",
                line=dict(color=PALETTE["bb_line"], width=1.1, dash="dashdot"),
                hoverinfo="skip",
                showlegend=False,
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["bb_lower"],
                mode="lines",
                name=f"Baseline {H}D BB ({bb_window}D, {bb_k:g}σ)",
                line=dict(color=PALETTE["bb_line"], width=1.1, dash="dashdot"),
                fill="tonexty",
                fillcolor=PALETTE["bb_fill"],
                hoverinfo="skip",
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        # 2. Outer 90% corridor (Indigo)
        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["ceil90"],
                mode="lines",
                name=f"{H}D 90% Ceil",
                line=dict(color=PALETTE["band_border"], width=0.8),
                hoverinfo="skip",
                showlegend=False,
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["floor90"],
                mode="lines",
                name=f"{H}D 90% Corridor",
                line=dict(color=PALETTE["band_border"], width=0.8),
                fill="tonexty",
                fillcolor=PALETTE["band90"],
                hoverinfo="skip",
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        # 3. Inner 68% corridor (Indigo)
        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["ceil68"],
                mode="lines",
                name=f"{H}D 68% Ceil",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["floor68"],
                mode="lines",
                name=f"{H}D 68% Corridor",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=PALETTE["band68"],
                hoverinfo="skip",
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        # 4. Realized Forward Path Extrema (Max High & Min Low)
        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d[f"fwd_max_{H}"],
                mode="lines",
                name=f"Realized Max High (t+1..t+{H})",
                line=dict(color=PALETTE["actual"], width=1.2, dash="dash"),
                hovertemplate="Realized Forward Max: %{y:.2f}<extra></extra>",
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d[f"fwd_min_{H}"],
                mode="lines",
                name=f"Realized Min Low (t+1..t+{H})",
                line=dict(color=PALETTE["actual"], width=1.2, dash="dash"),
                fill="tonexty",
                fillcolor=PALETTE["actual_band"],
                hovertemplate="Realized Forward Min: %{y:.2f}<extra></extra>",
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        # 5. Conditional Drift Forecast
        custom = np.column_stack(
            [
                d["floor68"],
                d["ceil68"],
                d["floor90"],
                d["ceil90"],
                d[f"fwd_max_{H}"],
                d[f"fwd_min_{H}"],
                d[f"fwd_close_{H}"],
                d["regime"].astype(str),
                d["z_disp"],
            ]
        )
        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["point"],
                mode="lines",
                name=f"{H}D Drift (Point)",
                line=dict(color=PALETTE["point"], width=1.5, dash="dash"),
                customdata=custom,
                hovertemplate=(
                    f"<b>{H}D Forecast (Origin t)</b><br>"
                    "Drift Point: %{y:.2f}<br>"
                    "68% Band: [%{customdata[0]:.2f} – %{customdata[1]:.2f}]<br>"
                    "90% Band: [%{customdata[2]:.2f} – %{customdata[3]:.2f}]<br>"
                    "Realized Reach: [%{customdata[5]:.2f} – %{customdata[4]:.2f}]<br>"
                    "Close @ t+H: %{customdata[6]:.2f}<br>"
                    "Regime: %{customdata[7]} (disp %{customdata[8]:.2f})<extra></extra>"
                ),
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        # 6. Independent High and Low Breach Markers
        is_breach_high = d[f"fwd_max_{H}"] > d["ceil90"]
        is_breach_low = d[f"fwd_min_{H}"] < d["floor90"]

        br_hi = d.loc[is_breach_high]
        fig.add_trace(
            go.Scatter(
                x=br_hi["Date"],
                y=br_hi[f"fwd_max_{H}"],
                mode="markers",
                name=f"{H}D Upper Breach (n={len(br_hi)})",
                marker=dict(color=PALETTE["breach_hi"], size=7, symbol="triangle-up"),
                hovertemplate="Upper Breach: %{y:.2f} on %{x|%d %b %Y}<extra></extra>",
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        br_lo = d.loc[is_breach_low]
        fig.add_trace(
            go.Scatter(
                x=br_lo["Date"],
                y=br_lo[f"fwd_min_{H}"],
                mode="markers",
                name=f"{H}D Lower Breach (n={len(br_lo)})",
                marker=dict(color=PALETTE["breach_lo"], size=7, symbol="triangle-down"),
                hovertemplate="Lower Breach: %{y:.2f} on %{x|%d %b %Y}<extra></extra>",
                visible=vis,
            ),
            row=1,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        # ---- Row 2: ML Width vs. Baseline BB Width vs. Compression ----
        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=w_bb,
                mode="lines",
                name=f"Baseline {H}D BB Width %",
                line=dict(color=PALETTE["w_bb"], width=1.3, dash="dashdot"),
                hovertemplate="BB Width: %{y:.2f}%<extra></extra>",
                visible=vis,
            ),
            row=2,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=w_ml,
                mode="lines",
                name=f"{H}D Pred 90% Width %",
                line=dict(color=PALETTE["width"], width=1.5),
                hovertemplate="Corridor Width: %{y:.2f}%<extra></extra>",
                visible=vis,
            ),
            row=2,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        # Rolling 252-day compression threshold
        roll_thr = w_ml.rolling(252, min_periods=40).quantile(0.33)
        static_fallback = float(np.nanpercentile(w_ml, 33.0))
        comp_line = roll_thr.fillna(static_fallback)

        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=comp_line,
                mode="lines",
                name=f"{H}D Rolling Compression (p33)",
                line=dict(color="#94a3b8", width=1.1, dash="dash"),
                hovertemplate="Compression Threshold: %{y:.2f}%<extra></extra>",
                visible=vis,
            ),
            row=2,
            col=1,
        )
        idx.append(len(fig.data) - 1)

        trace_map[H] = idx

    # ---- Dropdown Menu Controls with Embedded Correlation Metric ----
    buttons = []
    for sel in horizons:
        visible = [False] * len(fig.data)
        visible[0] = True
        visible[1] = True if has_high else False
        visible[2] = True if has_low else False
        for H, ids in trace_map.items():
            for i in ids:
                visible[i] = H == sel
        buttons.append(
            dict(
                label=f"{sel}D Horizon (ρ_BB = {corrs[sel]:.2f})",
                method="update",
                args=[
                    {"visible": visible},
                    {
                        "title.text": (
                            f"<b>{ticker}</b> — {sel}D Calibrated Corridors vs. Horizon-Scaled {bb_window}D BB "
                            f"({year}, OOS | Width Correlation with BB = <b>{corrs[sel]:.2f}</b>)"
                        )
                    },
                ],
            )
        )

    init_h = horizons[0]
    fig.update_layout(
        title=dict(
            text=(
                f"<b>{ticker}</b> — {init_h}D Calibrated Corridors vs. Horizon-Scaled {bb_window}D BB "
                f"({year}, OOS | Width Correlation with BB = <b>{corrs[init_h]:.2f}</b>)"
            ),
            x=0.5,
            y=0.985,
            xanchor="center",
            yanchor="top",
            font=dict(size=14.5),
        ),
        height=940,
        template="plotly_white",
        hovermode="x",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=10.5),
        ),
        margin=dict(l=72, r=28, t=165, b=60),
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                showactive=True,
                active=0,
                x=1.0,
                y=1.12,
                xanchor="right",
                yanchor="top",
                bgcolor="white",
                bordercolor="#cbd5e1",
            )
        ],
    )

    fig.update_yaxes(title_text="Price (INR)", row=1, col=1, gridcolor=PALETTE["grid"])
    fig.update_yaxes(title_text="Width (% of spot)", row=2, col=1, gridcolor=PALETTE["grid"])
    fig.update_xaxes(gridcolor=PALETTE["grid"], row=2, col=1)

    out = cfg.dirs()["figures"] / f"{ticker.lower().replace('.', '_')}_corridors_{year}.html"
    fig.write_html(str(out), include_plotlyjs="cdn")
    if verbose:
        print(f"[Module 5] interactive dashboard saved -> {out}")
    return out