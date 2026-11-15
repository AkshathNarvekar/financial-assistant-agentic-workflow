"""
shankh.eval_unseen / bandforge.eval_unseen — Out-of-Universe Holdout Testing
=============================================================================

Evaluates saved production bundles (fit on the stratified training universe)
on an unseen ticker that was never part of training or calibration:

1.  Rebuilds feature panel for [base training tickers + held-out ticker]
    through the identical `build_panel` pipeline (14 orthogonal signals)
    so cross-sectional indicators and market breadth are accurately evaluated.
2.  Scores predictions against actual forward extremes (max High, min Low)
    and terminal closes at H = 1, 5, 10 using econometric scorecards.
3.  Compares predicted 90% corridors against horizon-scaled Bollinger Bands (BB)
    and computes the rank decoupling correlation (Corr_width_BB).
4.  Generates an interactive Plotly HTML report with independent upper/lower
    breach detection, high-contrast palette, and dynamic range selectors.

Usage:
    python -m shankh.eval_unseen --ticker TCS.NS
    python -m shankh.eval_unseen --ticker RELIANCE.NS --years 3
    python -m shankh.eval_unseen --ticker INFY.NS --horizons 1 5
    python -m shankh.eval_unseen --ticker FIVESTAR.NS --allow-short
    python -m shankh.eval_unseen --list
"""

# shankh

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats as sps

# Dual package import resolution
try:
    from .config import Config
    from .evaluate import score_horizon
    from .features import build_panel, load_ohlcv
    from .model import load_bundles, predict_bundle
except (ImportError, ValueError):
    from shankh.config import Config
    from shankh.evaluate import score_horizon
    from shankh.features import build_panel, load_ohlcv
    from shankh.model import load_bundles, predict_bundle

# =====================================================================
# UNSEEN CANDIDATE REGISTRY
# =====================================================================
REASON_UNSEEN_ELIGIBLE = [
    "AAVAS.NS", "ABB.NS", "ABCAPITAL.NS", "ABFRL.NS", "ACC.NS", "ADANIENT.NS",
    "ADANIGREEN.NS", "ADANIPORTS.NS", "ADANIPOWER.NS", "AIAENG.NS",
    "AJANTPHARM.NS", "ALKEM.NS", "ALOKINDS.NS", "AMBER.NS", "AMBUJACEM.NS",
    "APLAPOLLO.NS", "APLLTD.NS", "APOLLOHOSP.NS", "APOLLOTYRE.NS",
    "ASHOKLEY.NS", "ASIANPAINT.NS", "ASTERDM.NS", "ASTRAL.NS", "ATGL.NS",
    "ATUL.NS", "AUBANK.NS", "AUROPHARMA.NS", "AXISBANK.NS", "BAJAJ-AUTO.NS",
    "BAJAJFINSV.NS", "BAJAJHLDNG.NS", "BALKRISIND.NS", "BALRAMCHIN.NS",
    "BANDHANBNK.NS", "BANKBARODA.NS", "BANKINDIA.NS", "BATAINDIA.NS",
    "BCG.NS", "BDL.NS", "BEL.NS", "BEML.NS", "BERGEPAINT.NS", "BHARTIARTL.NS",
    "BHEL.NS", "BIOCON.NS", "BIRLACORPN.NS", "BLS.NS", "BORORENEW.NS",
    "BOSCHLTD.NS", "BPCL.NS", "BRITANNIA.NS", "BSOFT.NS", "CANBK.NS",
    "CDSL.NS", "CEATLTD.NS", "CENTRALBK.NS", "CENTURYPLY.NS", "CENTURYTEX.NS",
    "CESC.NS", "CGPOWER.NS", "CHAMBLFERT.NS", "CIEINDIA.NS", "CIPLA.NS",
    "COCHINSHIP.NS", "COFORGE.NS", "COLPAL.NS", "CONCOR.NS", "CREDITACC.NS",
    "CRISIL.NS", "CROMPTON.NS", "CUB.NS", "CUMMINSIND.NS", "CYIENT.NS",
    "DABUR.NS", "DALBHARAT.NS", "DELTACORP.NS", "DIVISLAB.NS", "DIXON.NS",
    "DLF.NS", "DMART.NS", "DRREDDY.NS", "ECLERX.NS", "EICHERMOT.NS",
    "EIDPARRY.NS", "EMAMILTD.NS", "ENDURANCE.NS", "ENGINERSIN.NS",
    "ERIS.NS", "ESCORTS.NS", "EXIDEIND.NS", "FINCABLES.NS", "FORTIS.NS",
    "GALAXYSURF.NS", "GESHIP.NS", "GICRE.NS", "GLAXO.NS", "GLENMARK.NS",
    "GMMPFAUDLR.NS", "GMRINFRA.NS", "GNFC.NS", "GODREJCP.NS", "GPPL.NS",
    "GRANULES.NS", "GRASIM.NS", "GSFC.NS", "GSPL.NS", "GUJALKALI.NS",
    "GUJGASLTD.NS", "HAL.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDCOPPER.NS", "HINDUNILVR.NS",
    "HUDCO.NS", "IBULHSGFIN.NS", "ICICIBANK.NS", "ICICIGI.NS",
    "ICICIPRULI.NS", "IDBI.NS", "IDEA.NS", "IDFC.NS", "IDFCFIRSTB.NS",
    "IEX.NS", "IIFL.NS", "INDHOTEL.NS", "INDIACEM.NS", "INDIANB.NS",
    "INDIGO.NS", "INDUSTOWER.NS", "INFIBEAM.NS", "INFY.NS", "INTELLECT.NS",
    "IOB.NS", "IOC.NS", "IPCALAB.NS", "IRB.NS", "IRCON.NS", "ISEC.NS",
    "ITC.NS", "ITI.NS", "JINDALSAW.NS", "JINDALSTEL.NS", "JKCEMENT.NS",
    "JKLAKSHMI.NS", "JSL.NS", "JSWENERGY.NS", "JSWSTEEL.NS", "JUBLFOOD.NS",
    "JUBLPHARMA.NS", "JUSTDIAL.NS", "JYOTHYLAB.NS", "KAJARIACER.NS",
    "KARURVYSYA.NS", "KEI.NS", "KOTAKBANK.NS", "LALPATHLAB.NS",
    "LAURUSLABS.NS", "LEMONTREE.NS", "LICHSGFIN.NS", "LT.NS", "LTIM.NS",
    "LTTS.NS", "LUPIN.NS", "LUXIND.NS", "M&M.NS", "M&MFIN.NS",
    "MANAPPURAM.NS", "MARUTI.NS", "MASTEK.NS", "MCDOWELL-N.NS", "MCX.NS",
    "MFSL.NS", "MGL.NS", "MHRIL.NS", "MMTC.NS", "MOTHERSON.NS",
    "MOTILALOFS.NS", "MPHASIS.NS", "MRF.NS", "MUTHOOTFIN.NS", "NAM-INDIA.NS",
    "NATCOPHARM.NS", "NATIONALUM.NS", "NAUKRI.NS", "NAVINFLUOR.NS",
    "NBCC.NS", "NH.NS", "NHPC.NS", "NIACL.NS", "NMDC.NS", "NTPC.NS",
    "OBEROIRLTY.NS", "OFSS.NS", "OIL.NS", "ONGC.NS", "ORIENTELEC.NS",
    "PAGEIND.NS", "PEL.NS", "PERSISTENT.NS", "PETRONET.NS", "PFIZER.NS",
    "PHOENIXLTD.NS", "PIDILITIND.NS", "PNB.NS", "PNBHOUSING.NS",
    "PNCINFRA.NS", "POWERGRID.NS", "PRAJIND.NS", "PRSMJOHNSN.NS",
    "QUESS.NS", "RADICO.NS", "RALLIS.NS", "RAMCOCEM.NS", "RCF.NS",
    "RECLTD.NS", "RELAXO.NS", "RELIANCE.NS", "RENUKA.NS", "RITES.NS",
    "SAIL.NS", "SBILIFE.NS", "SBIN.NS", "SFL.NS", "SHARDACROP.NS",
    "SHOPERSTOP.NS", "SHREECEM.NS", "SHRIRAMFIN.NS", "SIEMENS.NS",
    "SJVN.NS", "SOBHA.NS", "SRF.NS", "STLTECH.NS", "SUNPHARMA.NS",
    "SUNTECK.NS", "SUNTV.NS", "SUZLON.NS", "SWANENERGY.NS", "SYMPHONY.NS",
    "SYNGENE.NS", "TANLA.NS", "TATACHEM.NS", "TATACOMM.NS", "TATACONSUM.NS",
    "TATAELXSI.NS", "TATAMOTORS.NS", "TATAPOWER.NS", "TATASTEEL.NS",
    "TEAMLEASE.NS", "TEJASNET.NS", "THERMAX.NS", "TIINDIA.NS", "TITAN.NS",
    "TORNTPHARM.NS", "TORNTPOWER.NS", "TRENT.NS", "TRIVENI.NS",
    "TTKPRESTIG.NS", "TTML.NS", "TV18BRDCST.NS", "TVSMOTOR.NS", "UBL.NS",
    "UCOBANK.NS", "ULTRACEMCO.NS", "UNIONBANK.NS", "UPL.NS", "VBL.NS",
    "VEDL.NS", "VGUARD.NS", "VINATIORGA.NS", "VIPIND.NS", "VMART.NS",
    "VOLTAS.NS", "WELSPUNLIV.NS", "WIPRO.NS", "YESBANK.NS", "ZEEL.NS",
    "ZYDUSLIFE.NS",
]

REASON_UNSEEN_SCREENED = [
    "360ONE.NS", "3MINDIA.NS", "AARTIDRUGS.NS", "AARTIIND.NS",
    "ABBOTINDIA.NS", "ACI.NS", "ADANIENSOL.NS", "AEGISCHEM.NS", "AETHER.NS",
    "AFFLE.NS", "ALKYLAMINE.NS", "ALLCARGO.NS", "ANGELONE.NS", "ANURAS.NS",
    "APARINDS.NS", "APTUS.NS", "ARE&M.NS", "ASAHIINDIA.NS",
    "AVANTIFEED.NS", "AWL.NS", "BALAMINES.NS", "BBTC.NS", "BIKAJI.NS",
    "BLUEDART.NS", "BLUESTARCO.NS", "BRIGADE.NS", "CAMPUS.NS", "CAMS.NS",
    "CANFINHOME.NS", "CARBORUNIV.NS", "CASTROLIND.NS", "CCL.NS",
    "CERA.NS", "CGCL.NS", "CHALET.NS", "CHEMPLASTS.NS", "CHOLAFIN.NS",
    "CHOLAHLDNG.NS", "CLEAN.NS", "CONCORDBIO.NS", "COROMANDEL.NS",
    "CRAFTSMAN.NS", "CSBBANK.NS", "DATAPATTNS.NS", "DCMSHRIRAM.NS",
    "DEEPAKFERT.NS", "DEEPAKNTR.NS", "DELHIVERY.NS", "DEVYANI.NS",
    "EASEMYTRIP.NS", "EIHOTEL.NS", "ELGIEQUIP.NS", "EPIGRAL.NS",
    "EPL.NS", "EQUITASBNK.NS", "FACT.NS", "FDC.NS", "FEDERALBNK.NS",
    "FINPIPE.NS", "FIVESTAR.NS", "FLUOROCHEM.NS", "FSL.NS", "GAEL.NS",
    "GAIL.NS", "GILLETTE.NS", "GLAND.NS", "GLS.NS", "GOCOLORS.NS",
    "GODFRYPHLP.NS", "GODREJIND.NS", "GPIL.NS", "GRAPHITE.NS",
    "GRINDWELL.NS", "GRINFRA.NS", "HAPPSTMNDS.NS", "HEG.NS", "HFCL.NS",
    "HINDZINC.NS", "HLEGLAS.NS", "HOMEFIRST.NS", "HONAUT.NS",
    "INDIAMART.NS", "INDIGOPNTS.NS", "INGERRAND.NS", "IRCTC.NS",
    "IRFC.NS", "JAMNAAUTO.NS", "JBCHEPHARM.NS", "JBMA.NS", "JKPAPER.NS",
    "JUBLINGREA.NS", "KALYANKJIL.NS", "KANSAINER.NS", "KAYNES.NS",
    "KFINTECH.NS", "KIMS.NS", "KNRCON.NS", "KPIL.NS", "KPITTECH.NS",
    "KPRMILL.NS", "KRBL.NS", "KSB.NS", "LATENTVIEW.NS", "LAXMIMACH.NS",
    "LICI.NS", "LINDEINDIA.NS", "LODHA.NS", "LXCHEM.NS", "MAHABANK.NS",
    "MAHLIFE.NS", "MANKIND.NS", "MANYAVAR.NS", "MAPMYINDIA.NS",
    "MARICO.NS", "MAXHEALTH.NS", "MAZDOCK.NS", "MEDANTA.NS",
    "MEDPLUS.NS", "METROBRAND.NS", "METROPOLIS.NS", "MINDACORP.NS",
    "MRPL.NS", "MSUMI.NS", "MTARTECH.NS", "NAZARA.NS", "NCC.NS",
    "NESTLEIND.NS", "NETWORK18.NS", "NSLNISP.NS", "NUVOCO.NS", "NYKAA.NS",
    "OLECTRA.NS", "PATANJALI.NS", "PAYTM.NS", "PCBL.NS", "PGHH.NS",
    "PGHL.NS", "POLICYBZR.NS", "POLYCAB.NS", "POLYMED.NS", "POLYPLEX.NS",
    "POONAWALLA.NS", "POWERINDIA.NS", "PPLPHARMA.NS", "PRINCEPIPE.NS",
    "PVRINOX.NS", "RAIN.NS", "RAINBOW.NS", "RAJESHEXPO.NS",
    "RATNAMANI.NS", "RBA.NS", "RHIM.NS", "ROSSARI.NS", "ROUTE.NS",
    "RTNINDIA.NS", "RVNL.NS", "SAFARI.NS", "SANOFI.NS", "SAPPHIRE.NS",
    "SAREGAMA.NS", "SBICARD.NS", "SCHAEFFLER.NS", "SHYAMMETL.NS",
    "SKFINDIA.NS", "SOLARINDS.NS", "SONACOMS.NS", "SONATSOFTW.NS",
    "SPARC.NS", "STARHEALTH.NS", "SUMICHEM.NS", "SUNDARMFIN.NS",
    "SUNDRMFAST.NS", "SUPRAJIT.NS", "SUPREMEIND.NS", "SUVENPHAR.NS",
    "SWSOLAR.NS", "SYRMA.NS", "TATAINVEST.NS", "TATAMTRDVR.NS", "TCS.NS",
    "TIMKEN.NS", "TRIDENT.NS", "TRITURBINE.NS", "UJJIVANSFB.NS",
    "UNOMINDA.NS", "USHAMART.NS", "UTIAMC.NS", "VAIBHAVGBL.NS",
    "VIJAYA.NS", "VTL.NS", "WELCORP.NS", "WESTLIFE.NS", "WHIRLPOOL.NS",
    "ZENSARTECH.NS", "ZFCVINDIA.NS", "ZOMATO.NS",
]

ALL_UNSEEN = REASON_UNSEEN_ELIGIBLE + REASON_UNSEEN_SCREENED

# High-contrast color palette
PALETTE = {
    "price": "#0f172a",  # Jet Slate Black
    "session_hl": "#94a3b8",  # Muted Slate dot
    "point": "#d97706",  # Warm Amber Gold
    "band90": "rgba(99, 102, 241, 0.12)",
    "band90_border": "rgba(99, 102, 241, 0.45)",
    "band68": "rgba(99, 102, 241, 0.22)",
    "band68_border": "rgba(99, 102, 241, 0.70)",
    "bb_line": "#64748b",  # Slate Gray
    "bb_fill": "rgba(100, 116, 139, 0.07)",
    "reach_fill": "rgba(5, 150, 105, 0.12)",
    "reach_line": "#059669",  # Deep Emerald
    "terminal_close": "#0284c7",  # Ocean Cyan Blue
    "breach_hi": "#dc2626",  # Crimson Red
    "breach_lo": "#b91c1c",  # Dark Crimson
    "w_pred": "#6366f1",  # Indigo
    "w_real": "#059669",  # Emerald
    "w_bb": "#64748b",  # Slate Gray
    "grid": "rgba(148, 163, 184, 0.14)",
}


# ======================================================================
# 1.  PANEL RECONSTRUCTION & TESTING CONTEXT
# ======================================================================
def load_base_tickers(cfg: Config) -> list[str]:
    p = cfg.dirs()["datasets"] / "panel_master.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found — run the main training pipeline first.")
    return sorted(pd.read_parquet(p, columns=["Ticker"])["Ticker"].unique())


def build_unseen_panel(
    test_ticker: str,
    cfg: Config,
    allow_short: bool = False,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rebuild the panel with base tickers + unseen ticker to calculate valid cross-sectional
    breadth and rankings (14-feature stack) without retraining model parameters.
    """
    base = load_base_tickers(cfg)
    if test_ticker in base:
        raise ValueError(
            f"{test_ticker} was in the training panel; it is not an unseen holdout asset."
        )

    src = cfg.universe_dir / f"{test_ticker}.csv"
    if not src.exists():
        raise FileNotFoundError(f"{src} not found in universe directory.")

    raw_ohlcv = load_ohlcv(src, adjust=cfg.price_col_adjust)
    n_raw = len(raw_ohlcv)
    usable = max(0, n_raw - cfg.min_history_warmup)

    if n_raw < cfg.min_rows:
        if not allow_short:
            raise RuntimeError(
                f"{test_ticker} has only {n_raw} rows (< min_rows={cfg.min_rows}). "
                f"Pass --allow-short to force holdout evaluation."
            )
        if usable < 126:
            raise RuntimeError(
                f"{test_ticker} has only {usable} usable rows after warmup ({cfg.min_history_warmup}). "
                f"Requires at least 126 bars (~6 months) for statistically defensible evaluation."
            )
        if verbose:
            print(
                f"  [holdout] WARNING: {test_ticker} has {n_raw} rows (< min_rows={cfg.min_rows}); "
                f"evaluating on ~{usable} usable rows (--allow-short)."
            )

    build_cfg = cfg if n_raw >= cfg.min_rows else _lowrow_config(cfg)
    panel = build_panel(base + [test_ticker], build_cfg, verbose)
    sub = panel.loc[panel["Ticker"] == test_ticker].copy()
    if sub.empty:
        raise RuntimeError(f"{test_ticker} produced no valid rows in the rebuilt panel.")
    return panel, sub


def _lowrow_config(cfg: Config) -> Config:
    c = copy.copy(cfg)
    c.min_rows = 1
    return c


# ======================================================================
# 2.  OUT-OF-UNIVERSE SCORECARD
# ======================================================================
def score_unseen(
    sub: pd.DataFrame,
    bundles: dict,
    cfg: Config,
    verbose: bool = True,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    rows = []
    oos: dict[int, pd.DataFrame] = {}

    for H in cfg.horizons:
        if H not in bundles:
            continue
        pred = predict_bundle(bundles[H], sub)
        keep = [
            "Date",
            "Ticker",
            "High",
            "Low",
            "Close",
            f"fwd_max_{H}",
            f"fwd_min_{H}",
            f"fwd_close_{H}",
            f"y_up_{H}",
            f"y_dn_{H}",
            f"y_drift_{H}",
            f"y_disp_{H}",
            f"scale_{H}",
            "sigma_yz20",
        ]
        tst = sub[keep].reset_index(drop=True)
        pred = pred.merge(tst, on=["Date", "Ticker"], suffixes=("", "_actual"))
        pred = pred.loc[pred[f"fwd_max_{H}"].notna()].reset_index(drop=True)
        oos[H] = pred

        sc = score_horizon(pred, H, cfg)
        sc["ticker"] = str(sub["Ticker"].iloc[0])
        sc["n_rows_tested"] = int(len(pred))
        rows.append(sc)

        if verbose:
            print(
                f"  H={H:>2} {sc.get('period', '')} | rows {len(pred):,} | "
                f"PICP_path 90={sc.get('PICP_path_90', np.nan):.3f} (ECE {sc.get('ECE_path_90', np.nan):.3f}) | "
                f"WidthRatio90/B1C {sc.get('WidthRatio_90_vs_B1C', np.nan):.3f} | "
                f"BB_corr {sc.get('Corr_width_BB', np.nan):.3f} | "
                f"Theil-U {sc.get('Theil_U', np.nan):.3f} | "
                f"Rank-IC {sc.get('Rank_IC', np.nan):.3f}"
            )

    scorecard = pd.DataFrame(rows).set_index("Horizon")
    return oos, scorecard


# ======================================================================
# 3.  DIAGNOSTIC VISUALIZATION WITH HORIZON-SCALED BB BASELINE
# ======================================================================
def plot_unseen(
    pred: pd.DataFrame,
    H: int,
    ticker: str,
    cfg: Config,
    year: int | None = None,
    lookback_years: float = 2.0,
    bb_window: int = 20,
    bb_k: float = 1.645,
) -> Path:
    d = (
        pred.sort_values("Date")
        .dropna(
            subset=[
                "floor68",
                "ceil68",
                "floor90",
                "ceil90",
                "point",
                f"fwd_max_{H}",
                f"fwd_min_{H}",
                f"fwd_close_{H}",
            ]
        )
        .copy()
    )

    d["Date"] = pd.to_datetime(d["Date"])
    if year is not None:
        d = d.loc[d["Date"].dt.year == year]
    if d.empty:
        raise ValueError(f"No plottable rows found for {ticker} (year={year}).")

    # ---- Horizon-Scaled Rolling Bollinger Band Baseline (Spot Anchored) ----
    bb_std = d["close"].rolling(bb_window, min_periods=max(2, bb_window // 2)).std(ddof=1)
    d["bb_upper"] = d["close"] + bb_k * bb_std * np.sqrt(H / 1.0)
    d["bb_lower"] = d["close"] - bb_k * bb_std * np.sqrt(H / 1.0)

    # Standardized width calculations
    w_pred = (d["ceil90"] - d["floor90"]) / d["close"] * 100.0
    w_real = (d[f"fwd_max_{H}"] - d[f"fwd_min_{H}"]) / d["close"] * 100.0
    w_bb = (d["bb_upper"] - d["bb_lower"]) / d["close"] * 100.0

    # Calculate rank correlation between ML corridor width and BB width
    valid_w = np.isfinite(w_pred) & np.isfinite(w_bb)
    if valid_w.sum() > 20:
        sp_res = sps.spearmanr(w_pred[valid_w], w_bb[valid_w])
        corr_val = float(getattr(sp_res, "statistic", sp_res[0]))
    else:
        corr_val = 1.0

    full_min = d["Date"].min()
    full_max = d["Date"].max()
    view_start = full_max - pd.DateOffset(days=int(lookback_years * 365.25))
    if view_start < full_min:
        view_start = full_min

    title_html = (
        f"<b>{ticker}</b> — {H}D Holdout Test: Calibrated Corridors vs. Horizon-Scaled {bb_window}D BB ({bb_k:g}σ)<br>"
        f"<span style='font-size: 11.5px; color: #475569;'>"
        f"<b>Width Correlation with BB:</b> {corr_val:.2f} | "
        f"<b>Default View:</b> Last {lookback_years:g}Y ({view_start.strftime('%d %b %Y')} to {full_max.strftime('%d %b %Y')}) | "
        f"<b>Full Range:</b> {full_min.strftime('%d %b %Y')} to {full_max.strftime('%d %b %Y')}</span>"
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.74, 0.26],
        subplot_titles=[
            "",
            f"Corridor Width (% spot): Pred 90% vs. Baseline {bb_window}D BB vs. Realized {H}D Reach",
        ],
    )

    # ---- Row 1: Session Reference Bars ----
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d["close"],
            mode="lines",
            name="Close (t)",
            line=dict(color=PALETTE["price"], width=1.8),
            hovertemplate="Spot Close: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if "High" in d.columns:
        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["High"],
                mode="lines",
                name="High (t)",
                visible="legendonly",
                line=dict(color=PALETTE["session_hl"], width=1.0, dash="dot"),
                hovertemplate="Session High: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if "Low" in d.columns:
        fig.add_trace(
            go.Scatter(
                x=d["Date"],
                y=d["Low"],
                mode="lines",
                name="Low (t)",
                visible="legendonly",
                line=dict(color=PALETTE["session_hl"], width=1.0, dash="dot"),
                hovertemplate="Session Low: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # ---- Row 1: Baseline Bollinger Band (Slate Gray) ----
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d["bb_upper"],
            mode="lines",
            line=dict(color=PALETTE["bb_line"], width=1.1, dash="dashdot"),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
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
        ),
        row=1,
        col=1,
    )

    # ---- Row 1: Calibrated Corridors (Indigo) ----
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d["ceil90"],
            mode="lines",
            line=dict(color=PALETTE["band90_border"], width=0.8),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d["floor90"],
            mode="lines",
            name="Pred 90% Corridor",
            line=dict(color=PALETTE["band90_border"], width=0.8),
            fill="tonexty",
            fillcolor=PALETTE["band90"],
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d["ceil68"],
            mode="lines",
            line=dict(color=PALETTE["band68_border"], width=0.8),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d["floor68"],
            mode="lines",
            name="Pred 68% Corridor",
            line=dict(color=PALETTE["band68_border"], width=0.8),
            fill="tonexty",
            fillcolor=PALETTE["band68"],
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # Predicted drift
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d["point"],
            mode="lines",
            name="Pred Drift",
            line=dict(color=PALETTE["point"], width=1.6, dash="dash"),
            hovertemplate="Pred Drift: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # ---- Row 1: Realized Forward Path Extrema (Emerald Green) ----
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d[f"fwd_max_{H}"],
            mode="lines",
            name=f"Realized Max High (t+1..t+{H})",
            line=dict(color=PALETTE["reach_line"], width=1.2, dash="dash"),
            hovertemplate="Realized Forward Max: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d[f"fwd_min_{H}"],
            mode="lines",
            name=f"Realized Min Low (t+1..t+{H})",
            line=dict(color=PALETTE["reach_line"], width=1.2, dash="dash"),
            fill="tonexty",
            fillcolor=PALETTE["reach_fill"],
            hovertemplate="Realized Forward Min: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=d[f"fwd_close_{H}"],
            mode="lines",
            name=f"Realized Close (t+{H})",
            line=dict(color=PALETTE["terminal_close"], width=1.4, dash="dot"),
            hovertemplate="Realized Terminal Close: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # ---- Row 1: Independent Upper & Lower Breach Markers ----
    is_breach_high = d[f"fwd_max_{H}"] > d["ceil90"]
    is_breach_low = d[f"fwd_min_{H}"] < d["floor90"]

    br_hi = d.loc[is_breach_high]
    if not br_hi.empty:
        fig.add_trace(
            go.Scatter(
                x=br_hi["Date"],
                y=br_hi[f"fwd_max_{H}"],
                mode="markers",
                name=f"Upper Breach (n={len(br_hi)})",
                marker=dict(color=PALETTE["breach_hi"], size=7, symbol="triangle-up"),
                hovertemplate="Upper Breach: %{y:.2f} on %{x|%d %b %Y}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    br_lo = d.loc[is_breach_low]
    if not br_lo.empty:
        fig.add_trace(
            go.Scatter(
                x=br_lo["Date"],
                y=br_lo[f"fwd_min_{H}"],
                mode="markers",
                name=f"Lower Breach (n={len(br_lo)})",
                marker=dict(color=PALETTE["breach_lo"], size=7, symbol="triangle-down"),
                hovertemplate="Lower Breach: %{y:.2f} on %{x|%d %b %Y}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # ---- Row 2: Standardized Corridor Width Comparison ----
    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=w_real,
            mode="lines",
            name="Realized Reach %",
            line=dict(color=PALETTE["w_real"], width=1.5),
            hovertemplate="Realized Reach: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=w_bb,
            mode="lines",
            name=f"Baseline {H}D BB Width %",
            line=dict(color=PALETTE["w_bb"], width=1.3, dash="dashdot"),
            hovertemplate="BB Width: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=d["Date"],
            y=w_pred,
            mode="lines",
            name="Pred 90% Width %",
            line=dict(color=PALETTE["w_pred"], width=1.5),
            hovertemplate="Pred 90% Width: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=dict(
            text=title_html,
            x=0.5,
            y=0.985,
            xanchor="center",
            yanchor="top",
            font=dict(size=14.5),
        ),
        height=960,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5),
        ),
        margin=dict(l=70, r=40, t=165, b=60),
    )

    fig.update_xaxes(
        range=[view_start.strftime("%Y-%m-%d"), full_max.strftime("%Y-%m-%d")],
        rangeslider=dict(visible=False),
        rangeselector=dict(
            buttons=list(
                [
                    dict(count=6, label="6M", step="month", stepmode="backward"),
                    dict(count=1, label="1Y", step="year", stepmode="backward"),
                    dict(count=2, label="2Y", step="year", stepmode="backward"),
                    dict(count=5, label="5Y", step="year", stepmode="backward"),
                    dict(step="all", label="All"),
                ]
            ),
            bgcolor="#f8fafc",
            activecolor="#e2e8f0",
            font=dict(size=10, color="#1e293b"),
            x=0.0,
            y=1.00,
        ),
        gridcolor=PALETTE["grid"],
        row=1,
        col=1,
    )
    fig.update_xaxes(
        range=[view_start.strftime("%Y-%m-%d"), full_max.strftime("%Y-%m-%d")],
        gridcolor=PALETTE["grid"],
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Price (INR)", row=1, col=1, gridcolor=PALETTE["grid"])
    fig.update_yaxes(title_text="Width (% spot)", row=2, col=1, gridcolor=PALETTE["grid"])

    safe = ticker.lower().replace(".", "_")
    out = cfg.dirs()["figures"] / f"holdout_{safe}_h{H}.html"
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out


# ======================================================================
# 4.  CLI ORCHESTRATION
# ======================================================================
def evaluate_unseen(
    ticker: str,
    cfg: Config,
    year: int | None = None,
    lookback_years: float = 2.0,
    bb_window: int = 20,
    bb_k: float = 1.645,
    allow_short: bool = False,
    verbose: bool = True,
) -> dict:
    if ticker not in ALL_UNSEEN and verbose:
        print(f"WARNING: {ticker} is not in the pre-compiled unseen candidate registry.")

    dirs = cfg.dirs()
    cfg.save(dirs["root"] / "config_holdout.json")

    if verbose:
        print(f"[holdout] building panel context for {ticker} ...")
    panel, sub = build_unseen_panel(ticker, cfg, allow_short, verbose)
    bundles = load_bundles(cfg)
    if not bundles:
        raise RuntimeError("No production bundles found — execute pipeline training first.")

    if verbose:
        print(
            f"[holdout] scoring {ticker} across {len(sub):,} bars "
            f"({sub['Date'].min().date()}..{sub['Date'].max().date()})"
        )
    oos, scorecard = score_unseen(sub, bundles, cfg, verbose)

    safe = ticker.lower().replace(".", "_")
    scorecard.to_csv(dirs["eval"] / f"holdout_{safe}_scorecard.csv")

    figures = {}
    for H, pred in oos.items():
        pred.to_parquet(dirs["datasets"] / f"holdout_{safe}_h{H}.parquet", index=False)
        try:
            figures[H] = plot_unseen(
                pred,
                H,
                ticker,
                cfg,
                year=year,
                lookback_years=lookback_years,
                bb_window=bb_window,
                bb_k=bb_k,
            )
        except ValueError as exc:
            if verbose:
                print(f"  [plot] H={H}: {exc}")

    if verbose:
        cols = [
            "Horizon",
            "n_obs",
            "PICP_path_68",
            "PICP_path_90",
            "Width_pct_90",
            "WidthRatio_90_vs_B1C",
            "Corr_width_BB",
            "Theil_U",
            "Rank_IC",
            "BB_MIRROR",
            "POINT_COLLAPSE",
            "CORRIDOR_COLLAPSE",
        ]
        print("\n[holdout] Scorecard Summary (Out-of-Universe Asset Evaluation):")
        print(scorecard[[c for c in cols if c in scorecard.columns]].to_string())

    return {
        "panel": panel,
        "subject": sub,
        "oos": oos,
        "scorecard": scorecard,
        "figures": figures,
    }


def _cli() -> None:
    p = argparse.ArgumentParser(
        description="Holdout evaluation on unseen tickers with BB decoupling checks"
    )
    p.add_argument("--ticker", default=None, help="Target ticker symbol (e.g. RELIANCE.NS)")
    p.add_argument("--out", default="./bandforge_out", help="Output directory")
    p.add_argument("--year", type=int, default=None, help="Year restriction for charts (e.g. 2024)")
    p.add_argument(
        "--years",
        type=float,
        default=2.0,
        help="Default lookback years displayed on chart (default: 2.0)",
    )
    p.add_argument(
        "--bb-window",
        type=int,
        default=20,
        help="Bollinger Band rolling window (default: 20)",
    )
    p.add_argument(
        "--bb-k",
        type=float,
        default=1.645,
        help="Bollinger Band multiplier (default: 1.645 for 90%% coverage)",
    )
    p.add_argument("--horizons", type=int, nargs="+", default=None)
    p.add_argument("--allow-short", action="store_true", help="Allow tickers with < 1250 rows")
    p.add_argument("--list", action="store_true", help="List candidate unseen tickers")
    a = p.parse_args()

    cfg = Config(out_dir=Path(a.out))
    if a.horizons is not None:
        cfg.horizons = tuple(a.horizons)

    if a.list:
        print(f"Unseen Candidate Pool ({len(ALL_UNSEEN)} total):")
        print(f"\nA) Passed quality screening ({len(REASON_UNSEEN_ELIGIBLE)}): Recommended")
        for i in range(0, len(REASON_UNSEEN_ELIGIBLE), 8):
            print("   " + ", ".join(REASON_UNSEEN_ELIGIBLE[i : i + 8]))
        print(f"\nB) Screened out / shorter history ({len(REASON_UNSEEN_SCREENED)}):")
        for i in range(0, len(REASON_UNSEEN_SCREENED), 8):
            print("   " + ", ".join(REASON_UNSEEN_SCREENED[i : i + 8]))
        return

    if not a.ticker:
        p.error("--ticker is required (or pass --list to view candidate universe)")

    evaluate_unseen(
        a.ticker.upper(),
        cfg,
        year=a.year,
        lookback_years=a.years,
        bb_window=a.bb_window,
        bb_k=a.bb_k,
        allow_short=a.allow_short,
    )


if __name__ == "__main__":
    _cli()