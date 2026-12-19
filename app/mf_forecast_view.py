"""Forecast, Replay and Accuracy views of the dashboard.

Everything here reads the precomputed forecast pack (data/forecast/, built by scripts/build_forecast_pack.py), so the deployed app needs no price
archive. Charts are Altair; the text comes from mf_forecast_text.py.
"""

from __future__ import annotations

import inspect
import os
import re
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

import mf_candles as cdl
import mf_forecast_text as tx

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, ORANGE, GREY, GREEN, RED = "#1565C0", "#1F2933", "#B45309", "#9AA5B1", "#2E7D32", "#C62828"
VIEW_TODAY, VIEW_FORECAST, VIEW_EVENTS, VIEW_TESTDATE, VIEW_ACCURACY, VIEW_ABOUT, VIEW_ANALYSIS = "Today", "Explore", "Calendar", "Test a date", "Trust", "About", "Analyst workbench"
VIEW_REPLAY = "Replay a past event"      # now a mode inside Events; still accepted as a view name
VIEWS = [VIEW_TODAY, VIEW_FORECAST, VIEW_EVENTS, VIEW_TESTDATE, VIEW_ACCURACY, VIEW_ABOUT]


def workbench_enabled() -> bool:
    """The analyst workbench is an experimental, untested view kept out of the navigation. It is reachable only with MIROFISH_WORKBENCH=1
    in the environment or ?workbench=1 in the address."""
    if st.session_state.get("wb_on"):          # switched on from the Calendar page for this visit
        return True
    if os.environ.get("MIROFISH_WORKBENCH", "").strip().lower() in ("1", "true", "yes"):
        return True
    try:
        return str(st.query_params.get("workbench", "")).lower() in ("1", "true", "yes")
    except Exception:
        return False


def views() -> list[str]:
    return VIEWS + ([VIEW_ANALYSIS] if workbench_enabled() else [])
KINDS = {"index": "Nifty 50 index", "sector": "Sector", "stock": "Stock"}
QC = ["p05", "p25", "p50", "p75", "p95"]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def pack_dir() -> Path:
    env = os.environ.get("MIROFISH_FORECAST_PACK")
    return Path(env) if env else ROOT / "data" / "forecast"


@st.cache_resource(show_spinner=False, max_entries=2)      # the pack is only read, never changed, so it is shared instead of copied on every click
def _load(path: str, mtime: float) -> dict[str, Any] | None:
    from mirofish.forecast import pack as fp

    return fp.load_pack(Path(path))


REQUIRED_TABLES = ("subjects", "fans", "history", "session_dates")


def get_pack() -> dict[str, Any] | None:
    """The pack, or None when it is missing, unreadable (a half-copied or corrupt file) or lacks a table the pages need."""
    meta = pack_dir() / "meta.json"
    try:
        pack = _load(str(pack_dir()), meta.stat().st_mtime)
    except Exception:  # noqa: BLE001 - OSError, a corrupt parquet or a bad meta file all mean "not usable"
        return None
    if pack is None or any(pack.get(name) is None or pack[name].empty for name in REQUIRED_TABLES):
        return None
    return pack


def has_pack() -> bool:
    return (pack_dir() / "meta.json").exists()


# Names people type that are not in the company name or symbol, so the stock search finds them.
ALIASES = {"SBIN": "SBI", "LT": "L&T", "HINDUNILVR": "HUL", "M&M": "Mahindra", "BHARTIARTL": "Airtel", "KOTAKBANK": "Kotak",
           "BAJFINANCE": "Bajaj", "BAJAJFINSV": "Bajaj", "BAJAJ-AUTO": "Bajaj", "MARUTI": "Maruti Suzuki", "HCLTECH": "HCL", "TECHM": "Tech Mahindra",
           "ULTRACEMCO": "UltraTech", "SUNPHARMA": "Sun Pharma", "ASIANPAINT": "Asian Paints", "TCS": "Tata Consultancy", "INFY": "Infosys",
           "EICHERMOT": "Royal Enfield", "HEROMOTOCO": "Hero", "DRREDDY": "Dr Reddy", "NESTLEIND": "Nestle", "TMPV": "Tata Motors",
           "POWERGRID": "Power Grid", "COALINDIA": "Coal India", "INDUSINDBK": "IndusInd", "BPCL": "Bharat Petroleum", "APOLLOHOSP": "Apollo",
           "ETERNAL": "Zomato", "JIOFIN": "Jio", "SHRIRAMFIN": "Shriram", "BEL": "Bharat Electronics", "HAL": "Hindustan Aeronautics",
           "DMART": "Avenue Supermarts", "PAYTM": "One97", "NYKAA": "FSN"}


def stock_label(row: pd.Series) -> str:
    """Searchable label: name, symbol, common short name, sector and a Nifty 50 tag, so typing any of them finds the stock."""
    parts = [f"{row['name']} ({row['symbol']})"]
    if row["symbol"] in ALIASES:
        parts.append(ALIASES[row["symbol"]])
    if isinstance(row.get("sector"), str) and row["sector"]:
        parts.append(row["sector"])
    if bool(row.get("nifty50")):
        parts.append("Nifty 50")
    return " · ".join(parts)


def _label(row: pd.Series) -> str:
    return row["name"] if row["kind"] == "index" else (row["symbol"] if row["kind"] == "sector" else f"{row['name']} ({row['symbol']})")


# ---------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------

def fan_chart(hist: pd.DataFrame, fan: pd.DataFrame, last_close: float, paths: pd.DataFrame | None = None, events: pd.DataFrame | None = None,
              realized: pd.DataFrame | None = None, event_day: pd.Timestamp | None = None, height: int = 380, mode: str = "price",
              compare: pd.DataFrame | None = None, zoom: bool = False) -> alt.Chart:
    """Recent history, the fan (middle half darker, 90% lighter, median line), optional simulated paths, scheduled events and what happened.

    mode "price" draws levels; "pct" draws the change from the last close (so today is 0%). `compare` is a second history (the Nifty 50) drawn
    as a thin grey line in "pct" mode. `zoom` adds a strip underneath: drag on it to zoom the chart above to that stretch of dates, the vertical
    scale refitting to what is in view; click the strip to reset."""
    pct = mode == "pct"
    fmt_px = "+.2f" if pct else ",.2f"

    def disp(price):
        return (price / last_close - 1.0) * 100.0 if pct else price

    last_date = pd.Timestamp(hist["date"].iloc[-1])
    f = fan.copy()
    for c in QC:
        f[f"{c}_px"] = disp(last_close * (1.0 + f[c]))
    anchor = pd.DataFrame([{"date": last_date, **{f"{c}_px": disp(last_close) for c in QC}}])
    f = pd.concat([anchor, f[["date"] + [f"{c}_px" for c in QC]]], ignore_index=True)
    candles = cdl.has_ohlc(hist)
    h = hist[["date", "open", "high", "low", "close"]].copy() if candles else hist[["date", "close"]].copy()
    for c in (("open", "high", "low", "close") if candles else ("close",)):
        h[c] = disp(h[c].astype(float))
    brush = alt.selection_interval(encodings=["x"], name="zoom") if zoom else None

    def x(title: str | None = None):
        return alt.X("date:T", title=title, axis=alt.Axis(format="%d %b", labelOverlap=True),
                     scale=alt.Scale(domain=brush) if brush is not None else alt.Undefined)

    def chart(data):
        c = alt.Chart(data)
        return c.transform_filter(brush) if brush is not None else c

    def ytitle(field: str, **kw):
        return alt.Y(field, title=None, scale=alt.Scale(zero=False, nice=True), axis=alt.Axis(format=".1f" if pct else ",.0f"), **kw)

    layers = []
    if paths is not None and len(paths):
        p = paths.copy()
        p["px"] = disp(last_close * (1.0 + p["ret"]))
        a = pd.DataFrame({"path": p["path"].unique(), "date": last_date, "px": disp(last_close)})
        layers.append(chart(pd.concat([a, p[["path", "date", "px"]]], ignore_index=True)).mark_line(color=GREY, opacity=0.35, strokeWidth=1)
                      .encode(x=x(), y=ytitle("px:Q"), detail="path:N"))
    layers.append(chart(f).mark_area(color=BLUE, opacity=0.15).encode(x=x(), y=ytitle("p05_px:Q"), y2="p95_px:Q"))
    layers.append(chart(f).mark_area(color=BLUE, opacity=0.30).encode(x=x(), y=ytitle("p25_px:Q"), y2="p75_px:Q"))
    layers.append(chart(f).mark_line(color=BLUE, strokeWidth=2.5).encode(x=x(), y=ytitle("p50_px:Q")))
    if pct:
        layers.append(chart(pd.DataFrame({"zero": [0.0]})).mark_rule(color=GREY, opacity=0.5).encode(y=ytitle("zero:Q")))
    if compare is not None and len(compare) and pct:
        cdf = compare[["date", "close"]].copy()
        cdf["close"] = (cdf["close"].astype(float) / float(cdf["close"].iloc[-1]) - 1.0) * 100.0
        layers.append(chart(cdf).mark_line(color=GREY, strokeWidth=1.5, strokeDash=[4, 3]).encode(x=x(), y=ytitle("close:Q")))
    layers += cdl.layers(h, x(), ytitle, chart, fmt=fmt_px)      # price line: green if up over the stretch shown, red if down; hover for the day
    if not pct:
        layers += cdl.last_close(float(last_close), ytitle, f"Last close {last_close:,.2f}", chart)
    layers.append(chart(pd.DataFrame({"date": [last_date]})).mark_rule(color=GREY, strokeDash=[3, 3]).encode(x=x()))
    if event_day is not None:
        layers.append(chart(pd.DataFrame({"date": [pd.Timestamp(event_day)]})).mark_rule(color=ORANGE, strokeWidth=2).encode(x=x()))
    if events is not None and len(events):
        from mirofish.forecast import pack as fp

        e = events.copy()
        e["date"] = pd.to_datetime(e["date"])
        hi = float(max(f["p95_px"].max(), h["close"].max()))
        lo = float(min(f["p05_px"].min(), h["close"].min()))
        span = max(hi - lo, 1e-9)
        e["y"] = [hi + 0.03 * span - (i % 2) * 0.08 * span for i in range(len(e))]          # alternate two heights so neighbouring labels do not collide
        # A short name for the chart (the heaviest release only); the full list is in the schedule table. Labels near the right edge read leftward.
        e["short"] = [re.sub(r" \(\+\d+ more\)$", "", fp.situation_title(fam, 1)) for fam in e["families"]]
        x0, x1 = pd.Timestamp(h["date"].min()), pd.Timestamp(f["date"].max())
        cut = x0 + 0.62 * (x1 - x0)
        layers.append(chart(e).mark_rule(color=ORANGE, strokeDash=[2, 3], opacity=0.8).encode(x=x()))
        for side, align, dx in ((e[e["date"] <= cut], "left", 4), (e[e["date"] > cut], "right", -4)):
            if len(side):
                layers.append(chart(side).mark_text(align=align, baseline="top", dx=dx, fontSize=11, color=ORANGE, fontWeight="bold")
                              .encode(x=x(), y=ytitle("y:Q"), text="short:N"))
    if realized is not None and len(realized):
        cols = [c for c in ("date", "open", "high", "low", "close") if c in realized]
        r = realized[cols].copy()
        for c in cols[1:]:
            r[c] = disp(r[c].astype(float))
        r = pd.concat([pd.DataFrame([{"date": last_date, "close": disp(last_close)}]), r], ignore_index=True)
        layers += cdl.layers(r, x(), ytitle, chart, color=ORANGE, fmt=fmt_px, width=3)      # what actually happened, in orange; hover for the day
    unit = "%" if pct else ""
    fmt = "+.1f" if pct else ",.1f"
    tip = [alt.Tooltip("date:T", title="Date", format="%d %b %Y"), alt.Tooltip("p50_px:Q", title=f"Median{' change' if pct else ''}", format=fmt),
           alt.Tooltip("p25_px:Q", title="Middle half from", format=fmt), alt.Tooltip("p75_px:Q", title="to", format=fmt),
           alt.Tooltip("p05_px:Q", title="Nine in ten from", format=fmt), alt.Tooltip("p95_px:Q", title="to", format=fmt)]
    layers.append(chart(f).mark_point(opacity=0, size=260).encode(x=x(), y=ytitle("p50_px:Q"), tooltip=tip))
    detail = alt.layer(*layers).properties(height=height)
    if not zoom:
        detail = detail.add_params(cdl.pan_zoom())
        return detail.configure_axis(gridColor="#E8EDF3", labelColor="#52606D", domainColor="#CBD2D9").configure_view(stroke=None)
    ov = pd.concat([h[["date", "close"]].rename(columns={"close": "v"}), f[["date", "p50_px"]].rename(columns={"p50_px": "v"})], ignore_index=True)
    overview = (alt.Chart(ov).mark_area(color=GREY, opacity=0.35, line={"color": GREY}).add_params(brush)
                .encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", labelOverlap=True)), y=alt.Y("v:Q", title=None, axis=None, scale=alt.Scale(zero=False)))
                .properties(height=54))
    return (alt.vconcat(detail, overview, spacing=6).configure_axis(gridColor="#E8EDF3", labelColor="#52606D", domainColor="#CBD2D9").configure_view(stroke=None))


WINDOWS = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}


def chart_options(is_member: bool, phone: bool, horizon: int = 21) -> dict[str, Any]:
    """The chart tools in one menu, so the page stays clean: history shown, price or change from the last close, scheduled events, simulated paths,
    comparison with the Nifty 50 and the zoom strip. Returns the choices."""
    st.session_state.setdefault("fc_win", "Auto")
    st.session_state.setdefault("fc_mode", "price")
    st.session_state.setdefault("fc_events", True)
    st.session_state.setdefault("fc_zoom", not phone)
    with st.popover("Chart options", icon=":material/tune:"):
        st.segmented_control("History shown", ["Auto", *WINDOWS], key="fc_win", required=True, help="How much recent price history to draw before the range. Auto scales it to the horizon so the range stays readable.")
        st.segmented_control("Show", ["price", "pct"], key="fc_mode", required=True, format_func={"price": "Price", "pct": "Change from last close"}.get,
                             help="Change from last close puts every line on one scale, with today at zero.")
        st.toggle("Scheduled events", key="fc_events", help="Dotted lines for the major releases in the window.")
        st.toggle("Simulated paths", key="fc_paths", help="A sample of the individual simulated paths behind the ranges.")
        st.toggle("Zoom strip", key="fc_zoom", help="A strip under the chart: drag on it to zoom into a stretch of dates, click it to reset.")
        cmp_on = False
        if is_member:
            cmp_on = st.toggle("Compare with Nifty 50", key="fc_cmp", help="Draws the Nifty 50 as a dashed line, in change from the last close.")
    mode = "pct" if cmp_on else (st.session_state.get("fc_mode") or "price")
    win = st.session_state.get("fc_win")             # can be empty after the control is dropped and restored; treat that as Auto
    window = WINDOWS[win] if win in WINDOWS else min(252, max(42, 3 * horizon))    # Auto: about three horizons of history, so the range is not squeezed
    return {"window": window, "mode": mode, "events": bool(st.session_state.get("fc_events", True)), "paths": bool(st.session_state.get("fc_paths", False)),
            "zoom": bool(st.session_state.get("fc_zoom", not phone)), "compare": cmp_on}


def is_mobile() -> bool:
    """A phone browser, from its user agent; the chart then carries fewer event labels so they do not collide."""
    try:
        ua = str(st.context.headers.get("User-Agent", ""))
    except Exception:  # noqa: BLE001 - no request context (tests, bare mode)
        return False
    return bool(re.search(r"Mobile|Android|iPhone", ua))


def _show_chart(chart: alt.Chart, alt_text: str) -> None:
    params = inspect.signature(st.altair_chart).parameters      # old Streamlit versions lack `alt` and `width`; a real chart error is never swallowed
    kw: dict[str, Any] = {"width": "stretch"} if "width" in params else {"use_container_width": True}
    if "alt" in params:
        kw["alt"] = alt_text
    st.altair_chart(chart, **kw)


# ---------------------------------------------------------------------------
# shared pieces
# ---------------------------------------------------------------------------

def _dates(pack: dict) -> pd.Series:
    return pack["session_dates"].set_index("session")["date"]


def subject_controls(pack: dict, prefix: str, kinds: list[str], restrict: pd.DataFrame | None = None) -> str | None:
    """Kind, then the subject; returns the chosen key. `restrict` limits the choices (for the replay view)."""
    subs = pack["subjects"] if restrict is None else restrict
    avail = [k for k in kinds if (subs["kind"] == k).any()]
    if not avail:
        return None
    st.session_state.setdefault(f"{prefix}_kind", avail[0])
    if st.session_state[f"{prefix}_kind"] not in avail:
        st.session_state[f"{prefix}_kind"] = avail[0]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        kind = st.segmented_control("Show", avail, key=f"{prefix}_kind", required=True, format_func=KINDS.get)
        if kind == "index":
            return "index:NIFTY"
        group = subs[subs["kind"] == kind]
        if kind == "sector":
            options = sorted(group["key"])
            labels = {k: k.split(":", 1)[1] for k in options}
            st.session_state.setdefault(f"{prefix}_sector", options[0])
            if st.session_state[f"{prefix}_sector"] not in options:
                st.session_state[f"{prefix}_sector"] = options[0]
            return st.selectbox("Sector", options, key=f"{prefix}_sector", format_func=labels.get)
        sectors = sorted(group["sector"].dropna().unique()) if "sector" in group else []
        if sectors:
            pick = st.selectbox("Sector filter", ["All sectors", *sectors], key=f"{prefix}_stock_sector", help="Narrow the stock list to one sector.")
            if pick != "All sectors":
                group = group[group["sector"] == pick]
        group = group.sort_values(["nifty50", "name"], ascending=[False, True])
        options = list(group["key"])
        labels = {r["key"]: stock_label(r) for _, r in group.iterrows()}
        default = "stock:HDFCBANK" if "stock:HDFCBANK" in options else options[0]
        st.session_state.setdefault(f"{prefix}_stock", default)
        if st.session_state[f"{prefix}_stock"] not in options:
            st.session_state[f"{prefix}_stock"] = default
        return st.selectbox("Stock", options, key=f"{prefix}_stock", format_func=labels.get, placeholder="Type a name, symbol, short name or sector", help="Search by company name, symbol, short name (SBI, HUL, L&T, Airtel), sector or \"Nifty 50\".")


def horizon_control(prefix: str, max_h: int = 63, label: str = "Horizon") -> int:
    """Week, month, quarter; only the horizons the pack was built for."""
    options = [h for h in tx.HORIZONS if h <= max_h] or [min(tx.HORIZONS)]
    default = 21 if 21 in options else options[-1]
    st.session_state.setdefault(f"{prefix}_h", default)
    if st.session_state[f"{prefix}_h"] not in options:
        st.session_state[f"{prefix}_h"] = default
    return int(st.segmented_control(label, options, key=f"{prefix}_h", required=True, format_func=tx.HORIZONS.get,
                                    help="How far ahead the range looks, in trading days.") or default)


# Widget state is dropped when a widget is not drawn, so moving to the Trust page and back would reset the choices. These helpers keep a copy.
KEEP_KEYS = ("fc_kind", "fc_sector", "fc_stock", "fc_h", "fc_paths", "fc_win", "fc_mode", "fc_events", "fc_cmp", "fc_zoom",
             "rp_event", "rp_kind", "rp_sector", "rp_stock", "rp_h", "ev_mode", "ev_origin", "ev_pick", "sc_pick", "td_date", "td_lookback", "td_what", "td_pick", "td_family", "td_kind", "td_sector", "td_stock",
             "fc_stock_sector", "rp_stock_sector", "td_stock_sector", "ev_multi")


def restore_state() -> None:
    for k in KEEP_KEYS:
        if k not in st.session_state and f"_keep_{k}" in st.session_state:
            st.session_state[k] = st.session_state[f"_keep_{k}"]


def remember_state() -> None:
    for k in KEEP_KEYS:
        if k in st.session_state:
            st.session_state[f"_keep_{k}"] = st.session_state[k]


def _goto(view: str) -> None:
    st.session_state["main_view"] = view       # a callback runs before the widget is drawn again, so this is allowed


def trust_box(subject: dict, h: int, events: pd.DataFrame | None) -> None:
    icons = {"ok": (":material/check_circle:", "green"), "warn": (":material/warning:", "orange"), "info": (":material/info:", "blue")}
    with st.container(border=True):
        st.markdown("**How far to trust this**")
        for level, text in tx.trust_notes(subject, h, events):
            icon, color = icons[level]
            st.markdown(f":{color}[{icon}] {text}")
        st.button("See the accuracy tests", icon=":material/fact_check:", key=f"to_acc_{subject['key']}_{h}", on_click=_goto, args=(VIEW_ACCURACY,))
