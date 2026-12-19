"""Scenario levels chart: a charting-terminal-style view of one subject (stock, sector, index or basket).

Recent history as candles (or a line), a shaded cone from the 25th to the 75th percentile of what happened after
similar past events, the median, the normal-day band, and thin named lines for the nearest past events. Every
number comes from a validated `ScenarioView`; nothing is computed here beyond rebasing and rounding. Levels are
illustrative and never an instruction.

Public functions:
    render_scenario_levels(view, *, basis="absolute", chart="candles", key="")
    scenario_levels_summary(view) -> str
    scenario_controls(view, *, key="") -> (basis, chart)   (optional toggles for the caller)
    build_figure(view, basis, chart, horizon, dark) -> plotly Figure | None   (used by the tests)
"""

from __future__ import annotations

import re
from datetime import date

import numpy as np
import streamlit as st

from mirofish.contracts.scenario_view import LevelPoint, ScenarioView, SubjectKind

BASES = ("absolute", "relative")
CHARTS = ("candles", "line")
MAX_ANALOGUES = 8          # thin past-event lines drawn (the nearest in type), for legibility
HISTORY_BARS = 60          # candles shown to the left of the as-of line
CHART_HEIGHT = 480
LABEL_GAP_PX = 52          # minimum vertical room for each right-axis label
MIN_REL_WIDTH = 0.05       # percentage points; drawn minimum half-width of the cone x 2 when a spread is exactly zero
MIN_ABS_WIDTH = 0.001      # share of the level; same idea for price levels

EVIDENCE_WORD = {"NONE": "None", "THIN": "Thin", "SOME": "Some", "STRONG": "Strong"}
EVIDENCE_COLOR = {"NONE": "gray", "THIN": "orange", "SOME": "blue", "STRONG": "green"}
EVIDENCE_TAIL = {
    "NONE": "No comparable past events, so there is nothing to show.",
    "THIN": "Few past events: read as an illustration.",
    "SOME": "A fair number of past events, still only a rough guide.",
    "STRONG": "Many past events, but this is still not a forecast.",
}
SHRUNK_WORD = {"stock": "this stock's own past events", "sector": "sector estimate", "market": "market-wide estimate"}
BASKET_TITLE = "Equal-weight basket, rebased to 100"

# Colour-blind-safe steps from the shared reference palette (slot 1 blue, 2 orange, 7 violet); light and dark steps.
PALETTE = {
    "light": {"blue": "#2a78d6", "orange": "#eb6834", "violet": "#6250d6", "gray": "#7d8590"},
    "dark": {"blue": "#3987e5", "orange": "#d95926", "violet": "#9085e9", "gray": "#9aa3ad"},
}
GRID = "rgba(128,128,128,0.18)"

# Words this module never shows, even if a free-text field from upstream carries one.
_BANNED = re.compile(
    r"(?<![\w-])(?:buy\w*|sell\w*|targets?|stops?|stop[- ]loss|signals?|trade[- ]views?|exposure|position[- ]siz\w*|predicts?)(?![\w-])",
    re.IGNORECASE)


def clean(text) -> str:
    """Free text from upstream with instruction-style wording replaced."""
    return _BANNED.sub("measured outcome", str(text)) if text is not None else ""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def _rgba(hex_: str, alpha: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _fmt(v: float, ref: float | None = None) -> str:
    ref = abs(ref if ref is not None else v)
    return f"{v:,.0f}" if ref >= 1000 else f"{v:,.1f}" if ref >= 100 else f"{v:,.2f}"


def _pct(v: float, signed: bool = True) -> str:
    return f"{v:+.1f}%" if signed else f"{v:.1f}%"


def _days(h: int) -> str:
    return {1: "1 trading day", 5: "5 trading days (a week)", 21: "21 trading days (about a month)"}.get(h, f"{h} trading days")


def _noun(view: ScenarioView) -> str:
    k = view.subject.kind
    return {SubjectKind.STOCK: "this stock", SubjectKind.SECTOR: "this sector", SubjectKind.INDEX: view.subject.name,
            SubjectKind.BASKET: "this basket of stocks"}[k]


def _resolve_basis(view: ScenarioView, basis: str) -> tuple[str | None, str | None]:
    """The basis to draw and an optional one-line note when the requested one has nothing behind it."""
    want = "relative" if str(basis).lower().startswith("rel") else "absolute"
    have = {"absolute": bool(view.levels_abs), "relative": bool(view.levels_rel)}
    if have[want]:
        return want, None
    other = "relative" if want == "absolute" else "absolute"
    if have[other]:
        said = "There are no price levels" if want == "absolute" else "There is no comparison with the Nifty"
        shown = "the comparison with the Nifty is" if other == "relative" else "price levels are"
        return other, f"{said} for this selection, so {shown} shown instead."
    return None, None


def _points(view: ScenarioView, basis: str) -> list[LevelPoint]:
    return list(view.levels_abs if basis == "absolute" else view.levels_rel)


def _interp(points: list, h: int, getter) -> float | None:
    """Value at session h (exact, or linear between neighbours); None beyond the last session."""
    if not points:
        return None
    for p in points:
        if p.session == h:
            return getter(p)
    lo = [p for p in points if p.session < h]
    hi = [p for p in points if p.session > h]
    if not lo or not hi:
        return None
    a, b = lo[-1], hi[0]
    w = (h - a.session) / (b.session - a.session)
    return getter(a) + w * (getter(b) - getter(a))


def _max_session(view: ScenarioView, basis: str) -> int:
    pts = _points(view, basis)
    return pts[-1].session if pts else 0


def _usable_horizons(view: ScenarioView, basis: str) -> list[int]:
    top = _max_session(view, basis)
    return [h for h in view.horizons if h <= top]


def _widened(points: list[LevelPoint], basis: str, last_close: float | None) -> list[tuple[int, float, float, float]]:
    """(session, lower, median, upper) with a tiny minimum width so the cone is never a hairline after session 0."""
    out = []
    for p in points:
        lo, hi = p.p25, p.p75
        if p.session > 0:
            floor = MIN_REL_WIDTH if basis == "relative" else max(abs(p.median), 1e-9) * MIN_ABS_WIDTH
            if hi - lo < floor:
                lo, hi = p.median - floor / 2, p.median + floor / 2
        out.append((p.session, lo, p.median, hi))
    return out


def _bdays(anchor: date, sessions: list[int]) -> list[str]:
    """Approximate trading calendar: weekdays after the anchor (no exchange holidays)."""
    a = np.datetime64(anchor.isoformat())
    base = np.busday_offset(a, 0, roll="forward")
    return [str(np.busday_offset(base, s, roll="forward")) for s in sessions]


def _nearest_analogues(view: ScenarioView, basis: str) -> list:
    key = "path_abs" if basis == "absolute" else "path_rel"
    return [a for a in view.analogues if getattr(a, key)][:MAX_ANALOGUES]


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def y_axis_title(view: ScenarioView, basis: str) -> str:
    if basis == "relative":
        return "Move versus the Nifty (%)"
    k = view.subject.kind
    if k is SubjectKind.BASKET:
        return BASKET_TITLE
    if k is SubjectKind.SECTOR:
        return "Equal-weight sector average (level)"
    if k is SubjectKind.INDEX:
        return "Index level (points)"
    return "Price (rupees)"


def build_figure(view: ScenarioView, basis: str = "absolute", chart: str = "candles", horizon: int | None = None,
                 dark: bool = False):
    """The Plotly figure, or None when there is nothing to draw. `basis` must already be resolved ('absolute'/'relative')."""
    import plotly.graph_objects as go

    col = PALETTE["dark" if dark else "light"]
    absolute = basis == "absolute"
    pts = _points(view, basis)
    cone = _widened(pts, basis, view.last_close)
    history = view.history[-HISTORY_BARS:] if absolute else []
    if not cone and not history:
        return None
    labels = view.level_labels()
    top = cone[-1][0] if cone else 0
    h_sel = horizon if horizon in [p.session for p in pts] else top

    anchor = view.as_of
    sess = [c[0] for c in cone]
    if absolute:
        xs = _bdays(anchor, sess)
        ex = lambda s: _bdays(anchor, [s])[0]     # noqa: E731  session -> x
        x_end_extra = _bdays(anchor, [top + 2])[0]
        x_first = history[0].date.isoformat() if history else xs[0]
    else:
        xs = sess
        ex = lambda s: s                          # noqa: E731
        x_end_extra = top + 2
        x_first = 0

    fig = go.Figure()
    ys_for_range: list[float] = []

    # --- normal-day band (absolute only; the contract has no relative band) -----------------------------------------
    band = [b for b in view.baseline_band if b.session <= top] if absolute else []
    band_by_s = {b.session: b for b in band}
    if len(band) >= 2:
        bx = _bdays(anchor, [b.session for b in band])
        fig.add_trace(go.Scatter(x=bx, y=[b.high for b in band], mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip", legendgroup="band"))
        fig.add_trace(go.Scatter(x=bx, y=[b.low for b in band], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=_rgba(col["gray"], 0.16), name="Normal-day range (any ordinary stretch of days)",
                                 legendgroup="band", hoverinfo="skip"))
        ys_for_range += [b.low for b in band] + [b.high for b in band]

    # --- cone -------------------------------------------------------------------------------------------------------
    if len(cone) >= 2:
        fig.add_trace(go.Scatter(x=xs, y=[c[3] for c in cone], mode="lines", line=dict(width=0), showlegend=False,
                                 hoverinfo="skip", legendgroup="cone"))
        fig.add_trace(go.Scatter(x=xs, y=[c[1] for c in cone], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=_rgba(col["blue"], 0.22), name="Middle half of past analogues (p25 to p75)",
                                 legendgroup="cone", hoverinfo="skip"))
        ys_for_range += [c[1] for c in cone] + [c[3] for c in cone]

    # --- thin analogue paths ----------------------------------------------------------------------------------------
    ana = _nearest_analogues(view, basis)
    for i, a in enumerate(ana):
        path = a.path_abs if absolute else a.path_rel
        n = min(len(path), top + 1)
        px = xs_for(anchor, n, absolute)
        name = f"{clean(a.event)} ({a.date.isoformat()})"
        fig.add_trace(go.Scatter(
            x=px, y=list(path[:n]), mode="lines", name=name, legendgroup="past",
            legendgrouptitle_text=None, showlegend=False, opacity=0.5, line=dict(color=col["violet"], width=1),
            hovertemplate=("%{fullData.name}<br>Session %{customdata}: %{y:,.1f}" if absolute
                           else "%{fullData.name}<br>Session %{customdata}: %{y:+.1f}%") + "<extra></extra>",
            customdata=list(range(n))))
        ys_for_range += list(path[:n])
    if ana:   # one legend entry for all thin lines
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"Past events, thin lines (nearest {len(ana)})",
                                 line=dict(color=col["violet"], width=1), opacity=0.6, hoverinfo="skip"))

    # --- history ----------------------------------------------------------------------------------------------------
    if history:
        hx = [b.date.isoformat() for b in history]
        if chart == "candles":
            fig.add_trace(go.Candlestick(
                x=hx, open=[b.open for b in history], high=[b.high for b in history], low=[b.low for b in history],
                close=[b.close for b in history], name="Recent history (daily)", showlegend=True,
                increasing=dict(line=dict(color=col["gray"], width=1), fillcolor="rgba(0,0,0,0)"),
                decreasing=dict(line=dict(color=col["gray"], width=1), fillcolor=col["gray"]),
                whiskerwidth=0.4))
        else:
            fig.add_trace(go.Scatter(x=hx, y=[b.close for b in history], mode="lines", name="Recent history (close)",
                                     line=dict(color=col["gray"], width=2),
                                     hovertemplate="%{x|%d %b %Y}: %{y:,.2f}<extra>Close</extra>"))
        ys_for_range += [b.low for b in history] + [b.high for b in history]

    # --- median (with the hover read-out of all three levels) ---------------------------------------------------------
    if len(cone) >= 2:
        unit = "" if absolute else "%"
        sign = "+" if not absolute else ""
        cd = []
        for (s, lo, md, hi), p in zip(cone, pts):
            b = band_by_s.get(s)
            cd.append([s, p.p75, p.p25, b.low if b else None, b.high if b else None])
        fmt = f":{sign},.1f" if not absolute else ":,.2f"
        tmpl = ("<b>Session %{customdata[0]}</b> after the event<br>"
                f"Upper (p75 of past analogues): %{{customdata[1]{fmt}}}{unit}<br>"
                f"Median (p50): %{{y{fmt}}}{unit}<br>"
                f"Lower (p25): %{{customdata[2]{fmt}}}{unit}")
        if absolute and band:
            tmpl += "<br>Normal-day range: %{customdata[3]:,.2f} to %{customdata[4]:,.2f}"
        fig.add_trace(go.Scatter(x=xs, y=[c[2] for c in cone], mode="lines", name="Median of past analogues",
                                 line=dict(color=col["blue"], width=2.5), customdata=cd,
                                 hovertemplate=tmpl + "<extra></extra>"))
        # selected-horizon markers: three dots, each with its right-axis label as hover text
        sel = {p.session: p for p in pts}[h_sel]
        mk_y = [sel.p75, sel.median, sel.p25]
        mk_x = [ex(h_sel)] * 3
        fig.add_trace(go.Scatter(
            x=mk_x, y=mk_y, mode="markers", showlegend=False,
            marker=dict(size=9, color=col["blue"], line=dict(width=2, color="rgba(255,255,255,0.9)" if not dark else "rgba(20,20,20,0.9)")),
            text=[f"{labels[k]}<br>Session {h_sel}: " + (_fmt(v, view.last_close) if absolute else f"{v:+.2f}%")
                  for k, v in zip(("upper", "median", "lower"), mk_y)],
            hovertemplate="%{text}<extra></extra>"))

    # --- axes range -----------------------------------------------------------------------------------------------------
    if basis == "relative":
        ys_for_range.append(0.0)
    if ys_for_range:
        lo_y, hi_y = min(ys_for_range), max(ys_for_range)
        pad = (hi_y - lo_y) * 0.06 or max(abs(hi_y) * 0.01, 0.5)
        y0, y1 = lo_y - pad, hi_y + pad
    else:
        y0, y1 = 0.0, 1.0

    # --- vertical markers -----------------------------------------------------------------------------------------------
    shapes, notes = [], []
    if absolute:
        shapes.append(dict(type="line", x0=anchor.isoformat(), x1=anchor.isoformat(), y0=0, y1=1, xref="x", yref="paper",
                           line=dict(color=col["gray"], width=1.5, dash="dot")))
        same = view.event_date == view.as_of
        notes.append(dict(x=anchor.isoformat(), y=1.0, xref="x", yref="paper", text="Event day, as of" if same else "As of",
                          showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=11, color=col["gray"])))
        if not same and history and history[0].date <= view.event_date <= anchor:
            ed = view.event_date.isoformat()
            shapes.append(dict(type="line", x0=ed, x1=ed, y0=0, y1=1, xref="x", yref="paper",
                               line=dict(color=col["orange"], width=2, dash="dash")))
            notes.append(dict(x=ed, y=1.0, xref="x", yref="paper", text="Event", showarrow=False, xanchor="right",
                              yanchor="bottom", font=dict(size=11, color=col["orange"])))
    else:
        shapes.append(dict(type="line", x0=0, x1=0, y0=0, y1=1, xref="x", yref="paper",
                           line=dict(color=col["orange"], width=2, dash="dot")))
        shapes.append(dict(type="line", x0=0, x1=x_end_extra, y0=0, y1=0, xref="x", yref="y",
                           line=dict(color="rgba(128,128,128,0.6)", width=1)))
        notes.append(dict(x=0, y=1.0, xref="x", yref="paper", text="Event day", showarrow=False, xanchor="left",
                          yanchor="bottom", font=dict(size=11, color=col["orange"])))

    # --- right-axis labels at the selected horizon, kept apart so they never collide ------------------------------------
    if len(cone) >= 2:
        sel = {p.session: p for p in pts}[h_sel]
        plot_h = CHART_HEIGHT - 30 - 90          # margins t, b (legend sits below)
        span = (y1 - y0) or 1.0
        px = lambda v: (v - y0) / span * plot_h  # noqa: E731
        vals = {"upper": sel.p75, "median": sel.median, "lower": sel.p25}
        pos = {k: px(v) for k, v in vals.items()}
        if pos["median"] - pos["lower"] < LABEL_GAP_PX:
            pos["lower"] = pos["median"] - LABEL_GAP_PX
        if pos["upper"] - pos["median"] < LABEL_GAP_PX:
            pos["upper"] = pos["median"] + LABEL_GAP_PX
        for k in ("upper", "median", "lower"):
            v = vals[k]
            val = _fmt(v, view.last_close) if absolute else f"{v:+.2f}%"
            head, tail = labels[k].split(", ", 1)
            shapes.append(dict(type="line", x0=ex(h_sel), x1=x_end_extra, y0=v, y1=v, xref="x", yref="y",
                               line=dict(color=_rgba(col["blue"], 0.55), width=1, dash="dot")))
            notes.append(dict(x=1.0, y=v, xref="paper", yref="y", xanchor="left", yanchor="middle", showarrow=False,
                              xshift=8, yshift=pos[k] - px(v), align="left", font=dict(size=11),
                              text=f"{head},<br>{tail}<br><b>{val}</b>"))

    fig.update_layout(
        height=CHART_HEIGHT, margin=dict(t=30, l=10, r=210, b=90), shapes=shapes, annotations=notes,
        hovermode="closest", dragmode="pan", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.16, yanchor="top", x=0, font=dict(size=11)),
        xaxis=dict(rangeslider=dict(visible=False), showgrid=False, range=[x_first, x_end_extra],
                   title_text=None if absolute else "Trading days after the event (0 = event day close)",
                   rangebreaks=[dict(bounds=["sat", "mon"])] if absolute else [], dtick=None if absolute else 5),
        yaxis=dict(title_text=y_axis_title(view, basis), range=[y0, y1], gridcolor=GRID, zeroline=False,
                   tickformat=",.0f" if (absolute and (view.last_close or 100) >= 1000) else ",.1f" if absolute else "+.1f",
                   ticksuffix="" if absolute else "%", automargin=True),
    )
    return fig


def xs_for(anchor: date, n: int, absolute: bool) -> list:
    return _bdays(anchor, list(range(n))) if absolute else list(range(n))


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _range_text(view: ScenarioView, basis: str, h: int) -> tuple[str, str, str] | None:
    pts = _points(view, basis)
    lo, md, hi = (_interp(pts, h, g) for g in (lambda p: p.p25, lambda p: p.median, lambda p: p.p75))
    if None in (lo, md, hi):
        return None
    if basis == "relative":
        return f"{lo:+.1f}%", f"{md:+.1f}%", f"{hi:+.1f}%"
    return _fmt(lo, view.last_close), _fmt(md, view.last_close), _fmt(hi, view.last_close)


def scenario_levels_summary(view: ScenarioView, *, basis: str | None = None, horizon: int | None = None) -> str:
    """One plain-language sentence for non-specialists (plus a short evidence tail)."""
    use, _ = _resolve_basis(view, basis or "absolute")
    if use is None:
        return "No scenario levels are available for this selection, so there is nothing to compare."
    hs = _usable_horizons(view, use)
    h = horizon if horizon in hs else (hs[-1] if hs else _max_session(view, use))
    rng = _range_text(view, use, h)
    if rng is None or view.n_events == 0:
        return "No scenario levels are available for this selection, so there is nothing to compare."
    lo, md, hi = rng
    n = view.n_events
    events = f"{n} similar past event{'s' if n != 1 else ''}"
    who = _noun(view)
    own = view.n_events_subject if view.subject.kind is not SubjectKind.INDEX else n
    verb = "typically ended" if own < 0 or own >= 5 else "ended"  # with fewer than 5 own events "typically" would overstate
    if use == "relative":
        head = (f"In {events} {who} {verb} {_days(h)} later between {lo} and {hi} compared with the Nifty "
                f"(middle {md})")
    else:
        head = f"In {events} {who} {verb} {_days(h)} later between {lo} and {hi} (middle {md})"
    base = {b.session: b for b in view.baseline_band}.get(h) if use == "absolute" else None
    if base is not None:
        head += f", compared with a normal-day range of {_fmt(base.low, view.last_close)} to {_fmt(base.high, view.last_close)}"
    tail = EVIDENCE_TAIL[view.evidence_level]
    if view.subject.kind is not SubjectKind.INDEX and 0 <= view.n_events_subject < n and view.shrunk_to in ("sector", "market"):
        tail = (f"Only {view.n_events_subject} of them have {who}'s own data, so the range is borrowed from the "
                f"{'sector' if view.shrunk_to == 'sector' else 'market'}. " + tail)
    return f"{head}. {tail}"


# ---------------------------------------------------------------------------
# Streamlit rendering
# ---------------------------------------------------------------------------

def scenario_controls(view: ScenarioView, *, key: str = "") -> tuple[str, str]:
    """Optional Basis and Chart toggles for the caller. Hides a basis toggle that has no data behind it."""
    k = key or "scn"
    bases = [b.value.lower() for b in view.available_bases()] or ["absolute"]
    c1, c2 = st.columns(2)
    basis = bases[0]
    if len(bases) > 1:
        basis = c1.segmented_control("Show", bases, default=bases[0], key=f"{k}_basis", required=True,
                                     format_func=lambda b: "Price levels" if b == "absolute" else "Versus the Nifty") or bases[0]
    chart = c2.segmented_control("Chart", list(CHARTS), default="candles", key=f"{k}_chart", required=True,
                                 format_func=str.capitalize) or "candles"
    return basis, chart


def _evidence_row(view: ScenarioView) -> None:
    with st.container(horizontal=True):
        st.badge(f"Evidence: {EVIDENCE_WORD[view.evidence_level]}", color=EVIDENCE_COLOR[view.evidence_level],
                 icon=":material/fact_check:", help="How much past data stands behind this. None, Thin, Some or Strong.")
        st.badge(f"{view.n_events} past event{'s' if view.n_events != 1 else ''}", color="gray")
        if view.subject.kind is not SubjectKind.INDEX:
            what = {SubjectKind.STOCK: "this stock", SubjectKind.SECTOR: "this sector",
                    SubjectKind.BASKET: "this basket"}[view.subject.kind]
            st.badge(f"{view.n_events_subject} with {what}'s own data", color="gray")
    if view.shrunk_to:
        few = view.subject.kind is not SubjectKind.INDEX and view.shrunk_to != "stock" and view.n_events_subject < view.n_events
        st.caption(f"Cone taken from {SHRUNK_WORD[view.shrunk_to]}"
                   + (f", because {_noun(view)} has few past events of its own." if few else "."))


def _footer(view: ScenarioView, note: str | None = None) -> None:
    """Honesty strip, caption, evidence badge, limits. Always shown, with or without a chart."""
    st.info(view.honesty_strip, icon=":material/info:")
    st.caption(view.caption)
    _evidence_row(view)
    if note:
        st.caption(note)
    if view.validation_label:
        st.caption(f"Our own test of this method: {clean(view.validation_label)}."
                   + (f" {clean(view.validation_caveat)}" if view.validation_caveat else ""))
    notes = [clean(w) for w in view.warnings] + [clean(x) for x in view.limitations]
    if view.subject.basket_note:
        notes.insert(0, clean(view.subject.basket_note))
    if notes:
        with st.expander("Warnings and limits of this view"):
            st.markdown("\n".join(f"- {n}" for n in notes))


def _footer_notes(*views: ScenarioView) -> None:
    """The same honesty block for several views at once (compare): strip, caption, cone notes, merged limits."""
    first = views[0]
    st.info(first.honesty_strip, icon=":material/info:")
    for v in views[1:]:
        if v.honesty_strip != first.honesty_strip:
            st.info(v.honesty_strip, icon=":material/info:")
    st.caption(first.caption)
    notes = []
    for v in views:
        who = clean(v.subject.name)
        if v.shrunk_to:
            notes.append(f"{who}: cone taken from {SHRUNK_WORD[v.shrunk_to]}.")
        notes += [f"{who}: {clean(t)}" for t in v.warnings + v.limitations]
    if any(v.shrunk_to for v in views):
        st.caption("Where a cone is taken from a sector or market estimate, that subject has few past events of its own.")
    if notes:
        with st.expander("Warnings and limits of these views"):
            st.markdown("\n".join(f"- {n}" for n in notes))


def _horizon_table(view: ScenarioView, basis: str, h: int) -> list[dict]:
    labels = view.level_labels()
    rows = []
    pts = _points(view, basis)
    vals = {"upper": _interp(pts, h, lambda p: p.p75), "median": _interp(pts, h, lambda p: p.median),
            "lower": _interp(pts, h, lambda p: p.p25)}
    for k in ("upper", "median", "lower"):
        v = vals[k]
        if v is None:
            continue
        if basis == "absolute":
            chg = (v / view.last_close - 1) * 100 if view.last_close else None
            rows.append({"Level": labels[k], "Value": _fmt(v, view.last_close),
                         "Change from last close": _pct(chg) if chg is not None else "n/a"})
        else:
            rows.append({"Level": labels[k], "Value": f"{v:+.2f}%", "Change from last close": "versus the Nifty"})
    return rows


def render_scenario_levels(view: ScenarioView, *, basis: str = "absolute", chart: str = "candles", key: str = "") -> None:
    """Chart, horizon table, plain sentence, and the always-on honesty block. `key` must be unique per instance."""
    k = key or "scn"
    use, note = _resolve_basis(view, basis)
    chart = chart if chart in CHARTS else "candles"
    if use is None:
        st.info("No scenario levels are available for this selection: there is no price or no comparable past event "
                "behind it. Nothing is drawn rather than a guess.", icon=":material/help:")
        _footer(view)
        return
    if note:
        st.caption(note)
    if chart == "candles" and use == "absolute" and not view.history:
        st.caption("No daily open, high, low and close are available here, so the recent history is not drawn.")

    hs = _usable_horizons(view, use) or [_max_session(view, use)]
    if st.session_state.get(f"{k}_h") not in hs:
        st.session_state.pop(f"{k}_h", None)
    h = st.segmented_control("Over the next", hs, default=hs[-1], key=f"{k}_h", required=True,
                             format_func=lambda x: _days(x).replace(" trading days", " days").replace(" trading day", " day"),
                             help="Trading days after the event: 1 day, 5 days (a week), 21 days (about a month).") or hs[-1]

    st.markdown(f"**{clean(view.subject.name)}**: {clean(view.event_title)}")
    st.caption(scenario_levels_summary(view, basis=use, horizon=h))
    fig = build_figure(view, use, chart, h, _dark())
    if fig is not None:
        st.plotly_chart(
            fig, key=f"{k}_fig", width="stretch", config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]},
            alt=f"Scenario levels for {clean(view.subject.name)}: recent history, the middle half of what happened after "
                "similar past events as a shaded cone with its median, and each past event's own path as a thin line.")
    table = _horizon_table(view, use, h)
    if table:
        st.table(table)
    if use == "absolute" and view.subject.kind is SubjectKind.INDEX:
        st.caption("Levels are index points.")
    _footer(view)


# ---------------------------------------------------------------------------
# Public re-exports for tests
# ---------------------------------------------------------------------------

__all__ = ["render_scenario_levels", "scenario_levels_summary", "scenario_controls", "build_figure", "y_axis_title",
           "clean", "EVIDENCE_WORD"]
