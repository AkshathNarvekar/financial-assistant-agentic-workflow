"""Compare two Scenario-levels subjects on one axis, both rebased to 100.

Works for any two `ScenarioView`s: two stocks, a stock and its sector, two events for one subject. Medians are lines,
the middle half of past analogues (p25 to p75) is a band. Illustrative, from past events; never an instruction.

    render_compare(view_a, view_b, *, key="")
    compare_figure(view_a, view_b, dark=False) -> Figure | None
    compare_sentence(view_a, view_b, horizon) -> str
"""

from __future__ import annotations

import streamlit as st

from mf_scenario_chart import (EVIDENCE_COLOR, EVIDENCE_WORD, GRID, PALETTE, _dark, _days, _footer_notes, _interp, _rgba,
                               clean)
from mirofish.contracts.scenario_view import ScenarioView

CHART_HEIGHT = 440


def _label(view: ScenarioView, other: ScenarioView) -> str:
    name = clean(view.subject.name)
    return name if (view.event_type, view.event_date) == (other.event_type, other.event_date) else f"{name} ({clean(view.event_title)})"


def rebased(view: ScenarioView) -> tuple[list[tuple[int, float, float, float]], str] | None:
    """[(session, p25, median, p75)] rebased to 100 at session 0, and where it came from ('price' or 'nifty').

    Price levels are divided by the last close. A subject with no price (only a comparison with the Nifty) is shown as
    100 plus its percent move versus the Nifty, and the caller says so."""
    if view.levels_abs and view.last_close:
        c = view.last_close
        return [(p.session, p.p25 / c * 100, p.median / c * 100, p.p75 / c * 100) for p in view.levels_abs], "price"
    if view.levels_rel:
        return [(p.session, 100 + p.p25, 100 + p.median, 100 + p.p75) for p in view.levels_rel], "nifty"
    return None


def _at(rows: list[tuple[int, float, float, float]], h: int) -> tuple[float, float, float] | None:
    class P:  # tiny adapter so the shared interpolation helper can be reused
        def __init__(self, r):
            self.session, self.lo, self.md, self.hi = r
    pts = [P(r) for r in rows]
    vals = [_interp(pts, h, g) for g in (lambda p: p.lo, lambda p: p.md, lambda p: p.hi)]
    return None if None in vals else (vals[0], vals[1], vals[2])


def compare_figure(view_a: ScenarioView, view_b: ScenarioView, dark: bool = False):
    import plotly.graph_objects as go

    ra, rb = rebased(view_a), rebased(view_b)
    if ra is None or rb is None:
        return None
    col = PALETTE["dark" if dark else "light"]
    fig = go.Figure()
    ys = [100.0]
    for (rows, _src), view, other, colour in ((ra, view_a, view_b, col["blue"]), (rb, view_b, view_a, col["orange"])):
        name = _label(view, other)
        xs = [r[0] for r in rows]
        lo = [max(r[1], 0) for r in rows]
        md = [r[2] for r in rows]
        hi = [r[3] for r in rows]
        # a hairline band is widened a touch so it stays visible; hover always shows the true numbers
        wide = [(l, h) if (h - l >= 0.05 or x == 0) else (m - 0.025, m + 0.025) for x, l, m, h in zip(xs, lo, md, hi)]
        lo, hi = [w[0] for w in wide], [w[1] for w in wide]
        edge = dict(color=_rgba(colour, 0.7), width=1, dash="dot")
        fig.add_trace(go.Scatter(x=xs, y=hi, mode="lines", line=edge, showlegend=False, hoverinfo="skip",
                                 legendgroup=name))
        fig.add_trace(go.Scatter(x=xs, y=lo, mode="lines", line=edge, fill="tonexty", fillcolor=_rgba(colour, 0.14),
                                 name=f"{name}: middle half (p25 to p75)", legendgroup=name, hoverinfo="skip"))
        cd = [[r[1], r[3]] for r in rows]
        fig.add_trace(go.Scatter(
            x=xs, y=md, mode="lines", name=f"{name}: median", legendgroup=name, line=dict(color=colour, width=2.5),
            customdata=cd, hovertemplate=(f"<b>{name}</b><br>Session %{{x}} after its event<br>Upper (p75): %{{customdata[1]:.1f}}"
                                          "<br>Median (p50): %{y:.1f}<br>Lower (p25): %{customdata[0]:.1f}<extra></extra>")))
        ys += lo + hi
    top = max(ra[0][-1][0], rb[0][-1][0])
    pad = (max(ys) - min(ys)) * 0.08 or 1.0
    fig.update_layout(
        height=CHART_HEIGHT, margin=dict(t=20, l=10, r=20, b=90), hovermode="closest", dragmode="pan",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.2, yanchor="top", x=0, font=dict(size=11)),
        shapes=[dict(type="line", x0=0, x1=top, y0=100, y1=100, xref="x", yref="y",
                     line=dict(color="rgba(128,128,128,0.6)", width=1))],
        xaxis=dict(title_text="Trading days after each event (0 = event day close)", dtick=5, showgrid=False, range=[0, top]),
        yaxis=dict(title_text="Level rebased to 100 at the last close", range=[min(ys) - pad, max(ys) + pad], gridcolor=GRID,
                   zeroline=False, tickformat=",.1f"))
    return fig


def compare_rows(view_a: ScenarioView, view_b: ScenarioView) -> list[dict]:
    """Horizon x (median, p25, p75) for each subject, plus the median gap, all on the rebased-to-100 scale."""
    ra, rb = rebased(view_a), rebased(view_b)
    if ra is None or rb is None:
        return []
    out = []
    for h in sorted(set(view_a.horizons) | set(view_b.horizons)):
        a, b = _at(ra[0], h), _at(rb[0], h)
        if a is None or b is None:
            continue
        out.append({"Horizon": _days(h).replace(" trading days", " days").replace(" trading day", " day"),
                    "A median": round(a[1], 1), "A p25": round(a[0], 1), "A p75": round(a[2], 1),
                    "B median": round(b[1], 1), "B p25": round(b[0], 1), "B p75": round(b[2], 1),
                    "Median gap (B minus A)": round(b[1] - a[1], 1)})
    return out


def compare_sentence(view_a: ScenarioView, view_b: ScenarioView, horizon: int | None = None) -> str:
    ra, rb = rebased(view_a), rebased(view_b)
    if ra is None or rb is None:
        return "One of the two has no scenario levels, so there is nothing to compare."
    top = min(ra[0][-1][0], rb[0][-1][0])
    h = horizon if horizon is not None and horizon <= top else top
    a, b = _at(ra[0], h), _at(rb[0], h)
    if a is None or b is None:
        return "The two views have no common horizon, so there is nothing to compare."
    na, nb = _label(view_a, view_b), _label(view_b, view_a)
    gap = b[1] - a[1]
    overlap = max(a[0], b[0]) <= min(a[2], b[2])
    if abs(gap) < 0.05:
        rel = f"the middle level for {nb} is the same as for {na}"
    else:
        rel = f"the middle level for {nb} is {abs(gap):.1f} points {'above' if gap > 0 else 'below'} the one for {na}"
    ev = f"Evidence: {na} {EVIDENCE_WORD[view_a.evidence_level].lower()}, {nb} {EVIDENCE_WORD[view_b.evidence_level].lower()}."
    return (f"{_days(h).capitalize()} after similar past events, {rel} (both rebased to 100 at today's last close); "
            f"their middle ranges {'overlap' if overlap else 'do not overlap'}. {ev}")


def render_compare(view_a: ScenarioView, view_b: ScenarioView, *, key: str = "") -> None:
    """Overlay of two subjects' median paths and bands, a difference table and a plain sentence. `key` must be unique."""
    k = key or "cmp"
    ra, rb = rebased(view_a), rebased(view_b)
    if ra is None or rb is None:
        who = [clean(v.subject.name) for v, r in ((view_a, ra), (view_b, rb)) if r is None]
        st.info(f"No scenario levels for {' and '.join(who)}, so the two cannot be compared. Nothing is drawn rather than a guess.",
                icon=":material/help:")
    else:
        top = min(ra[0][-1][0], rb[0][-1][0])
        hs = [h for h in sorted(set(view_a.horizons) | set(view_b.horizons)) if h <= top] or [top]
        if st.session_state.get(f"{k}_h") not in hs:
            st.session_state.pop(f"{k}_h", None)
        h = st.segmented_control("Over the next", hs, default=hs[-1], key=f"{k}_h", required=True,
                                 format_func=lambda x: _days(x).replace(" trading days", " days").replace(" trading day", " day")) or hs[-1]
        if "nifty" in (ra[1], rb[1]) and ra[1] != rb[1]:
            st.warning("One of the two has no price levels, so it is drawn as its move versus the Nifty. The two are not "
                       "directly comparable.", icon=":material/warning:")
        elif ra[1] == "nifty":
            st.caption("Neither has price levels here, so both are drawn as their move versus the Nifty, added to 100.")
        st.caption(compare_sentence(view_a, view_b, h))
        fig = compare_figure(view_a, view_b, _dark())
        st.plotly_chart(fig, key=f"{k}_fig", width="stretch", config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]},
                        alt=f"Comparison of {clean(view_a.subject.name)} and {clean(view_b.subject.name)}: median past-event paths and "
                            "middle-half bands, both rebased to 100")
        st.caption(f"A = {_label(view_a, view_b)}, B = {_label(view_b, view_a)}. Both lines start at 100 on the last close, "
                   "so the chart compares movement, not price.")
        rows = compare_rows(view_a, view_b)
        if rows:
            st.table(rows)
    with st.container(horizontal=True):
        for tag, v in (("A", view_a), ("B", view_b)):
            st.badge(f"{tag} {clean(v.subject.name)}: evidence {EVIDENCE_WORD[v.evidence_level]}, {v.n_events} past events "
                     f"({v.n_events_subject} with its own data)", color=EVIDENCE_COLOR[v.evidence_level])
    _footer_notes(view_a, view_b)
