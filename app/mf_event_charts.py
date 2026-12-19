"""Charts for the with/without-events view on the Explore page. Pure functions returning Altair charts, so they are testable."""

from __future__ import annotations

import altair as alt
import pandas as pd

import mf_candles as cdl

BLUE, INK, ORANGE, GREY, GREEN = "#1565C0", "#1F2933", "#B45309", "#9AA5B1", "#2E7D32"


def scenario_frame(none: pd.DataFrame, picked: pd.DataFrame, dates: dict[int, pd.Timestamp], last_close: float, start: pd.Timestamp | None = None) -> pd.DataFrame:
    """Long table (scenario, date, level quantiles) for the two bands drawn together; `start` (the last close's date) joins the bands to the price."""
    rows = []
    for name, q in (("No scheduled events", none), ("With the chosen events", picked)):
        if start is not None:
            rows.append({"Scenario": name, "date": pd.Timestamp(start), **{k: float(last_close) for k in ("p05", "p25", "p50", "p75", "p95")}})
        for _, r in q.iterrows():
            s = int(r["session"])
            if s in dates:
                rows.append({"Scenario": name, "date": pd.Timestamp(dates[s]), **{k: last_close * (1 + float(r[k])) for k in ("p05", "p25", "p50", "p75", "p95")}})
    return pd.DataFrame(rows)


def recent(pack: dict, key: str, n: int = 20) -> pd.DataFrame | None:
    """The subject's last `n` days of prices (with open, high, low and close where known), drawn as a price line before a range."""
    h = pack.get("history")
    if h is None or len(h) == 0:
        return None
    cols = [c for c in ("date", "open", "high", "low", "close") if c in h]
    d = h[h["key"] == key][cols].sort_values("date").tail(n)
    return d.reset_index(drop=True) if len(d) else None


def scenario_chart(none: pd.DataFrame, picked: pd.DataFrame, dates: dict[int, pd.Timestamp], last_close: float, event_dates: list[pd.Timestamp] | None = None,
                   height: int = 300, hist: pd.DataFrame | None = None) -> alt.Chart | None:
    """The two bands side by side; `hist` (recent days with open, high, low and close) adds a price line before them."""
    start = pd.Timestamp(hist["date"].iloc[-1]) if hist is not None and len(hist) else None
    df = scenario_frame(none, picked, dates, last_close, start)
    if df.empty:
        return None
    order = ["No scheduled events", "With the chosen events"]
    color = alt.Color("Scenario:N", sort=order, scale=alt.Scale(domain=order, range=[GREY, BLUE]), legend=alt.Legend(title=None, orient="bottom"))
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%d %b"))
    band = alt.Chart(df).mark_area(opacity=0.28).encode(x=x, y=alt.Y("p05:Q", title="Level", scale=alt.Scale(zero=False)), y2="p95:Q", color=color)
    edge = alt.Chart(df).transform_fold(["p05", "p95"], as_=["edge", "level"]).mark_line(strokeWidth=1.6).encode(
        x=x, y=alt.Y("level:Q", scale=alt.Scale(zero=False)), color=color, detail="edge:N",
        tooltip=["Scenario", alt.Tooltip("date:T", format="%d %b"), alt.Tooltip("level:Q", format=",.0f")])
    mid = alt.Chart(df).mark_line(strokeWidth=2, strokeDash=[2, 2]).encode(x=x, y=alt.Y("p50:Q", scale=alt.Scale(zero=False)), color=color)
    layers = [band, edge, mid]
    if event_dates:
        ev = pd.DataFrame({"date": pd.to_datetime(event_dates)})
        layers.append(alt.Chart(ev).mark_rule(color=ORANGE, strokeDash=[3, 4], opacity=0.8).encode(x="date:T"))
    if hist is None or not len(hist):
        return alt.layer(*layers).properties(height=height, width="container").add_params(cdl.pan_zoom())
    y = lambda f: alt.Y(f, title="Level", scale=alt.Scale(zero=False))  # noqa: E731
    past = cdl.layers(hist, x, y) + cdl.last_close(float(last_close), y, f"Last close {last_close:,.2f}")      # recent days as a price line, then the two ranges
    past.append(alt.Chart(pd.DataFrame({"date": [pd.Timestamp(hist["date"].iloc[-1])]})).mark_rule(color=GREY, strokeDash=[3, 3]).encode(x="date:T"))
    # one flat layer: a nested layer would copy the pan-and-zoom parameter into each child and break the chart
    return alt.layer(*past, *layers).properties(height=height, width="container").add_params(cdl.pan_zoom())


def effects_chart(eff: pd.DataFrame, height_per: int = 22) -> alt.Chart | None:
    """Per event day: how much wider the nine-in-ten range is at the horizon when only that day is switched on."""
    if eff is None or eff.empty:
        return None
    d = eff.copy()
    d["Day"] = d["date"].dt.strftime("%a %d %b") + " · " + d["title"].astype(str)
    d["Wider by"] = d["widening"] * 100
    d = d.sort_values("Wider by", ascending=False)
    bars = alt.Chart(d).mark_bar(color=BLUE, cornerRadiusEnd=2).encode(
        y=alt.Y("Day:N", sort=list(d["Day"]), title=None, axis=alt.Axis(labelLimit=240)), x=alt.X("Wider by:Q", title="Wider nine-in-ten range with this day alone (%)"),
        tooltip=["Day", alt.Tooltip("Wider by:Q", format=".1f")])
    text = alt.Chart(d).mark_text(align="left", dx=3, fontSize=10, color=INK).encode(y=alt.Y("Day:N", sort=list(d["Day"])), x="Wider by:Q", text=alt.Text("Wider by:Q", format=".1f"))
    return alt.layer(bars, text).properties(height=max(80, height_per * len(d)), width="container")
