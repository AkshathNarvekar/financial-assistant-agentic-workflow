"""Diagrams and small charts that explain the system on the About and Trust pages. Data comes from the pack (never typed in).
Diagrams are Graphviz DOT text, which Streamlit draws in the browser without extra packages."""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd

BLUE, INK, ORANGE, GREY, GREEN, RED = "#1565C0", "#1F2933", "#B45309", "#9AA5B1", "#2E7D32", "#C62828"
HLAB = {1: "1 day", 5: "1 week", 21: "1 month", 63: "3 months"}


def _dot(body: str, rankdir: str = "LR", size: str = "") -> str:
    return ("digraph G {\n"
            f"  rankdir={rankdir}; bgcolor=\"transparent\"; nodesep=0.35; ranksep=0.45;" + (f" size=\"{size}\";" if size else "") + "\n"
            "  node [shape=box, style=\"rounded,filled\", fillcolor=\"#F5F7FA\", color=\"#9AA5B1\", fontname=\"Helvetica\", fontsize=11, fontcolor=\"#1F2933\", margin=\"0.15,0.08\"];\n"
            "  edge [color=\"#9AA5B1\", arrowsize=0.7, fontname=\"Helvetica\", fontsize=9, fontcolor=\"#52606D\"];\n"
            + body + "\n}")


def pipeline_dot() -> str:
    """Data in, range out, and the daily check against what happened."""
    return _dot("""
  subgraph cluster_in { label="Data in"; fontname="Helvetica"; fontsize=10; fontcolor="#52606D"; color="#E4E7EB"; style="rounded";
    px [label="Daily prices\\nNifty 50, stocks"]; cal [label="Event calendar\\nRBI, Fed, CPI, jobs..."]; us [label="Last US session\\n(S&P 500)"]; }
  vol [label="1. Today's volatility\\nfrom recent moves"];
  sh [label="2. Resample real\\npast daily moves"];
  ev [label="3. Scale event days\\nby past reactions"];
  paths [label="4. 1,000 possible\\npaths", fillcolor="#E3F2FD", color="#1565C0"];
  rng [label="5. Ranges\\nmiddle half and nine in ten", fillcolor="#E3F2FD", color="#1565C0"];
  led [label="6. Frozen in the log\\nbefore the outcome"];
  sc [label="7. Scored against\\nwhat happened", fillcolor="#E8F5E9", color="#2E7D32"];
  px -> vol -> sh -> ev -> paths -> rng -> led -> sc;
  cal -> ev; us -> paths [label="first day only"];
  sc -> vol [style=dashed, label="checks the method, never refits it", constraint=false];
""")


def stock_dot() -> str:
    """How a stock or sector range is tied to the index paths."""
    return _dot("""
  n [label="Nifty 50 path", fillcolor="#E3F2FD", color="#1565C0"];
  b [label="x beta\\n(how strongly it follows the Nifty)"];
  o [label="+ its own noise\\n(resampled from its history)"];
  s [label="Stock or sector path", fillcolor="#E3F2FD", color="#1565C0"];
  n -> b -> s; o -> s;
""", size="6,1.6")


def test_dot() -> str:
    """How every past test was run, so nothing from the future leaks in."""
    return _dot("""
  d [label="Pick a past date"];
  u [label="Use only data\\nfrom before it"];
  r [label="Build the range"];
  w [label="Look at what\\nhappened next"];
  c [label="Inside or outside?\\nCount and score", fillcolor="#E8F5E9", color="#2E7D32"];
  rule [label="Pass rules written\\nbefore any result", shape=note, fillcolor="#FFF8E1", color="#B45309"];
  base [label="Same test for simple\\nmethods (GARCH, India VIX)", shape=note, fillcolor="#FFF8E1", color="#B45309"];
  d -> u -> r -> w -> c; rule -> c [style=dashed]; base -> c [style=dashed];
  c -> d [label="repeat for many dates", style=dashed, constraint=false];
""", size="8,2.2")


def paths_chart(pack: dict[str, Any], key: str = "index:NIFTY", n_paths: int = 25, height: int = 260) -> alt.Chart | None:
    """A handful of the simulated paths drawn over the range they make: the idea of the method in one picture."""
    p, f = pack.get("paths"), pack.get("fans")
    if p is None or f is None or not len(p) or not len(f):
        return None
    p = p[(p["key"] == key) & (p["path"] < n_paths)].copy()
    f = f[f["key"] == key].copy()
    if p.empty or f.empty:
        return None
    p["Change (%)"] = p["ret"] * 100
    for c in ("p05", "p25", "p50", "p75", "p95"):
        f[c] = f[c] * 100
    x = alt.X("session:Q", title="Trading days ahead")
    band90 = alt.Chart(f).mark_area(color=BLUE, opacity=0.12).encode(x=x, y=alt.Y("p05:Q", title="Change from today (%)"), y2="p95:Q")
    band50 = alt.Chart(f).mark_area(color=BLUE, opacity=0.22).encode(x=x, y="p25:Q", y2="p75:Q")
    lines = alt.Chart(p).mark_line(strokeWidth=0.8, opacity=0.45, color=GREY).encode(x=x, y="Change (%):Q", detail="path:N")
    mid = alt.Chart(f).mark_line(color=BLUE, strokeWidth=2).encode(x=x, y="p50:Q")
    return alt.layer(band90, band50, lines, mid).properties(height=height, width="container")


def width_frame(pack: dict[str, Any]) -> pd.DataFrame:
    """Width of the nine-in-ten range by days ahead, for the Nifty and the median stock."""
    f = pack.get("fans")
    if f is None or not len(f):
        return pd.DataFrame()
    f = f.assign(width=(f["p95"] - f["p05"]) * 100, kind=f["key"].str.split(":").str[0])
    rows = []
    for kind, lab in (("index", "Nifty 50"), ("sector", "Typical sector"), ("stock", "Typical stock")):
        d = f[f["kind"] == kind]
        if len(d):
            g = d.groupby("session")["width"].median().reset_index()
            g["Series"] = lab
            rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def width_chart(pack: dict[str, Any], height: int = 220) -> alt.Chart | None:
    d = width_frame(pack)
    if d.empty:
        return None
    order = ["Nifty 50", "Typical sector", "Typical stock"]
    color = alt.Color("Series:N", sort=order, scale=alt.Scale(domain=order, range=[BLUE, ORANGE, GREY]), legend=None)
    x = alt.X("session:Q", title="Trading days ahead", scale=alt.Scale(domain=[0, float(d["session"].max()) * 1.18]))
    line = alt.Chart(d).mark_line(strokeWidth=2.2).encode(
        x=x, y=alt.Y("width:Q", title="Range width (%)", scale=alt.Scale(domain=[0, float(d["width"].max()) * 1.1])), color=color,
        tooltip=["Series", alt.Tooltip("session:Q", title="Days ahead"), alt.Tooltip("width:Q", title="Width (%)", format=".1f")])
    end = d.loc[d.groupby("Series")["session"].idxmax()]
    label = alt.Chart(end).mark_text(align="left", dx=6, fontSize=11, fontWeight="bold").encode(x=x, y="width:Q", text="Series:N", color=color)
    return alt.layer(line, label).properties(height=height, width="container")


def multiplier_chart(pack: dict[str, Any], top: int = 10, height_per: int = 20) -> alt.Chart | None:
    """Upcoming scheduled days and how much bigger than a normal day the model makes them (1.0 is a normal day)."""
    ev = pack.get("events")
    if ev is None or not len(ev) or "mult" not in ev:
        return None
    d = ev.sort_values("offset").head(top).copy()
    d["Day"] = pd.to_datetime(d["date"]).dt.strftime("%a %d %b") + " · " + d["title"].astype(str).str.slice(0, 40)
    d["one"] = 1.0
    d["Side"] = np.where(d["mult"] >= 1, "Bigger than normal", "Quieter than normal")
    lo, hi = min(0.8, float(d["mult"].min()) - 0.05), max(1.2, float(d["mult"].max()) + 0.05)
    y = alt.Y("Day:N", sort=list(d["Day"]), title=None, axis=alt.Axis(labelLimit=340, labelOverlap=False))
    xs = alt.X("mult:Q", title="Times a normal day's move (1.0 is normal)", scale=alt.Scale(domain=[lo, hi], zero=False, nice=False))
    color = alt.Color("Side:N", scale=alt.Scale(domain=["Bigger than normal", "Quieter than normal"], range=[ORANGE, BLUE]), legend=None)
    tip = ["Day", alt.Tooltip("mult:Q", title="Times normal", format=".2f")]
    stem = alt.Chart(d).mark_rule(strokeWidth=3).encode(y=y, x=xs, x2="one:Q", color=color, tooltip=tip)
    dot = alt.Chart(d).mark_circle(size=90, opacity=1).encode(y=y, x=xs, color=color, tooltip=tip)
    one = alt.Chart(d).mark_rule(color=INK, strokeDash=[4, 3]).encode(x=alt.X("one:Q", scale=alt.Scale(domain=[lo, hi], zero=False, nice=False)))
    return alt.layer(one, stem, dot).properties(height=alt.Step(24), width="container")


def replay_frame(rates: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for kind, lab in (("index", "Nifty 50"), ("sector", "Sectors"), ("stock", "Stocks")):
        for h, r in (rates.get(kind) or {}).items():
            for band, ideal in (("inside_50", 50), ("inside_90", 90)):
                rows.append({"Subject": lab, "Horizon": HLAB.get(int(h), h), "Range": "Middle half" if band == "inside_50" else "Nine in ten",
                             "Share": r[band] * 100, "Ideal": ideal, "Replays": r["n"]})
    return pd.DataFrame(rows)


def replay_chart(rates: dict[str, Any], height: int = 150) -> alt.Chart | None:
    """Share of replayed outcomes inside each range, by subject and horizon, with the ideal marked: one panel per range."""
    d = replay_frame(rates)
    if d.empty:
        return None
    hord = [h for h in HLAB.values() if h in set(d["Horizon"])]
    panels = []
    for rng in ("Middle half", "Nine in ten"):
        r = d[d["Range"] == rng]
        bars = alt.Chart(r).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
            x=alt.X("Horizon:N", sort=hord, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("Subject:N", sort=["Nifty 50", "Sectors", "Stocks"]),
            y=alt.Y("Share:Q", title="Inside (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Subject:N", sort=["Nifty 50", "Sectors", "Stocks"], scale=alt.Scale(domain=["Nifty 50", "Sectors", "Stocks"], range=[BLUE, ORANGE, GREY]),
                            legend=alt.Legend(title=None, orient="bottom") if rng == "Nine in ten" else None),
            tooltip=["Subject", "Horizon", "Range", alt.Tooltip("Share:Q", format=".0f"), "Replays"])
        ideal = alt.Chart(pd.DataFrame({"y": [float(r["Ideal"].iloc[0])]})).mark_rule(color=GREEN, strokeDash=[4, 3], strokeWidth=1.5).encode(y="y:Q")
        panels.append(alt.layer(bars, ideal).properties(height=height, width="container",
                                                         title=alt.TitleParams(f"{rng} (ideal {int(r['Ideal'].iloc[0])}%)", anchor="start", fontSize=12, color=INK)))
    return alt.vconcat(*panels).resolve_scale(color="shared")


def evidence_frame(v: dict[str, Any]) -> pd.DataFrame:
    ee = v.get("event_effect") or {}
    rows = []
    for h in ("5", "21", "63"):
        for per in ("2019-2022", "2023-now"):
            p = (ee.get(h) or {}).get(per)
            if p and "d_ic_t_non_overlapping" in p:
                rows.append({"Horizon": HLAB[int(h)], "Period": per, "Evidence": float(p["d_ic_t_non_overlapping"]), "Events tested": p.get("situations")})
    return pd.DataFrame(rows)


def evidence_chart(v: dict[str, Any], height: int = 170) -> alt.Chart | None:
    """Strength of evidence that events help pick stocks, against the bar of 2 the rule needed."""
    d = evidence_frame(v)
    if d.empty:
        return None
    lim = max(2.5, float(np.abs(d["Evidence"]).max()) + 0.5)
    bars = alt.Chart(d).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("Horizon:N", sort=[h for h in HLAB.values() if h in set(d["Horizon"])], title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Period:N", y=alt.Y("Evidence:Q", title="Strength of evidence", scale=alt.Scale(domain=[-lim, lim])),
        color=alt.Color("Period:N", scale=alt.Scale(range=[GREY, BLUE]), legend=alt.Legend(title=None, orient="right")),
        tooltip=["Horizon", "Period", alt.Tooltip("Evidence:Q", format="+.2f"), "Events tested"])
    bar = alt.Chart(pd.DataFrame({"y": [2.0], "t": ["needed to pass"]}))
    need = bar.mark_rule(color=GREEN, strokeDash=[4, 3]).encode(y="y:Q")
    lab = bar.mark_text(align="left", dx=4, dy=-6, color=GREEN, fontSize=10).encode(y="y:Q", text="t:N", x=alt.value(0))
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color=INK).encode(y="y:Q")
    return alt.layer(bars, need, lab, zero).properties(height=height, width="container")


def sector_chart(v: dict[str, Any], height: int = 170) -> alt.Chart | None:
    """Sector coverage by horizon against the ideal for each range."""
    rows = []
    for h, lab in HLAB.items():
        r = ((v.get("calibration") or {}).get(str(h)) or {}).get("sector")
        if r:
            rows += [{"Horizon": lab, "Range": "Middle half", "Share": r["coverage_50"] * 100, "Ideal": 50},
                     {"Horizon": lab, "Range": "Nine in ten", "Share": r["coverage_90"] * 100, "Ideal": 90}]
    if not rows:
        return None
    d = pd.DataFrame(rows)
    hord = [h for h in HLAB.values() if h in set(d["Horizon"])]
    color = alt.Color("Range:N", scale=alt.Scale(domain=["Middle half", "Nine in ten"], range=[BLUE, ORANGE]), legend=alt.Legend(title=None, orient="right"))
    line = alt.Chart(d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Horizon:N", sort=hord, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Share:Q", title="Inside the range (%)", scale=alt.Scale(domain=[0, 100])),
        color=color, tooltip=["Horizon", "Range", alt.Tooltip("Share:Q", format=".0f")])
    ideal = alt.Chart(d).mark_line(strokeDash=[4, 3], strokeWidth=1.2).encode(x=alt.X("Horizon:N", sort=hord), y="Ideal:Q", color=color)
    return alt.layer(ideal, line).properties(height=height, width="container")
