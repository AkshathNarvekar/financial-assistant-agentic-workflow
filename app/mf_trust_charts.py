"""Charts for the Trust page. Data is read from the pack's validation block (never typed). Pure functions returning Altair charts, so they are testable."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd

BLUE, INK, ORANGE, GREY, GREEN, RED = "#1565C0", "#1F2933", "#B45309", "#9AA5B1", "#2E7D32", "#C62828"
HLAB = {1: "1 day", 5: "1 week", 21: "1 month", 63: "3 months"}
HORDER = list(HLAB.values())
BENCH = {"normal63": "Plain 63-day spread", "garch": "GARCH model", "india_vix": "India VIX"}


def skill_frame(v: dict[str, Any]) -> pd.DataFrame:
    """Rows (horizon, benchmark, period, skill in %). Positive: the MiroFish index range scored better."""
    bl = (v.get("baselines") or {}).get("periods") or {}
    recent = next((k for k in bl if k.endswith("_onward")), None)
    rows = []
    for per, tag in (("all", "All dates since 2019"), (recent, "Since 2023")):
        if not per:
            continue
        for h, lab in HLAB.items():
            for key, name in BENCH.items():
                s = (((bl.get(per) or {}).get(str(h)) or {}).get(key) or {}).get("skill")
                if s is not None:
                    rows.append({"Horizon": lab, "Compared with": name, "Period": tag, "Skill": round(s * 100, 2)})
    return pd.DataFrame(rows)


def skill_chart(v: dict[str, Any], height: int = 150) -> alt.Chart | None:
    """Two stacked panels (all dates, since 2023): grouped bars of the score against each benchmark by horizon, with a zero line."""
    df = skill_frame(v)
    if df.empty:
        return None
    panels = []
    for i, per in enumerate(dict.fromkeys(df["Period"])):
        d = df[df["Period"] == per]
        bars = (alt.Chart(d).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                .encode(x=alt.X("Horizon:N", sort=HORDER, title=None, axis=alt.Axis(labelAngle=0)),
                        xOffset=alt.XOffset("Compared with:N", sort=list(BENCH.values())),
                        y=alt.Y("Skill:Q", title="Better than benchmark (%)"),
                        color=alt.Color("Compared with:N", sort=list(BENCH.values()), scale=alt.Scale(domain=list(BENCH.values()), range=[GREY, BLUE, ORANGE]),
                                        legend=alt.Legend(title=None, orient="bottom") if i == 0 else None),
                        tooltip=["Horizon", "Compared with", alt.Tooltip("Skill:Q", format="+.1f")]))
        text = (alt.Chart(d).mark_text(dy=-6, fontSize=10, color=INK)
                .encode(x=alt.X("Horizon:N", sort=HORDER), xOffset=alt.XOffset("Compared with:N", sort=list(BENCH.values())),
                        y="Skill:Q", text=alt.Text("Skill:Q", format="+.1f")))
        zero = alt.Chart(d).mark_rule(color=INK, strokeDash=[4, 3]).encode(y=alt.datum(0))
        panels.append(alt.layer(bars, text, zero).properties(height=height, width="container", title=alt.TitleParams(per, anchor="start", fontSize=12, color=INK)))
    return alt.vconcat(*panels).resolve_scale(color="shared")


def coverage_frame(v: dict[str, Any], band: str = "coverage_90") -> pd.DataFrame:
    """Share of past outcomes inside the range, by horizon, for the index (all dates and each period), stocks and sectors."""
    rows: list[dict[str, Any]] = []
    for per, lab in (v.get("index_by_period") or {}).items():
        for h, r in lab.items():
            rows.append({"Horizon": HLAB.get(int(h), h), "Series": f"Nifty 50, {per}", "Share": r[band] * 100})
    for kind, name in (("stock", "Stocks"), ("sector", "Sectors")):
        for h in HLAB:
            r = ((v.get("calibration") or {}).get(str(h)) or {}).get(kind)
            if r:
                rows.append({"Horizon": HLAB[h], "Series": name, "Share": r[band] * 100})
    return pd.DataFrame(rows)


def coverage_chart(v: dict[str, Any], band: str = "coverage_90", height: int = 230, phone: bool = False) -> alt.Chart | None:
    df = coverage_frame(v, band)
    if df.empty:
        return None
    ideal = 90.0 if band == "coverage_90" else 50.0
    lo, hi = (70, 100) if band == "coverage_90" else (30, 70)
    order = list(dict.fromkeys(df["Series"]))
    line = (alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=2)
            .encode(x=alt.X("Horizon:N", sort=HORDER, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Share:Q", title="Outcomes inside the range (%)", scale=alt.Scale(domain=[lo, hi])),
                    color=alt.Color("Series:N", sort=order, legend=alt.Legend(title=None, orient="bottom", columns=1, labelLimit=230) if phone else alt.Legend(title=None, orient="right", labelLimit=170)),
                    tooltip=["Series", "Horizon", alt.Tooltip("Share:Q", format=".0f")]))
    rule = alt.Chart(pd.DataFrame({"y": [ideal]})).mark_rule(color=GREEN, strokeDash=[5, 4], strokeWidth=2).encode(y="y:Q")
    label = alt.Chart(pd.DataFrame({"y": [ideal], "t": [f"ideal {ideal:.0f}%"]})).mark_text(align="left", dx=4, dy=-6, color=GREEN, fontSize=11).encode(y="y:Q", text="t:N", x=alt.value(2))
    return alt.layer(line, rule, label).properties(height=max(height, 380) if phone else height, width="container")


def maturity_frame(first_stamp: str, session_dates: pd.DataFrame, resolved_by_h: dict[int, int] | None = None) -> pd.DataFrame:
    """When each horizon of the first stamp resolves: session h after the stamp date, from the pack's session calendar."""
    rows = []
    for h, lab in HLAB.items():
        r = session_dates[session_dates["session"] == h]
        if len(r):
            rows.append({"Horizon": lab, "Start": pd.Timestamp(first_stamp), "Results arrive": pd.Timestamp(r["date"].iloc[0]), "h": h})
    return pd.DataFrame(rows)


def maturity_chart(first_stamp: str, session_dates: pd.DataFrame, today: pd.Timestamp | None = None, height: int = 150) -> alt.Chart | None:
    """Timeline from the frozen date to the day each horizon can first be scored, with a marker for today."""
    df = maturity_frame(first_stamp, session_dates)
    if df.empty:
        return None
    today = pd.Timestamp(today if today is not None else pd.Timestamp.today()).normalize()
    bars = alt.Chart(df).mark_bar(height=14, cornerRadius=3, color=BLUE, opacity=0.35).encode(
        y=alt.Y("Horizon:N", sort=HORDER, title=None), x=alt.X("Start:T", title=None, axis=alt.Axis(format="%d %b")), x2="Results arrive:T",
        tooltip=["Horizon", alt.Tooltip("Start:T", format="%d %b %Y"), alt.Tooltip("Results arrive:T", format="%d %b %Y")])
    dots = alt.Chart(df).mark_point(filled=True, size=90, color=BLUE).encode(y=alt.Y("Horizon:N", sort=HORDER), x="Results arrive:T")
    now = alt.Chart(pd.DataFrame({"d": [today], "t": ["today"]})).mark_rule(color=GREEN, strokeDash=[4, 3], strokeWidth=2).encode(x="d:T")
    lab = alt.Chart(pd.DataFrame({"d": [today], "t": ["today"]})).mark_text(align="left", dx=4, dy=-4, color=GREEN, fontSize=11, baseline="bottom").encode(x="d:T", text="t:N", y=alt.value(0))
    return alt.layer(bars, dots, now, lab).properties(height=height, width="container")


def live_chart(timeline: list[dict[str, Any]], height: int = 200) -> alt.Chart | None:
    """Running share of resolved forecasts inside the 50% and 90% bands, in order of target date, against the ideal lines."""
    if not timeline:
        return None
    df = pd.DataFrame(timeline)
    df["target_date"] = pd.to_datetime(df["target_date"])
    long = df.melt(id_vars=["target_date", "n"], value_vars=["inside_50", "inside_90"], var_name="Band", value_name="Share")
    long["Band"] = long["Band"].map({"inside_50": "Middle half", "inside_90": "Wide range"})
    long["Share"] = long["Share"] * 100
    line = alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("target_date:T", title=None, axis=alt.Axis(format="%d %b")), y=alt.Y("Share:Q", title="Resolved forecasts inside (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Band:N", scale=alt.Scale(domain=["Middle half", "Wide range"], range=[BLUE, ORANGE]), legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Band", alt.Tooltip("target_date:T", format="%d %b %Y"), "n", alt.Tooltip("Share:Q", format=".0f")])
    ideal = alt.Chart(pd.DataFrame({"y": [50, 90]})).mark_rule(color=GREEN, strokeDash=[5, 4]).encode(y="y:Q")
    return alt.layer(line, ideal).properties(height=height, width="container")


def forest_chart(e: pd.DataFrame, row_h: int = 18, top: int = 16) -> alt.Chart | None:
    """Per release type: the Nifty's move on reacting sessions as a multiple of a normal day, with its interval; 1.0 is normal.
    Draws the release types with the largest ratios, every reliably bigger one included, at most `top` rows; the rest are in the table."""
    if e is None or len(e) == 0:
        return None
    d = e[~e["pool"]].sort_values("ratio", ascending=False)
    keep = d[d["distinct"]]
    d = pd.concat([keep, d[~d["distinct"]].head(max(0, top - len(keep)))]).sort_values("ratio", ascending=False).copy()
    d["Result"] = d["distinct"].map({True: "Reliably bigger", False: "Not reliably different"})
    base = alt.Chart(d).encode(y=alt.Y("label:N", sort=list(d["label"]), title=None, axis=alt.Axis(labelLimit=200)))
    rng = base.mark_rule(strokeWidth=2).encode(x=alt.X("ci_low:Q", title="Times a normal day's move (1.0 is normal)"), x2="ci_high:Q",
                                                color=alt.Color("Result:N", scale=alt.Scale(domain=["Reliably bigger", "Not reliably different"], range=[BLUE, GREY]), legend=alt.Legend(title=None, orient="bottom")))
    pts = base.mark_point(filled=True, size=50, opacity=1).encode(x="ratio:Q", color="Result:N",
                                                                  tooltip=["label", alt.Tooltip("n:Q", title="Sessions"), alt.Tooltip("ratio:Q", format=".2f"), alt.Tooltip("ci_low:Q", format=".2f"), alt.Tooltip("ci_high:Q", format=".2f")])
    one = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color=GREEN, strokeDash=[5, 4], strokeWidth=2).encode(x="x:Q")
    return alt.layer(rng, pts, one).properties(height=max(120, row_h * len(d)), width="container")


def reaction_chart(r: pd.DataFrame, height: int = 200) -> alt.Chart | None:
    """The Nifty's move on the reacting session after each past release of one family, coloured by versus-expectation, with a zero line."""
    if r is None or len(r) == 0 or "nifty_ret_1" not in r:
        return None
    d = pd.DataFrame({"Date": pd.to_datetime(r["date"]), "Move": r["nifty_ret_1"] * 100,
                      "Versus expectation": r["surprise_dir"].fillna("n/a").astype(str).str.capitalize()}).dropna(subset=["Move"])
    if d.empty:
        return None
    pts = alt.Chart(d).mark_circle(size=70, opacity=0.85).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%b %Y")), y=alt.Y("Move:Q", title="Nifty move on the reacting session (%)"),
        color=alt.Color("Versus expectation:N", legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), alt.Tooltip("Move:Q", format="+.2f"), "Versus expectation"])
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(y="y:Q")
    return alt.layer(pts, zero).properties(height=height, width="container")
