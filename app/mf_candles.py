"""The price line for every chart that shows price history: one clean line of closes, green when the stretch shown ended up and red
when it ended down, a dotted line at the last close, and a hover guide that shows the day's close (and open, high and low where known).
Pure Altair, so every chart can use it and tests can build it."""

from __future__ import annotations

import itertools
from typing import Any, Callable

import altair as alt
import pandas as pd

UP, DOWN, GUIDE = "#1E8E3E", "#D93025", "#9AA5B1"
OHLC = ("open", "high", "low", "close")
_ids = itertools.count()


def has_ohlc(d: pd.DataFrame | None) -> bool:
    """True when every row has an open, high, low and close (sector baskets and old packs have closes only)."""
    return d is not None and len(d) > 0 and all(c in d for c in OHLC) and bool(d[list(OHLC)].notna().all().all())


def trend_colour(d: pd.DataFrame) -> str:
    """Green if the last close is at or above the first one shown, red otherwise."""
    c = d["close"].astype(float)
    return UP if len(c) < 2 or c.iloc[-1] >= c.iloc[0] else DOWN


def layers(d: pd.DataFrame, x: Any, y: Callable[[str], Any], base: Callable[[pd.DataFrame], alt.Chart] = alt.Chart, color: str | None = None,
           fmt: str = ",.2f", width: float = 2.0) -> list[alt.Chart]:
    """Line of closes plus a hover guide (a vertical rule and a dot on the nearest day, with its numbers). `x` is the date encoding and
    `y(field)` the y encoding, so the line shares the chart's own axes."""
    color = color or trend_colour(d)
    hover = alt.selection_point(name=f"hover{next(_ids)}", on="pointermove", nearest=True, fields=["date"], empty=False, clear="pointerout")
    tip = [alt.Tooltip("date:T", title="Date", format="%a %d %b %Y"), alt.Tooltip("close:Q", title="Close", format=fmt)]
    if has_ohlc(d):
        tip += [alt.Tooltip("open:Q", title="Open", format=fmt), alt.Tooltip("high:Q", title="High", format=fmt), alt.Tooltip("low:Q", title="Low", format=fmt)]
    line = base(d).mark_line(color=color, strokeWidth=width).encode(x=x, y=y("close:Q"))
    catch = base(d).mark_point(opacity=0, size=200).encode(x=x, y=y("close:Q"), tooltip=tip).add_params(hover)
    rule = base(d).mark_rule(color=GUIDE, strokeDash=[2, 2]).encode(x=x, opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    dot = base(d).mark_circle(color=color, size=60, stroke="white", strokeWidth=1.5).encode(
        x=x, y=y("close:Q"), opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    return [line, rule, dot, catch]


def last_close(value: float, y: Callable[[str], Any], label: str, base: Callable[[pd.DataFrame], alt.Chart] = alt.Chart) -> list[alt.Chart]:
    """A dotted level at the last close with its value written on it, as on a quote page."""
    d = pd.DataFrame({"v": [value], "t": [label]})
    rule = base(d).mark_rule(color=GUIDE, strokeDash=[2, 3]).encode(y=y("v:Q"))
    text = base(d).mark_text(align="left", baseline="bottom", dx=4, dy=-2, fontSize=10, color="#52606D").encode(y=y("v:Q"), text="t:N", x=alt.value(0))
    return [rule, text]


def pan_zoom() -> alt.Parameter:
    """Drag to move along the dates and scroll to zoom; double-click resets."""
    return alt.selection_interval(bind="scales", encodings=["x"])
