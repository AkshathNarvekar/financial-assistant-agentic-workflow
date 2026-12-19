"""Per-stock, per-sector and market event study (point-in-time, Nifty-relative).

For one event type and an ``as_of`` date it finds the catalogue events that
``event_analogue`` would use (same type, realised by ``as_of``, the shock itself
excluded) and measures, at 1, 5 and 21 sessions after the event close:

  * the Nifty return (percent);
  * each stock's return minus the Nifty return (percent);
  * each sector's equal-weight average of member stock returns minus the Nifty.

T0 follows event_analogue: the last close before ``event_date`` (``after_close``
events: the last close on or before it). The helpers ``base_index`` /
``is_realised`` / ``quantile`` mirror that module; they are duplicated here so this
package never imports the agents package (which would be circular once the agent is
exported). ``tests/unit/test_impact_engine.py`` checks they agree.
"""

from __future__ import annotations

import math
import warnings
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Sequence

import numpy as np

from mirofish.impact.loader import PricePanel

HORIZONS: tuple[int, ...] = (1, 5, 21)
MIN_STOCKS_PER_EVENT = 10      # an event with fewer valid stocks is not "usable"
MIN_SECTOR_MEMBERS = 3         # a sector average needs this many valid members


# ---------------------------------------------------------------------------
# Calendar helpers (mirror event_analogue)
# ---------------------------------------------------------------------------
def base_index(dates: Sequence[date], event_date: date, after_close: bool) -> int | None:
    idx = (bisect_right(dates, event_date) if after_close else bisect_left(dates, event_date)) - 1
    return idx if idx >= 0 else None


def is_realised(dates: Sequence[date], event_date: date, max_h: int) -> bool:
    return bisect_left(dates, event_date) + max_h <= len(dates) - 1


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not len(sorted_vals):
        raise ValueError("empty sample")
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


# ---------------------------------------------------------------------------
# Event selection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EventWindow:
    event_id: str
    title: str
    event_date: date
    base_idx: int           # index of the T0 close on the panel calendar
    after_close: bool = False
    direction: str | None = None
    tags: tuple[str, ...] = ()
    sectors: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.title} {self.event_date.isoformat()}"


def _field(ev: Any, name: str, default: Any = None) -> Any:
    return ev.get(name, default) if isinstance(ev, dict) else getattr(ev, name, default)


def _type_value(t: Any) -> str:
    return str(getattr(t, "value", t))


def select_events(
    dates: Sequence[date],
    catalogue: Sequence[Any],
    event_type: str,
    shock_date: date | None = None,
    shock_title: str | None = None,
    max_h: int = max(HORIZONS),
) -> tuple[list[EventWindow], dict[str, int]]:
    """Catalogue events usable at the panel's last date (``dates`` is already <= as_of).

    Returns (windows sorted by date, counts of dropped events by reason).
    """
    wanted = _type_value(event_type)
    dropped = {"not_realised": 0, "no_benchmark_history": 0}
    out: list[EventWindow] = []
    for ev in catalogue:
        if _type_value(_field(ev, "event_type")) != wanted:
            continue
        ev_date, title = _field(ev, "event_date"), str(_field(ev, "title", ""))
        if shock_date is not None and ev_date == shock_date:
            continue
        if shock_title is not None and title.lower() == shock_title.lower():
            continue
        if not is_realised(dates, ev_date, max_h):
            dropped["not_realised"] += 1
            continue
        idx = base_index(dates, ev_date, bool(_field(ev, "after_close", False)))
        if idx is None:
            dropped["no_benchmark_history"] += 1
            continue
        out.append(EventWindow(
            str(_field(ev, "id", title)), title, ev_date, idx,
            bool(_field(ev, "after_close", False)),
            _field(ev, "direction", None),
            tuple(str(t).lower() for t in (_field(ev, "tags", None) or ())),
            tuple(_field(ev, "sectors", None) or ()),
        ))
    out.sort(key=lambda w: w.event_date)
    return out, dropped


# ---------------------------------------------------------------------------
# Analogue matching: direction and the OTHER bucket
# ---------------------------------------------------------------------------
MIN_MATCH = 3      # same-direction (or tag-matched) analogues needed before narrowing


@dataclass
class MatchInfo:
    """What the matching step did (shared by event_impact and event_analogue)."""

    n_same_direction: int | None = None   # realised same-type same-direction events, if a direction was given
    direction_matched: bool = False       # analogues were narrowed to the same direction
    direction_fallback: bool = False      # direction given but too few same-direction events
    other_blocked: bool = False           # OTHER with fewer than MIN_MATCH tag/sector matches
    n_other_matches: int | None = None
    warnings: list[str] = field(default_factory=list)


def apply_matching(
    items: Sequence[Any],
    event_type: Any,
    direction: str | None = None,
    tags: Sequence[str] = (),
    sectors: Sequence[str] = (),
    min_n: int = MIN_MATCH,
) -> tuple[list[Any], MatchInfo]:
    """Narrow already type-filtered, already realised analogues (catalogue events or
    EventWindows; anything with optional ``direction`` / ``tags`` / ``sectors``).

    * OTHER: the mixed OTHER bucket is never used as is. Analogues are the OTHER
      entries sharing at least one tag with the shock (or, when the shock has no
      tags, at least one sector), and only if there are at least ``min_n`` of them.
    * Other types, shock has a direction other than NONE: same-direction entries if
      at least ``min_n`` exist, otherwise all entries of the type plus a warning.
    """
    info = MatchInfo()
    items = list(items)
    if _type_value(event_type) == "OTHER":
        wanted_tags = {str(t).lower() for t in tags}
        wanted_sec = set(sectors)
        if wanted_tags:
            matched = [x for x in items
                       if wanted_tags & {str(t).lower() for t in (_field(x, "tags", None) or ())}]
        elif wanted_sec:
            matched = [x for x in items if wanted_sec & set(_field(x, "sectors", None) or ())]
        else:
            matched = []
        info.n_other_matches = len(matched)
        if len(matched) >= min_n:
            return matched, info
        info.other_blocked = True
        info.warnings.append(
            f"event type OTHER: not matched to past events ({len(matched)} tag/sector "
            f"matches, need {min_n}); no analogues used"
        )
        return [], info
    if direction in (None, "NONE"):
        return items, info
    if not any(_field(x, "direction", None) for x in items):
        return items, info  # no past event of this type carries a direction, so there is nothing to match and nothing to warn about
    same = [x for x in items if _field(x, "direction", None) == direction]
    info.n_same_direction = len(same)
    if len(same) >= min_n:
        info.direction_matched = True
        return same, info
    info.direction_fallback = True
    info.warnings.append(f"direction not matched: {len(same)} same-direction events")
    return items, info


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------
@dataclass
class EventReturns:
    """Realised numbers for a list of events. Axes: E events, H horizons, N stocks."""

    windows: list[EventWindow]
    horizons: tuple[int, ...]
    bench: np.ndarray                  # (E, H) Nifty return, percent
    stock_rel: np.ndarray              # (E, H, N) stock minus Nifty, percent
    sector_rel: np.ndarray             # (E, H, S) sector average minus Nifty
    n_stocks: np.ndarray               # (E,) stocks with a valid return at the longest horizon
    usable: np.ndarray                 # (E,) bool


def compute_event_returns(
    panel: PricePanel,
    windows: Sequence[EventWindow],
    horizons: Sequence[int] = HORIZONS,
) -> EventReturns:
    horizons = tuple(int(h) for h in horizons)
    E, H, N = len(windows), len(horizons), len(panel.symbols)
    S = len(panel.sectors)
    bench = np.full((E, H), np.nan)
    stock_rel = np.full((E, H, N), np.nan)
    close, b = panel.close, panel.bench
    T = len(panel.dates)

    with np.errstate(invalid="ignore", divide="ignore"):
        for e, w in enumerate(windows):
            t0 = w.base_idx
            b0 = b[t0]
            c0 = close[t0]
            if not np.isfinite(b0) or b0 <= 0:
                continue
            for hi, h in enumerate(horizons):
                j = t0 + h
                if j >= T or not np.isfinite(b[j]):
                    continue
                bret = (b[j] / b0 - 1.0) * 100.0
                bench[e, hi] = bret
                ret = (close[j] / c0 - 1.0) * 100.0
                clean = (panel.jump_cum[j] - panel.jump_cum[t0]) == 0
                valid = np.isfinite(ret) & np.isfinite(c0) & (c0 > 0) & clean
                stock_rel[e, hi, valid] = ret[valid] - bret

    sector_rel = np.full((E, H, S), np.nan)
    for s in range(S):
        cols = np.where(panel.sector_idx == s)[0]
        if not len(cols):
            continue
        block = stock_rel[:, :, cols]
        cnt = np.isfinite(block).sum(axis=2)
        tot = np.nansum(block, axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = tot / cnt
        avg[cnt < MIN_SECTOR_MEMBERS] = np.nan
        sector_rel[:, :, s] = avg

    last = H - 1
    n_stocks = np.isfinite(stock_rel[:, last, :]).sum(axis=1) if E else np.zeros(0, int)
    usable = np.isfinite(bench[:, last]) & (n_stocks >= MIN_STOCKS_PER_EVENT) if E else np.zeros(0, bool)
    return EventReturns(list(windows), horizons, bench, stock_rel, sector_rel, n_stocks, usable)


def relative_paths(
    panel: PricePanel, window: EventWindow, columns: Sequence[int], max_h: int
) -> dict[int, list[float]] | None:
    """Cumulative relative return (percent) per session 0..max_h for stock columns.

    Stocks with any gap or a probable corporate-action jump in the window are omitted.
    """
    t0 = window.base_idx
    if t0 + max_h >= len(panel.dates):
        return None
    b = panel.bench[t0: t0 + max_h + 1]
    if not np.all(np.isfinite(b)) or b[0] <= 0:
        return None
    out: dict[int, list[float]] = {}
    for c in columns:
        px = panel.close[t0: t0 + max_h + 1, c]
        if not np.all(np.isfinite(px)) or px[0] <= 0:
            continue
        if panel.jump_cum[t0 + max_h, c] - panel.jump_cum[t0, c] != 0:
            continue
        rel = (px / px[0] - b / b[0]) * 100.0
        out[c] = [round(float(v), 3) for v in rel]
    return out


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def hit_rate(values: np.ndarray, median: float) -> float:
    """Share of events whose value has the same sign as the median (0.5 if median == 0)."""
    v = values[np.isfinite(values)]
    if not len(v):
        return float("nan")
    if median == 0:
        return 0.5
    return float((np.sign(v) == np.sign(median)).mean())


def summarise(values: Sequence[float]) -> dict[str, float | int] | None:
    """median / p25 / p75 / hit_rate / n of a 1-D sample (NaN ignored); None if empty."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    s = np.sort(v)
    med = quantile(s, 0.5)
    return {
        "median": round(med, 4), "p25": round(quantile(s, 0.25), 4),
        "p75": round(quantile(s, 0.75), 4),
        "hit_rate": round(hit_rate(v, med), 4), "n": int(len(v)),
    }


@dataclass
class ColumnStats:
    """Vectorised summary of an (E, K) matrix over events, one entry per column."""

    median: np.ndarray
    p25: np.ndarray
    p75: np.ndarray
    hit: np.ndarray
    n: np.ndarray


def column_stats(mat: np.ndarray) -> ColumnStats:
    mat = np.asarray(mat, dtype=float)
    K = mat.shape[1]
    if mat.shape[0] == 0:
        nan = np.full(K, np.nan)
        return ColumnStats(nan, nan.copy(), nan.copy(), nan.copy(), np.zeros(K, int))
    n = np.isfinite(mat).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(mat, axis=0)
        p25 = np.nanpercentile(mat, 25, axis=0)
        p75 = np.nanpercentile(mat, 75, axis=0)
        sg = np.sign(mat)
        same = np.where(np.isfinite(mat), (sg == np.sign(med)[None, :]).astype(float), np.nan)
        hit = np.nanmean(same, axis=0)
    hit = np.where(med == 0, 0.5, hit)
    hit = np.where(n == 0, np.nan, hit)
    return ColumnStats(med, p25, p75, hit, n)


@dataclass
class ImpactStudy:
    """Everything the shrinkage / agent layers need for one (event type, as_of)."""

    event_type: str
    as_of: date
    horizons: tuple[int, ...]
    windows: list[EventWindow]               # usable events only
    returns: EventReturns                    # restricted to usable events
    dropped: dict[str, int]
    coverage: list[dict[str, Any]] = field(default_factory=list)
    match: MatchInfo = field(default_factory=MatchInfo)
    market: dict[int, dict[str, float | int] | None] = field(default_factory=dict)
    stock_stats: dict[int, ColumnStats] = field(default_factory=dict)
    sector_stats: dict[int, ColumnStats] = field(default_factory=dict)

    @property
    def n_events(self) -> int:
        return len(self.windows)


def run_impact_study(
    panel: PricePanel,
    catalogue: Sequence[Any],
    event_type: str,
    as_of: date,
    shock_date: date | None = None,
    shock_title: str | None = None,
    horizons: Sequence[int] = HORIZONS,
    shock_direction: str | None = None,
    shock_tags: Sequence[str] = (),
    shock_sectors: Sequence[str] = (),
) -> ImpactStudy:
    """Point-in-time study. ``panel`` must already be truncated to ``as_of``.

    ``shock_direction`` / ``shock_tags`` / ``shock_sectors`` narrow the analogues
    (see :func:`apply_matching`); by default matching is by type only.
    """
    horizons = tuple(int(h) for h in horizons)
    windows, dropped = select_events(
        panel.dates, catalogue, event_type, shock_date, shock_title, max(horizons)
    )
    windows, match = apply_matching(
        windows, event_type, shock_direction, shock_tags, shock_sectors
    )
    full = compute_event_returns(panel, windows, horizons)
    keep = np.where(full.usable)[0]
    dropped = {**dropped, "no_price_coverage": int(len(windows) - len(keep))}
    kept_windows = [windows[i] for i in keep]
    ret = EventReturns(
        kept_windows, horizons, full.bench[keep], full.stock_rel[keep],
        full.sector_rel[keep], full.n_stocks[keep], np.ones(len(keep), bool),
    )
    coverage = [
        {
            "event": w.label, "event_id": w.event_id, "n_stocks": int(ret.n_stocks[i]),
            "n_universe": len(panel.symbols),
            "nifty_pct": {str(h): round(float(ret.bench[i, hi]), 3) for hi, h in enumerate(horizons)},
        }
        for i, w in enumerate(kept_windows)
    ]
    study = ImpactStudy(
        _type_value(event_type), as_of, horizons, kept_windows, ret, dropped, coverage, match
    )
    for hi, h in enumerate(horizons):
        study.market[h] = summarise(ret.bench[:, hi]) if len(keep) else None
        study.stock_stats[h] = column_stats(ret.stock_rel[:, hi, :])
        study.sector_stats[h] = column_stats(ret.sector_rel[:, hi, :])
    return study
