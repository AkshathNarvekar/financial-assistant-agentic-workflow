"""Point-in-time (PIT) helpers shared by every Layer 1 provider and agent.

The rule these helpers enforce: **a run with ``as_of = D`` may only see
information that was knowable on D.** Concretely:

  * dated series / events / articles are cut at ``date <= as_of``;
  * headline values are derived from the *filtered* data, never from whatever
    the provider happened to return last;
  * sources that can only serve a live snapshot (RSS feeds, the NSE website's
    index snapshot) are refused for an ``as_of`` older than a small window from
    today, instead of silently stamping today's data on a past date.

Nothing here touches the network.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Iterable, TypeVar

from mirofish.contracts.macro import MacroPoint, MacroSeries
from mirofish.contracts.market import SymbolSeries
from mirofish.contracts.news import NewsArticle

#: An `as_of` at most this many days before today still counts as "live".
DEFAULT_LIVE_WINDOW_DAYS = 3

#: Published-after-period lags (days). A CPI print dated April is released in
#: mid-May; treating it as known on 1 April would be lookahead. Applied only to
#: real (non-synthetic) macro series.
DEFAULT_RELEASE_LAG_DAYS: dict[str, int] = {"cpi_yoy": 45, "gdp_yoy": 90}

#: EPS surprise robustness defaults (see `robust_eps_surprise_pct`).
EPS_MIN_ABS_ESTIMATE = 0.05
EPS_SURPRISE_CAP_PCT = 100.0

T = TypeVar("T")


def today() -> date:
    """Indirection so tests can pin 'today' without patching `datetime`."""
    return date.today()


def live_window_days(config: Any = None, params: dict[str, Any] | None = None) -> int:
    """Window in days: agent params > `run.pit_live_window_days` > default (3)."""
    if params and params.get("live_window_days") is not None:
        return int(params["live_window_days"])
    if config is not None:
        try:
            value = config.get("run.pit_live_window_days", None)
        except Exception:  # noqa: BLE001
            value = None
        if value is not None:
            return int(value)
    return DEFAULT_LIVE_WINDOW_DAYS


def is_live_as_of(
    as_of: date, window_days: int = DEFAULT_LIVE_WINDOW_DAYS, now: date | None = None
) -> bool:
    """True when `as_of` is close enough to today that a live snapshot is valid.

    A future `as_of` is never live: a live snapshot cannot describe a date that has
    not happened, and treating it as live would stamp today's data on a later date.
    """
    delta = ((now or today()) - as_of).days
    return 0 <= delta <= window_days


class FutureAsOfError(ValueError):
    """`as_of` is later than today: there is no information to be point-in-time about."""


def assert_not_future(as_of: date, now: date | None = None) -> date:
    """Return `as_of`, or raise FutureAsOfError (a ValueError) if it is after today.

    Called at the RunContext / orchestrator entry. Offline demos that use today's
    date stay valid; only strictly later dates are rejected.
    """
    ref = now or today()
    if as_of > ref:
        raise FutureAsOfError(
            f"as_of={as_of} is after today ({ref}); a point-in-time run cannot be dated "
            f"in the future. Use today's date or an earlier one."
        )
    return as_of


def live_only_reason(source: str, as_of: date, window_days: int, now: date | None = None) -> str:
    return (
        f"{source} is a live-snapshot source with no history; as_of={as_of} is "
        f"{((now or today()) - as_of).days} days before today (window {window_days}d), "
        f"so it is not used. Reported as missing rather than substituting live data."
    )


# -- series / bars -----------------------------------------------------------
def filter_points(
    points: Iterable[MacroPoint], as_of: date, lag_days: int = 0
) -> list[MacroPoint]:
    """Points knowable at `as_of`: `d + lag_days <= as_of`, sorted ascending."""
    lag = timedelta(days=max(lag_days, 0))
    return sorted((p for p in points if p.d + lag <= as_of), key=lambda p: p.d)


def filter_series(series: MacroSeries, as_of: date, lag_days: int = 0) -> MacroSeries:
    """Copy of `series` with only points knowable at `as_of`."""
    return series.model_copy(
        update={"points": filter_points(series.points, as_of, lag_days)}
    )


def clip_symbol_series(series: SymbolSeries, as_of: date) -> SymbolSeries:
    """Drop bars dated after `as_of` (defence in depth over provider filters)."""
    if not series.bars or series.bars[-1].d <= as_of:
        return series
    return SymbolSeries(
        symbol=series.symbol, bars=[b for b in series.bars if b.d <= as_of]
    )


def filter_dated_rows(
    rows: Iterable[dict[str, Any]],
    as_of: date,
    keys: tuple[str, ...] = ("date",),
    lag_days: int = 0,
) -> list[dict[str, Any]]:
    """Filter vendor rows (dicts) on the first parseable date among `keys`."""
    lag = timedelta(days=lag_days)
    out: list[dict[str, Any]] = []
    for row in rows:
        d = None
        for key in keys:
            raw = row.get(key)
            if raw:
                try:
                    d = datetime.strptime(str(raw)[:10], "%Y-%m-%d").date()
                    break
                except ValueError:
                    continue
        # A row we cannot date cannot be proven point-in-time: drop it.
        if d is not None and d + lag <= as_of:
            out.append(row)
    return out


# -- news --------------------------------------------------------------------
def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def filter_articles(
    articles: Iterable[NewsArticle],
    as_of: date,
    lookback_hours: int = 72,
    now: date | None = None,
) -> list[NewsArticle]:
    """Articles published within `lookback_hours` before the end of `as_of`.

    Articles dated after `as_of` are dropped. Undated articles cannot be shown
    to predate `as_of`, so they are kept only when `as_of` is today (or later).
    """
    end = datetime.combine(as_of + timedelta(days=1), time.min, tzinfo=timezone.utc)
    start = end - timedelta(hours=lookback_hours)
    keep_undated = as_of >= (now or today())
    out: list[NewsArticle] = []
    for a in articles:
        if a.published_at is None:
            if keep_undated:
                out.append(a)
            continue
        ts = _as_utc(a.published_at)
        if start <= ts < end:
            out.append(a)
    return out


# -- EPS surprise ------------------------------------------------------------
def robust_eps_surprise_pct(
    actual: float | None,
    estimate: float | None,
    min_abs_estimate: float = EPS_MIN_ABS_ESTIMATE,
    cap_pct: float = EPS_SURPRISE_CAP_PCT,
) -> float | None:
    """EPS surprise in percent: ``(actual - estimate) / |estimate| * 100``.

    The naive ratio explodes when the estimate is near zero (estimate 0.01,
    actual -1.0 gives -10,100%) and a few such rows dominate any mean. So:

      * returns None (skipped) when either input is missing/NaN or
        ``|estimate| < min_abs_estimate`` (the base is meaningless);
      * the result is clipped to ``[-cap_pct, +cap_pct]`` so one pathological
        print cannot swamp an aggregate.

    Sign handling: dividing by ``|estimate|`` keeps the sign meaning "above /
    below expectation" even when the estimate is a loss.
    """
    if actual is None or estimate is None:
        return None
    if actual != actual or estimate != estimate:   # NaN
        return None
    if abs(estimate) < min_abs_estimate:
        return None
    raw = (actual - estimate) / abs(estimate) * 100.0
    return max(-cap_pct, min(cap_pct, raw))
