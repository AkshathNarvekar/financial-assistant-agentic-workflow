"""With and without scheduled events: the Nifty fan re-run with chosen event days switched on or off.

Only the Nifty 50 index is re-run (a few milliseconds per scenario). The pack stores a slice of Nifty closes (`nifty_state`) and the
first-session overnight shift, so the app can do this without the full price archive. Every scenario uses the same quiet-day level
(the pack's ordinary-day factor); "no events" is every day treated as an ordinary day, and "all events" reproduces the pack fan.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from mirofish.forecast import simulate as sm

STATE_SESSIONS = 1500           # closes kept: enough for the long-run window, the shocks and the volatility warm-up


def nifty_state(nifty: pd.Series, as_of: Any, n: int = STATE_SESSIONS) -> pd.DataFrame:
    """The last `n` closes up to `as_of`, as a small table for the pack."""
    s = nifty[nifty.index <= pd.Timestamp(as_of)].astype(float).tail(n)
    return pd.DataFrame({"date": pd.DatetimeIndex(s.index), "close": s.to_numpy(dtype="float64")})


MEMBER_SESSIONS = 1300          # closes kept per stock or sector: covers the beta window and the long-run residual window


def member_state(series: dict[str, pd.Series], as_of: Any, n: int = MEMBER_SESSIONS) -> pd.DataFrame:
    """The last `n` closes of every stock and sector up to `as_of`, one table (key, date, close)."""
    parts = []
    for key, s in series.items():
        s = s[s.index <= pd.Timestamp(as_of)].dropna().astype(float).tail(n)
        if len(s):
            parts.append(pd.DataFrame({"key": key, "date": pd.DatetimeIndex(s.index), "close": s.to_numpy(dtype="float64")}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"key": [], "date": pd.DatetimeIndex([]), "close": []})


def _params(meta_params: dict[str, Any] | None, n_paths: int) -> sm.SimParams:
    fields = set(sm.SimParams.__dataclass_fields__)
    kw = {k: v for k, v in (meta_params or {}).items() if k in fields and k not in ("keep_paths", "seed", "n_paths")}
    return replace(sm.SimParams(**kw), n_paths=n_paths, keep_paths=0)


def _horizon(meta: dict[str, Any], horizon: int) -> int:
    """Simulate to at least the pack's own horizon and slice afterwards, so the random draws have the same shape as the pack's and the numbers agree with it."""
    return max(int(horizon), int(meta.get("horizon", horizon)))


def _table(res: "sm.SimResult", keep: list | None, horizon: int | None = None) -> pd.DataFrame:
    """The quantile table, or (when `keep` is a list) also hand the result back through it so a caller can read the paths."""
    if keep is not None:
        keep.append(res)
    out = res.frame()[["p05", "p25", "p50", "p75", "p95"]].reset_index()
    return out if horizon is None else out[out["session"] <= horizon].reset_index(drop=True)


def run(state: pd.DataFrame, as_of: Any, horizon: int, events: pd.DataFrame, picked: Iterable[Any] | None, meta: dict[str, Any], n_paths: int | None = None,
        keep: list | None = None) -> pd.DataFrame:
    """Quantiles (session x p05..p95) of the Nifty's cumulative return with only the event days in `picked` switched on.
    `events` is the pack's events table (offset, date, mult); `picked` are event dates (None means all)."""
    close = pd.Series(state["close"].to_numpy(), index=pd.DatetimeIndex(state["date"]))
    chosen = None if picked is None else {pd.Timestamp(d).normalize() for d in picked}
    H = _horizon(meta, horizon)
    mult = {}
    for _, r in events.iterrows():
        if 1 <= int(r["offset"]) <= H and (chosen is None or pd.Timestamp(r["date"]).normalize() in chosen):
            mult[int(r["offset"])] = float(r["mult"])
    params = _params(meta.get("params"), n_paths or int(meta.get("params", {}).get("n_paths", 1000)))
    res = sm.simulate_index(close, as_of, H, params, mult, float(meta.get("ordinary_day_factor", 1.0)), float(meta.get("overnight_shift", 0.0)))
    return _table(res, keep, horizon)


def run_member(state: pd.DataFrame, members: pd.DataFrame, key: str, as_of: Any, horizon: int, events: pd.DataFrame, picked: Iterable[Any] | None,
               meta: dict[str, Any], n_paths: int | None = None, keep: list | None = None) -> pd.DataFrame:
    """Like `run`, for one stock or sector: the index is re-run with the chosen event days, and the member follows it (beta times the
    index plus its own residual), so the member inherits the event widening through the index. `members` is the pack's member_state."""
    close = pd.Series(state["close"].to_numpy(), index=pd.DatetimeIndex(state["date"]))
    g = members[members["key"] == key]
    mclose = pd.Series(g["close"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(g["date"]), name=key)
    chosen = None if picked is None else {pd.Timestamp(d).normalize() for d in picked}
    H = _horizon(meta, horizon)
    mult = {int(r["offset"]): float(r["mult"]) for _, r in events.iterrows()
            if 1 <= int(r["offset"]) <= H and (chosen is None or pd.Timestamp(r["date"]).normalize() in chosen)}
    params = _params(meta.get("params"), n_paths or int(meta.get("params", {}).get("n_paths", 1000)))
    market = sm.simulate_index(close, as_of, H, params, mult, float(meta.get("ordinary_day_factor", 1.0)), float(meta.get("overnight_shift", 0.0)))
    res = sm.simulate_member(market, mclose, close, as_of, params, 0.0, key=key)
    return _table(res, keep, horizon)


def runner(members: pd.DataFrame | None, key: str | None):
    """The run function for the subject: the index itself, or a stock or sector from `members`."""
    if members is None or key is None or str(key).startswith("index:"):
        return lambda state, as_of, horizon, events, picked, meta, keep=None: run(state, as_of, horizon, events, picked, meta, None, keep)
    return lambda state, as_of, horizon, events, picked, meta, keep=None: run_member(state, members, key, as_of, horizon, events, picked, meta, None, keep)


def compare(state: pd.DataFrame, as_of: Any, horizon: int, events: pd.DataFrame, picked: Iterable[Any], meta: dict[str, Any],
            members: pd.DataFrame | None = None, key: str | None = None) -> dict[str, pd.DataFrame]:
    """Three scenarios on the same draws: no events, the picked events, all events. For a stock or sector pass `members` and `key`."""
    f = runner(members, key)
    return {"none": f(state, as_of, horizon, events, [], meta), "picked": f(state, as_of, horizon, events, list(picked), meta),
            "all": f(state, as_of, horizon, events, None, meta)}


def prob_beyond(res: "sm.SimResult", session: int, change: float, above: bool = True) -> float:
    """Share of simulated paths whose cumulative return at `session` is above (or below) `change` (0.02 = two percent from the last close)."""
    cum = np.expm1(np.cumsum(res.logr[:, :session].astype(float), axis=1)[:, -1])
    return float((cum > change).mean() if above else (cum < change).mean())


def width(q: pd.DataFrame, session: int, lo: str = "p05", hi: str = "p95") -> float:
    """Spread between two quantiles at a session, in return points (0.01 = one percentage point)."""
    r = q[q["session"] == session].iloc[0]
    return float(r[hi] - r[lo])


def widening(base: pd.DataFrame, other: pd.DataFrame, session: int) -> float:
    """How much wider the nine-in-ten range is than the baseline at a session (0.10 = ten percent wider)."""
    b = width(base, session)
    return float(width(other, session) / b - 1.0) if b > 0 else float("nan")


def event_effects(state: pd.DataFrame, as_of: Any, horizon: int, events: pd.DataFrame, meta: dict[str, Any],
                  members: pd.DataFrame | None = None, key: str | None = None) -> pd.DataFrame:
    """Per event day: the widening of the nine-in-ten range at the horizon when that day alone is switched on, versus no events."""
    f = runner(members, key)
    base = f(state, as_of, horizon, events, [], meta)
    rows = []
    for _, r in events.iterrows():
        if int(r["offset"]) > horizon:
            continue
        q = f(state, as_of, horizon, events, [r["date"]], meta)
        rows.append({"date": pd.Timestamp(r["date"]), "title": r["title"], "mult": float(r["mult"]), "widening": widening(base, q, horizon)})
    return pd.DataFrame(rows)


def origins(state: pd.DataFrame, min_history: int = 750, min_after: int = 1) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last dates usable as a forecast origin: enough history before, at least `min_after` sessions after."""
    d = pd.DatetimeIndex(state["date"])
    return d[min_history], d[len(d) - 1 - min_after]


def backtest(state: pd.DataFrame, origin: Any, horizon: int, meta: dict[str, Any], n_paths: int | None = None, members: pd.DataFrame | None = None,
             key: str | None = None, event_mult: dict[int, float] | None = None) -> dict[str, Any]:
    """The range as it would have looked at the close of `origin` (only closes up to then are used), beside what happened next.
    For a stock or sector pass `members` (the pack's member_state) and `key`. `event_mult` maps a session offset from the origin to a volatility
    multiplier (a chosen event); with none, every day is an ordinary day at factor 1.0 because the pack holds no event record for past dates.
    No overnight shift is applied. Returns the quantile table, the origin, its close and what happened next as returns."""
    close = pd.Series(state["close"].to_numpy(), index=pd.DatetimeIndex(state["date"]))
    o = close.index[close.index <= pd.Timestamp(origin)][-1]
    params = _params(meta.get("params"), n_paths or int(meta.get("params", {}).get("n_paths", 1000)))
    H = _horizon(meta, horizon)
    mult = {int(k): float(v) for k, v in (event_mult or {}).items() if 1 <= int(k) <= horizon}
    market = sm.simulate_index(close, o, H, params, mult, 1.0, 0.0)
    if members is None or key is None or str(key).startswith("index:"):
        res, path = market, close
    else:
        g = members[members["key"] == key]
        path = pd.Series(g["close"].to_numpy(dtype="float64"), index=pd.DatetimeIndex(g["date"]), name=key)
        res = sm.simulate_member(market, path, close, o, params, 0.0, key=key)
    q = _table(res, None, horizon)
    base = float(path[path.index <= o].iloc[-1])
    after = path[path.index > o].iloc[:horizon]
    real = pd.DataFrame({"session": range(1, len(after) + 1), "date": after.index, "close": after.to_numpy(), "ret": after.to_numpy() / base - 1.0})
    return {"origin": o, "last_close": base, "quantiles": q, "realized": real, "beta": float(res.meta.get("beta", 1.0)) if path is not close else 1.0}


def where_it_fell(q: pd.DataFrame, session: int, ret: float) -> str:
    """Plain label for where a realised return sat in the range at that session."""
    r = q[q["session"] == session].iloc[0]
    if ret < r["p05"]:
        return "below the nine-in-ten range"
    if ret > r["p95"]:
        return "above the nine-in-ten range"
    if ret < r["p25"] or ret > r["p75"]:
        return "inside the nine-in-ten range but outside the middle half"
    return "inside the middle half"


def summary_numbers(q: pd.DataFrame, session: int) -> dict[str, float]:
    r = q[q["session"] == session].iloc[0]
    return {k: float(r[k]) for k in ("p05", "p25", "p50", "p75", "p95")} | {"width90": float(r["p95"] - r["p05"]), "width50": float(r["p75"] - r["p25"])}
