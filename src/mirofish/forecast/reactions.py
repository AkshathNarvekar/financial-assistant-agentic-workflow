"""Descriptive tables for the Today and Event pages: market regime, past reactions to a release, sector reactions, and the closest past situations.

Everything here describes what happened; none of it is a forecast. Direction after events was not predictable in the tests (docs/validation_phase3.md), and
the pages say so wherever these tables appear.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from mirofish.events import situations as sit
from mirofish.forecast import families_meta as fm, overnight, panel as fpanel
from mirofish.forecast.engine import ForecastEngine

CALM, STRESSED = 0.33, 0.80          # percentile of the Nifty's 63-day volatility over five years below / above which the market is called calm / stressed


def regime_row(engine: ForecastEngine, as_of: pd.Timestamp, glob: pd.DataFrame | None = None) -> dict[str, Any]:
    """The Nifty's state at the close of `as_of`: volatility and its five-year percentile, 21-day return, distance from the 200-day average, a plain label,
    and (when the file exists) the India VIX and the previous US session."""
    close = engine.nifty[engine.nifty.index <= as_of].astype(float)
    logret = np.log(close).diff()
    vol = (logret.rolling(63, min_periods=40).std() * math.sqrt(252)).dropna()
    hist = vol.iloc[-1260:]
    pct = float((hist <= hist.iloc[-1]).mean()) if len(hist) > 100 else math.nan
    label = "Unknown" if math.isnan(pct) else "Calm" if pct < CALM else "Stressed" if pct > STRESSED else "Normal"
    out: dict[str, Any] = {"as_of": as_of, "vol_ann": float(vol.iloc[-1]), "vol_percentile": pct, "label": label,
                           "ret21": float(close.iloc[-1] / close.iloc[-22] - 1.0) if len(close) > 22 else math.nan,
                           "dist200": float(close.iloc[-1] / close.iloc[-200:].mean() - 1.0) if len(close) >= 200 else math.nan,
                           "drawdown_126": float(close.iloc[-1] / close.iloc[-126:].max() - 1.0) if len(close) >= 126 else math.nan}
    if glob is not None and len(glob):
        for sym, key in (("^INDIAVIX", "india_vix"), ("^VIX", "us_vix")):
            s = glob[glob["symbol"] == sym].set_index("date")["close"].sort_index()
            s = s[s.index <= as_of + pd.Timedelta(days=1)]
            if len(s):
                out[key], out[key + "_date"] = float(s.iloc[-1]), s.index[-1]
        spx = overnight.series_of(glob)
        if spx is not None:
            cue = overnight.describe(engine.nifty, spx, as_of)
            out["us_session_return"] = cue.get("spx_return", math.nan)
            out["us_session_date"] = pd.Timestamp(cue["spx_date"]) if cue.get("available") else pd.NaT
            out["overnight_shift"] = cue.get("shift", 0.0)
    return out


def past_reactions(events: pd.DataFrame, situations: pd.DataFrame, families: list[str], n: int = 12) -> pd.DataFrame:
    """The last `n` releases of each family with what the Nifty did on the reacting session and over the next 5: date, actual, forecast, surprise direction, moves."""
    cols = ["family", "date", "event_name", "actual", "forecast", "surprise_dir", "nifty_ret_1", "nifty_ret_5"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols)
    sits = situations[~situations["future"].astype(bool)].set_index(pd.to_datetime(situations[~situations["future"].astype(bool)]["date"]))
    e = events[events["star3"].astype(bool) & events["released"].astype(bool) & events["family"].isin(families) & events["variant"].fillna("").eq("")].copy()
    e["date"] = pd.to_datetime(e["india_reaction_date"])
    e = e[e["date"].isin(sits.index)]
    out = []
    for fam, g in e.groupby("family"):
        g = g.sort_values("event_utc").drop_duplicates(["date"], keep="last").tail(n)
        for _, r in g.iterrows():
            s = sits.loc[r["date"]]
            out.append({"family": fam, "date": r["date"], "event_name": r["event_name"], "actual": r["actual"], "forecast": r["forecast"],
                        "surprise_dir": r.get("surprise_dir") or "", "nifty_ret_1": float(s["ret_1"]), "nifty_ret_5": float(s["ret_5"])})
    return pd.DataFrame(out, columns=cols)


def sector_reactions(engine: ForecastEngine, families: list[str], min_n: int = 15) -> pd.DataFrame:
    """For each family and sector basket: the median move relative to the Nifty on the reacting session and over the next 5, over all past reactions.
    Descriptive; the tests found no tilt that predicts the next one."""
    cols = ["family", "sector", "n", "median_rel_1", "q25_rel_1", "q75_rel_1", "share_up_1", "median_rel_5", "q25_rel_5", "q75_rel_5", "share_up_5"]
    panel = engine.panel
    nifty = engine.nifty
    dates = pd.DatetimeIndex(nifty.index)
    sectors = {}
    for sec in panel.sectors:
        try:
            sectors[sec] = fpanel.sector_close(panel, sec)
        except ValueError:
            continue
    past = engine.situations[~engine.situations["future"].astype(bool)]
    rows = []
    for fam in families:
        days = pd.DatetimeIndex(pd.to_datetime(past[past["families"].str.contains(rf"(?:^|\|){fam}(?:\||$)", regex=True)]["date"]))
        for sec, s in sectors.items():
            base1, base5 = _baseline(s, nifty)
            rel1, rel5 = [], []
            for d in days:
                i = dates.searchsorted(d)
                if i < 1 or i + 4 >= len(dates) or dates[i] != d:
                    continue
                p0, d1, d5 = dates[i - 1], dates[i], dates[i + 4]
                if p0 not in s.index or d1 not in s.index:
                    continue
                n1 = nifty[d1] / nifty[p0] - 1.0
                rel1.append(s[d1] / s[p0] - 1.0 - n1 - base1)
                if d5 in s.index:
                    rel5.append(s[d5] / s[p0] - 1.0 - (nifty[d5] / nifty[p0] - 1.0) - base5)
            if len(rel1) >= min_n:
                a, b = np.array(rel1), np.array(rel5) if rel5 else np.array([math.nan])
                q = lambda x, p: float(np.nanquantile(x, p))  # noqa: E731
                rows.append({"family": fam, "sector": sec, "n": int(len(a)), "median_rel_1": q(a, 0.5), "q25_rel_1": q(a, 0.25), "q75_rel_1": q(a, 0.75),
                             "share_up_1": float((a > 0).mean()), "median_rel_5": q(b, 0.5), "q25_rel_5": q(b, 0.25), "q75_rel_5": q(b, 0.75),
                             "share_up_5": float((b > 0).mean()) if len(b) and not np.isnan(b).all() else math.nan})
    return pd.DataFrame(rows, columns=cols)


def _baseline(sector: pd.Series, nifty: pd.Series) -> tuple[float, float]:
    """The sector's usual move relative to the Nifty over 1 and 5 sessions on any day, so a tilt is measured against its own normal (an equal-weight basket
    drifts away from the cap-weighted index even with no news)."""
    j = pd.concat([sector, nifty], axis=1, keys=["s", "n"]).dropna()
    r1 = (j["s"].pct_change() - j["n"].pct_change()).dropna()
    r5 = (j["s"].pct_change(5) - j["n"].pct_change(5)).dropna()
    return float(r1.median()), float(r5.median())


def neighbor_table(engine: ForecastEngine, as_of: pd.Timestamp, horizon: int = 63, k: int = 5) -> pd.DataFrame:
    """For each upcoming situation: its `k` closest finished past situations (similarity, title, the Nifty's move on the day and over the next 5 and 21)."""
    cols = ["situation_date", "rank", "past_date", "similarity", "title", "families", "nifty_ret_1", "nifty_ret_5", "nifty_ret_21", "weak"]
    idx = engine.idx
    found, _ = engine.events(as_of, horizon)
    cal_dates = {off: d for off, d in zip(found, _session_dates(engine, as_of, horizon, list(found)))}
    rows = []
    for off, v in found.items():
        weights = {f: sit.family_weight(f) for f in v["families"].split("|") if f}
        nb = idx.query(weights, engine.regime_at(as_of), as_of, 1, params=sit.SimilarityParams(k=k))
        for r, (_, n) in enumerate(nb.table.iterrows(), start=1):
            rows.append({"situation_date": cal_dates[off], "rank": r, "past_date": n["date"], "similarity": float(n["similarity"]), "title": _title(n["families"]),
                         "families": n["families"], "nifty_ret_1": float(n["ret_1"]), "nifty_ret_5": float(n["ret_5"]), "nifty_ret_21": float(n["ret_21"]),
                         "weak": bool(nb.weak)})
    return pd.DataFrame(rows, columns=cols)


def _title(families: str) -> str:
    from mirofish.forecast import pack as fp

    return fp.situation_title(families, 2)


def _session_dates(engine: ForecastEngine, as_of: pd.Timestamp, horizon: int, offsets: list[int]) -> list[pd.Timestamp]:
    cal, _ = sit._calendar(pd.DatetimeIndex(engine.nifty.index))
    p0 = int(cal.searchsorted(as_of, side="right")) - 1
    return [cal[p0 + o] for o in offsets]


def context_tables(engine: ForecastEngine, events: pd.DataFrame | None, calendar: pd.DataFrame, as_of: pd.Timestamp, horizon: int, glob: pd.DataFrame | None = None,
                   progress: Any = None) -> dict[str, pd.DataFrame]:
    """All descriptive tables the pages need, for the families that appear in the upcoming calendar."""
    from mirofish.events import effects

    say = progress or (lambda *_: None)
    fams = sorted(set(calendar["family"]) if calendar is not None and len(calendar) else set())
    out: dict[str, pd.DataFrame] = {}
    out["regime"] = pd.DataFrame([regime_row(engine, as_of, glob)])
    say("regime")
    out["event_effects"] = effects.family_effects(engine.situations, engine.nifty)
    say("event effects")
    out["reactions"] = past_reactions(events if events is not None else pd.DataFrame(), engine.situations, fams)
    say("past reactions")
    out["sector_reactions"] = sector_reactions(engine, fams)
    say("sector reactions")
    out["neighbors"] = neighbor_table(engine, as_of, horizon)
    say("neighbours")
    return out


def india_first_order(calendar: pd.DataFrame) -> pd.DataFrame:
    """The calendar sorted by date, with Indian releases ahead of US ones on the same day."""
    if calendar is None or calendar.empty:
        return calendar
    c = calendar.copy()
    c["_india"] = [0 if fm.info(f)["is_india"] else 1 for f in c["family"]]
    return c.sort_values(["reaction_date", "_india", "event_ist"]).drop(columns="_india").reset_index(drop=True)
