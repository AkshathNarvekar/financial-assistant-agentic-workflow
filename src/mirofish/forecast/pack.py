"""The forecast pack: precomputed fans, paths, history, scheduled events and replays in a few small parquet files.

The deployed app has no price archive, so everything it shows is read from this pack (data/forecast/). Locally the same
records can be produced on demand for any stock (`fan_records`). Built by scripts/build_forecast_pack.py.

Files (keys look like ``index:NIFTY``, ``sector:Financial Services``, ``stock:HDFCBANK``):
  meta.json             as-of date, build time, model parameters, validation summary, replay hit rates
  subjects.parquet      one row per subject: name, sector, last close, beta, volatility, flags
  fans.parquet          per subject and session 1..horizon: cumulative-return quantiles, share of paths up, relative-to-Nifty quantiles
  paths.parquet         a few simulated paths per subject, for drawing "many scenarios"
  history.parquet       the last ~260 closes per subject
  events.parquet        scheduled situations in the horizon (date, session offset, volatility multiplier, match quality)
  calendar.parquet      the individual scheduled releases in the horizon (name, forecast, previous)
  replay_events.parquet / replay_fans.parquet / replay_history.parquet   the same fan built the day before a past event, with what happened next
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from mirofish.events import situations as sit
from mirofish.forecast import simulate as sm
from mirofish.forecast.engine import Fan, ForecastEngine

QCOLS = ["p05", "p25", "p50", "p75", "p95"]
SECTOR_MAX_SESSIONS = 21        # sector fans beyond this are too narrow (docs/validation_phase3.md, docs/sweep_phase4.md)
HISTORY_SESSIONS = 260
PATHS_KEPT = 25
REPLAY_PRE_SESSIONS = 60

FAMILY_LABEL = {
    "fed_rate": "Fed rate decision", "fomc_statement": "FOMC statement", "fomc_minutes": "FOMC minutes", "fomc_projections": "Fed projections",
    "fed_speech": "Fed speech", "cpi": "US CPI", "core_cpi": "US core CPI", "ppi": "US PPI", "core_ppi": "US core PPI", "pce": "US PCE",
    "core_pce": "US core PCE", "nfp": "US jobs report", "unemployment": "US unemployment", "gdp": "US GDP", "retail": "US retail sales",
    "core_retail": "US retail sales ex autos", "ism_mfg": "US ISM manufacturing", "ism_services": "US ISM services", "jolts": "US job openings",
    "adp": "US ADP jobs", "pmi_mfg": "US manufacturing PMI", "pmi_services": "US services PMI", "durable_goods": "US durable goods",
    "consumer_confidence": "US consumer confidence", "michigan": "US consumer sentiment", "jobless_initial": "US jobless claims",
    "crude_inventories": "US crude inventories", "rbi_rate": "RBI rate decision", "rbi_press": "RBI press conference", "in_cpi": "India CPI",
    "in_gdp": "India GDP", "in_budget": "India Budget", "in_election": "India election", "jackson_hole": "Jackson Hole",
    "shock_budget": "Budget", "shock_election": "Election", "shock_global_shock": "Global market shock", "shock_geopolitical": "Geopolitical event",
    "shock_regulatory": "Regulatory change", "shock_corporate_governance": "Governance event", "shock_short_seller_report": "Short-seller report",
    "shock_earnings_shock": "Earnings shock", "shock_other": "Market event", "personal_spending": "US personal spending",
    "personal_income": "US personal income", "new_home_sales": "US new home sales", "housing": "US housing data", "philly_fed": "Philly Fed index",
    "chicago_pmi": "Chicago PMI", "trade_balance": "US trade balance", "us_politics": "US political event",
}


TITLE_PRIORITY = ["fed_rate", "rbi_rate", "in_budget", "in_election", "fomc_statement", "cpi", "core_cpi", "nfp"]   # which of equal-weight releases leads a title


def family_label(family: str) -> str:
    return FAMILY_LABEL.get(family, family.replace("_", " ").capitalize())


def situation_title(families: str, max_parts: int = 2) -> str:
    """Short readable name of a situation: its heaviest releases, for example 'Fed rate decision + US CPI'."""
    fams = [f for f in families.split("|") if f]
    fams.sort(key=lambda f: (-sit.family_weight(f), TITLE_PRIORITY.index(f) if f in TITLE_PRIORITY else 99, f))
    names: list[str] = []
    for f in fams:
        lab = family_label(f)
        if lab not in names:
            names.append(lab)
        if len(names) >= max_parts:
            break
    extra = len(set(fams)) - len(names)
    return " + ".join(names) + (f" (+{extra} more)" if extra > 0 else "")


# ---------------------------------------------------------------------------
# subjects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Subject:
    key: str
    kind: str          # index | sector | stock
    symbol: str
    name: str
    sector: str = ""
    nifty50: bool = False


def choose_subjects(panel: Any, nifty50: Iterable[tuple[str, str]], n_liquid: int = 250) -> list[Subject]:
    """The index, every sector, the Nifty 50, and the most traded stocks up to `n_liquid` in all."""
    out = [Subject("index:NIFTY", "index", "NIFTY", "Nifty 50 index")]
    out += [Subject(f"sector:{s}", "sector", s, f"{s} (sector basket)") for s in panel.sectors]
    cols = panel.column_map()
    seen: set[str] = set()
    for sym, name in nifty50:
        sym = sym[:-3] if sym.upper().endswith(".NS") else sym
        if sym in cols and sym not in seen:
            m = panel.meta.get(sym)
            out.append(Subject(f"stock:{sym}", "stock", sym, (name or (m.name if m else sym)).strip(), m.sector if m else "", True))
            seen.add(sym)
    ranked = sorted(panel.symbols, key=lambda s: -(panel.meta[s].traded_value or 0.0))
    for sym in ranked:
        if len([s for s in out if s.kind == "stock"]) >= n_liquid:
            break
        if sym in seen:
            continue
        m = panel.meta[sym]
        out.append(Subject(f"stock:{sym}", "stock", sym, (m.name or sym).strip(), m.sector, False))
        seen.add(sym)
    return out


# ---------------------------------------------------------------------------
# records for one fan
# ---------------------------------------------------------------------------

def fan_records(key: str, fan: Fan, n_paths: int = PATHS_KEPT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fans rows, paths rows) for one fan; the relative columns are filled for stocks and sectors only."""
    r = fan.result
    h = r.horizon
    f = pd.DataFrame(r.quantiles, columns=QCOLS)
    f.insert(0, "session", np.arange(1, h + 1, dtype=np.int16))
    f.insert(0, "key", key)
    f["prob_up"], f["mean"] = r.prob_up, r.mean
    if r.relative is not None:
        for i, c in enumerate(QCOLS):
            f[f"rel_{c}"] = r.relative.quantiles[:, i]
        f["rel_prob_up"] = r.relative.prob_up
    else:
        for c in QCOLS + ["prob_up"]:
            f[f"rel_{c}"] = np.nan
    sp = np.asarray(r.sample_paths)[:n_paths]
    paths = pd.DataFrame({"key": key, "path": np.repeat(np.arange(len(sp), dtype=np.int16), h), "session": np.tile(np.arange(1, h + 1, dtype=np.int16), len(sp)),
                          "ret": sp.reshape(-1).astype(np.float32)})
    return f.astype({c: "float32" for c in f.columns if c not in ("key", "session")}), paths


def _series_for(engine: ForecastEngine, subject: Subject) -> pd.Series:
    from mirofish.forecast import panel as fpanel

    if subject.kind == "index":
        return engine.nifty
    if subject.kind == "sector":
        return fpanel.sector_close(engine.panel, subject.symbol)
    return fpanel.stock_close(engine.panel, subject.symbol)


def history_records(key: str, series: pd.Series, as_of: pd.Timestamp, n: int = HISTORY_SESSIONS) -> pd.DataFrame:
    s = series[series.index <= as_of].tail(n)
    return pd.DataFrame({"key": key, "date": pd.DatetimeIndex(s.index), "close": s.to_numpy(dtype=np.float32)})


def subject_row(subject: Subject, fan: Fan, series: pd.Series, as_of: pd.Timestamp, index_vol_ann: float = math.nan) -> dict[str, Any]:
    r = fan.result
    m = r.meta
    last = pd.Timestamp(r.last_date)
    beta = float(m.get("beta", 1.0)) if subject.kind != "index" else 1.0
    if subject.kind == "index":
        vol = float(m.get("sigma_today_ann", math.nan))
    else:      # market part (beta times the index's volatility) and the stock's or sector's own part, added as variances
        own = float(m.get("resid_vol_today_ann", math.nan))
        vol = math.sqrt((beta * index_vol_ann) ** 2 + own ** 2) if math.isfinite(index_vol_ann) and math.isfinite(own) else math.nan
    return {"key": subject.key, "kind": subject.kind, "symbol": subject.symbol, "name": subject.name, "sector": subject.sector,
            "nifty50": subject.nifty50, "last_close": float(r.last_close), "last_date": last, "stale_days": int((as_of - last).days),
            "beta": beta, "resid_vol_ann": float(m.get("resid_vol_ann", math.nan)), "vol_today_ann": vol,
            "max_session": SECTOR_MAX_SESSIONS if subject.kind == "sector" else r.horizon}


# ---------------------------------------------------------------------------
# scheduled events
# ---------------------------------------------------------------------------

def session_dates(engine: ForecastEngine, as_of: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """The dates of sessions 1..horizon after `as_of` (real NSE sessions where known, business days beyond the archive)."""
    cal, _ = sit._calendar(pd.DatetimeIndex(engine.nifty.index))
    p0 = int(cal.searchsorted(as_of, side="right")) - 1
    return cal[p0 + 1: p0 + 1 + horizon]


def events_frame(engine: ForecastEngine, as_of: pd.Timestamp, horizon: int) -> pd.DataFrame:
    found, _ = engine.events(as_of, horizon)
    dates = session_dates(engine, as_of, horizon)
    rows = [{"offset": off, "date": dates[off - 1], "families": v["families"], "title": situation_title(v["families"]), "mult": v["mult"],
             "weight_sum": float(sum(sit.family_weight(f) for f in v["families"].split("|"))), "neighbors": v.get("neighbors", 0),
             "effective_n": v.get("effective_n", math.nan), "weak": bool(v.get("weak", False))} for off, v in sorted(found.items())]
    return pd.DataFrame(rows, columns=["offset", "date", "families", "title", "mult", "weight_sum", "neighbors", "effective_n", "weak"])


def calendar_frame(events: pd.DataFrame, as_of: pd.Timestamp, last_date: pd.Timestamp) -> pd.DataFrame:
    """Individual three-star releases reacting after `as_of` up to `last_date`."""
    cols = ["reaction_date", "event_ist", "country", "event_name", "family", "forecast", "previous", "unit", "values_conflict", "impact_fmp"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols)
    e = events[events["star3"].astype(bool) & (events["family"] != "holiday")].copy()
    e["reaction_date"] = pd.to_datetime(e["india_reaction_date"])
    e = e[(e["reaction_date"] > as_of) & (e["reaction_date"] <= last_date)]
    e = e.sort_values(["reaction_date", "event_utc"])
    out = e[cols].reset_index(drop=True)
    out["event_ist"] = pd.to_datetime(out["event_ist"])
    return out


# ---------------------------------------------------------------------------
# replays
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReplayEvent:
    event_id: str
    title: str
    event_date: pd.Timestamp       # the session the event reacted on
    as_of: pd.Timestamp            # the close before it: the last data the fan may use
    families: str


def pick_replay_events(engine: ForecastEngine, max_events: int = 14, min_weight: float = 9.0, since: str = "2022-01-01", min_gap: int = 40,
                       min_after: int = 5, catalogue: Path | None = None, extra_catalogue: tuple[str, ...] = ()) -> list[ReplayEvent]:
    """Big past situations, newest first, at least `min_gap` sessions apart, plus a few named catalogue events."""
    df = engine.idx.df
    sessions = pd.DatetimeIndex(engine.nifty.index)
    last_ok = sessions[-1 - min_after]
    cand = df[(~df["future"]) & (df["weight_sum"] >= min_weight) & (df["date"] >= pd.Timestamp(since)) & (df["date"] <= last_ok) & df["regime_date"].notna()]
    chosen: list[ReplayEvent] = []
    used_pos: list[int] = []
    for _, r in cand.sort_values("date", ascending=False).iterrows():
        p = int(sessions.searchsorted(r["date"]))
        if any(abs(p - q) < min_gap for q in used_pos):
            continue
        used_pos.append(p)
        chosen.append(ReplayEvent(f"sit:{pd.Timestamp(r['date']).date()}", f"{situation_title(r['families'])}, {pd.Timestamp(r['date']).date():%d %b %Y}",
                                  pd.Timestamp(r["date"]), pd.Timestamp(r["regime_date"]), r["families"]))
        if len(chosen) >= max_events:
            break
    if catalogue is not None and Path(catalogue).exists() and extra_catalogue:
        import yaml

        raw = yaml.safe_load(Path(catalogue).read_text(encoding="utf-8")) or {}
        for ev in raw.get("events", []):
            if ev.get("id") not in extra_catalogue:
                continue
            d = pd.Timestamp(ev["event_date"])
            pos = int(sessions.searchsorted(d))
            if pos < len(sessions) and sessions[pos] == d and ev.get("after_close"):
                pos += 1                                   # an after-close event on a trading day reacts next session (not on a weekend date)
            if pos < 1 or pos > len(sessions) - 1 - min_after or sessions[pos] < pd.Timestamp(since):
                continue
            if any(abs(pos - int(sessions.searchsorted(e.event_date))) < min_gap for e in chosen):
                continue                                   # the same spacing rule as the situations, so no two replays overlap
            chosen.append(ReplayEvent(f"cat:{ev['id']}", f"{ev['title']}, {d:%d %b %Y}", sessions[pos], sessions[pos - 1],
                                      f"shock_{str(ev.get('event_type', 'other')).lower()}"))
    chosen.sort(key=lambda e: e.event_date, reverse=True)
    return chosen


def replay_one(engine: ForecastEngine, ev: ReplayEvent, subject: Subject, series: pd.Series, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]] | None:
    """(fan rows with realized return, history rows around the event, summary) or None if the subject lacks the history for that date."""
    key = subject.key
    try:
        fan = engine.fan(subject.kind, subject.symbol if subject.kind != "index" else None, horizon, as_of=ev.as_of)
    except (sm.InsufficientHistory, ValueError, KeyError):
        return None
    base = series[series.index <= ev.as_of]
    if base.empty or (ev.as_of - base.index[-1]).days > 7:
        return None
    p0 = float(base.iloc[-1])
    # Session k is the k-th NSE session after the close before the event, whatever the stock did: a suspended day is carried forward (up to 5), not skipped.
    sessions_after = pd.DatetimeIndex(engine.nifty.index[engine.nifty.index > ev.as_of][:horizon])
    grid = sessions_after.insert(0, base.index[-1])
    aligned = series.reindex(grid)
    aligned.iloc[0] = p0
    aligned = aligned.ffill(limit=5)
    after = aligned.iloc[1:]
    realized = np.full(horizon, np.nan)
    realized[: len(after)] = after.to_numpy(dtype=float) / p0 - 1.0
    f, _ = fan_records(key, fan, 0)
    f.insert(1, "event_id", ev.event_id)
    f["realized"] = realized.astype(np.float32)
    pre = series[series.index <= ev.as_of].tail(REPLAY_PRE_SESSIONS + 1)
    post = after.dropna()
    h = pd.concat([pre, post])
    hist = pd.DataFrame({"event_id": ev.event_id, "key": key, "date": pd.DatetimeIndex(h.index), "close": h.to_numpy(dtype=np.float32)})
    summ: dict[str, Any] = {"event_id": ev.event_id, "key": key, "kind": subject.kind}
    for s in (5, 21, 63):
        if s <= horizon and not math.isnan(realized[s - 1]):
            q = f.iloc[s - 1]
            y = float(realized[s - 1])
            summ[f"h{s}_in50"] = bool(q["p25"] <= y <= q["p75"])
            summ[f"h{s}_in90"] = bool(q["p05"] <= y <= q["p95"])
    return f, hist, summ


def replay_hit_rates(summaries: pd.DataFrame) -> dict[str, Any]:
    """Share of replayed outcomes inside the 25-75 and 5-95 bands, by subject kind and horizon."""
    out: dict[str, Any] = {}
    for kind, g in summaries.groupby("kind"):
        row = {}
        for s in (5, 21, 63):
            if f"h{s}_in50" in g.columns:
                v = g[f"h{s}_in50"].dropna()
                w = g[f"h{s}_in90"].dropna()
                if len(v) >= 10:
                    row[str(s)] = {"n": int(len(v)), "inside_50": round(float(v.astype(bool).mean()), 3), "inside_90": round(float(w.astype(bool).mean()), 3)}
                    if "event_id" in g.columns:
                        row[str(s)]["events"] = int(g.loc[v.index, "event_id"].nunique())      # replays of one event across subjects are not independent
        out[kind] = row
    return out


# ---------------------------------------------------------------------------
# build, save, load
# ---------------------------------------------------------------------------

def validation_summary(root: Path) -> dict[str, Any]:
    """The few numbers from the validation files the app's accuracy page shows."""
    out: dict[str, Any] = {}
    d = root / "data" / "events"
    for name, fn in (("phase3", "validation_phase3.json"), ("index", "calibration_index.json"), ("sweep", "sweep_phase4.json"), ("baselines", "baselines_index.json")):
        p = d / fn
        if p.exists():
            try:
                out[name] = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                pass
    slim: dict[str, Any] = {}
    p3 = out.get("phase3", {})
    if "event_effect" in p3:
        ee = p3["event_effect"]
        slim["event_effect"] = {"verdict": ee.get("verdict"), **{h: ee[h]["summary"]["periods"] for h in ("5", "21", "63") if h in ee},
                                "families_21": {k: v for k, v in ee.get("21", {}).get("families", {}).items() if k != "top"}}
    if "calibration" in p3:
        slim["calibration"] = p3["calibration"].get("by_horizon")
        slim["calibration_meta"] = {k: p3["calibration"].get(k) for k in ("n_dates", "n_stocks", "n_sectors")}
    idx = out.get("index", {}).get("periods", {}).get("all")
    if idx:
        slim["index_calibration"] = {h: {k: v for k, v in row.get("fan", {}).items()} | {"event_widening_gain": row.get("event_widening_gain")} for h, row in idx["horizons"].items()}
    if out.get("index"):
        slim["index_by_period"] = {("all dates" if k == "all" else k): {h: {"coverage_50": r["fan"]["coverage_50"], "coverage_90": r["fan"]["coverage_90"]}
                                                                         for h, r in per["horizons"].items() if "fan" in r}
                                   for k, per in out["index"]["periods"].items()}
    if idx:
        slim["index_n_dates"] = out["index"]["periods"]["all"].get("n_dates")
    bl = out.get("baselines")
    if bl:
        slim["baselines"] = {"periods": {k: {h: blk["fan_vs"] for h, blk in v.items()} for k, v in bl.items() if k not in ("params", "verdict_rule_fan_beats_in_both_periods")},
                             "verdict": bl.get("verdict_rule_fan_beats_in_both_periods")}
    sit_audit = d / "situations_audit.json"
    if sit_audit.exists():
        try:
            slim["event_day_ratio"] = json.loads(sit_audit.read_text(encoding="utf-8"))["diagnostic"]["event_day_effect"]["all"]["ratio"]
        except (ValueError, KeyError):
            pass
    sw = out.get("sweep", {})
    if sw:
        slim["sweep"] = {"index_adopt": sw.get("index", {}).get("selected", {}).get("adopt"), "members_adopt": sw.get("members", {}).get("selected", {}).get("adopt")}
    return slim


def build_pack(engine: ForecastEngine, subjects: list[Subject], horizon: int = 63, as_of: pd.Timestamp | None = None, events: pd.DataFrame | None = None,
               replay_events: list[ReplayEvent] | None = None, replay_subjects: list[Subject] | None = None, root: Path | None = None,
               progress: Any = None) -> dict[str, Any]:
    as_of = pd.Timestamp(as_of) if as_of is not None else engine.last_session
    fans, paths, hist, subj_rows = [], [], [], []
    series_cache: dict[str, pd.Series] = {}
    index_vol = math.nan
    for i, s in enumerate(subjects):
        try:
            series = _series_for(engine, s)
            fan = engine.fan(s.kind, s.symbol if s.kind != "index" else None, horizon, as_of=as_of)
        except (sm.InsufficientHistory, ValueError, KeyError) as exc:
            if progress:
                progress(f"skip {s.key}: {exc}")
            continue
        series_cache[s.key] = series
        f, p = fan_records(s.key, fan)
        fans.append(f), paths.append(p), hist.append(history_records(s.key, series, as_of))
        if s.kind == "index":
            index_vol = float(fan.result.meta.get("sigma_today_ann", math.nan))
        subj_rows.append(subject_row(s, fan, series, as_of, index_vol))
        if progress and (i + 1) % 50 == 0:
            progress(f"{i + 1}/{len(subjects)} subjects")
    ev = events_frame(engine, as_of, horizon)
    dates = session_dates(engine, as_of, horizon)
    cal = calendar_frame(events if events is not None else pd.DataFrame(), as_of, pd.Timestamp(dates[-1]))
    pack: dict[str, Any] = {
        "subjects": pd.DataFrame(subj_rows), "fans": pd.concat(fans, ignore_index=True), "paths": pd.concat(paths, ignore_index=True),
        "history": pd.concat(hist, ignore_index=True), "events": ev, "calendar": cal,
        "session_dates": pd.DataFrame({"session": np.arange(1, len(dates) + 1, dtype=np.int16), "date": dates}),
    }
    replays: list[pd.DataFrame] = []
    rhist: list[pd.DataFrame] = []
    summ: list[dict] = []
    if replay_events:
        for ev_ in replay_events:
            for s in replay_subjects or []:
                series = series_cache.get(s.key)
                if series is None:
                    continue
                res = replay_one(engine, ev_, s, series, horizon)
                if res is None:
                    continue
                replays.append(res[0]), rhist.append(res[1]), summ.append(res[2])
            if progress:
                progress(f"replayed {ev_.title}")
    try:
        from mirofish.forecast import overnight, reactions

        pack.update(reactions.context_tables(engine, events, cal, as_of, horizon, overnight.load_global(), progress))
    except Exception as exc:    # the descriptive tables are optional; the forecast does not depend on them
        if progress:
            progress(f"context tables skipped: {exc}")
    from mirofish.forecast import overnight, scenario

    pack["nifty_state"] = scenario.nifty_state(engine.nifty, as_of)
    pack["member_state"] = scenario.member_state({k: v for k, v in series_cache.items() if not k.startswith("index:")}, as_of)
    pack["overnight_shift"] = float(overnight.describe(engine.nifty, engine.spx, as_of)["shift"]) if engine.spx is not None else 0.0
    pack["replay_events"] = pd.DataFrame([{"event_id": e.event_id, "title": e.title, "event_date": e.event_date, "as_of": e.as_of, "families": e.families}
                                          for e in (replay_events or [])])
    pack["replay_fans"] = pd.concat(replays, ignore_index=True) if replays else pd.DataFrame()
    pack["replay_history"] = pd.concat(rhist, ignore_index=True) if rhist else pd.DataFrame()
    summaries = pd.DataFrame(summ)
    pack["replay_summary"] = summaries
    try:      # open, high and low for drawing candlesticks; the forecast itself uses closes only
        from mirofish.forecast import ohlc

        ohlc.add_to_pack(pack, ohlc.price_dirs())
    except Exception as exc:  # noqa: BLE001 - without them the app draws lines
        if progress:
            progress(f"candlestick columns skipped: {exc}")
    pack["meta"] = {
        "as_of": str(as_of.date()), "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "horizon": horizon,
        "sector_max_session": SECTOR_MAX_SESSIONS, "ordinary_day_factor": engine.base.ordinary_multiplier(as_of),
        "overnight_shift": pack["overnight_shift"],
        "params": {k: v for k, v in engine.params.__dict__.items() if k not in ("keep_paths", "seed")},
        "n_subjects": int(len(pack["subjects"])), "n_events": int(len(ev)),
        "replay_hit_rates": replay_hit_rates(summaries) if len(summaries) else {},
        "validation": validation_summary(root) if root else {},
        "sources": ["FMP economic calendar (event times, forecasts, previous values)", "NSE price history (local archive, to the as-of date)",
                    "Hand-kept list of upcoming events (investing.com, 13 Nov 2026)"],
    }
    return pack


PACK_TABLES = ("subjects", "fans", "paths", "history", "events", "calendar", "session_dates", "replay_events", "replay_fans", "replay_history", "replay_summary",
               "regime", "event_effects", "reactions", "sector_reactions", "neighbors", "nifty_state", "member_state")


def save_pack(pack: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Write the pack. A table that is empty this time is removed from disk, so a rebuild without replays never leaves the old replays
    beside the new data. The meta file is written last."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in PACK_TABLES:
        df = pack.get(name)
        p = out_dir / f"{name}.parquet"
        if isinstance(df, pd.DataFrame) and len(df):
            df.to_parquet(p, index=False, compression="zstd")
            paths[name] = p
        else:
            p.unlink(missing_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(pack["meta"], indent=2, default=str), encoding="utf-8")
    paths["meta"] = out_dir / "meta.json"
    return paths


def load_pack(path: Path | None = None) -> dict[str, Any] | None:
    """The pack from data/forecast (or `path`), or None when it has not been built."""
    root = Path(path) if path is not None else Path(__file__).resolve().parents[3] / "data" / "forecast"
    meta = root / "meta.json"
    if not meta.exists():
        return None
    pack: dict[str, Any] = {"meta": json.loads(meta.read_text(encoding="utf-8"))}
    for name in PACK_TABLES:
        p = root / f"{name}.parquet"
        pack[name] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    return pack
