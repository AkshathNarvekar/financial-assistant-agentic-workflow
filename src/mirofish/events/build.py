"""The events dataset: one table of dated macro events with actual / forecast / previous and derived fields.

Built from the FMP economic calendar plus a hand-kept list of upcoming events (config/events_upcoming_manual.csv).
Written to data/events/events.parquet (and a CSV copy) so every later step reads one local file.

Point in time:
  * ``surprise_z`` divides a surprise by the spread of the *previous* surprises of the same series, never
    including the row itself or anything later.
  * ``india_reaction_date`` is the first NSE session that can react: an event after the 15:30 IST close
    reacts on the next session. If the clock time is unknown the event day itself is used (the earlier,
    conservative choice, so no window is cut short).
  * FMP stores the latest value of ``actual``. A later revision may have replaced the first print, so this
    table can differ slightly from what was known on the day. The audit says so; first-print history is not
    available from this source.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from mirofish.events import families as fam

IST = timedelta(hours=5, minutes=30)
NSE_CLOSE_UTC_HOUR = 10          # 15:30 IST
Z_DEADBAND = 0.25                # |surprise_z| at or below this counts as in line
Z_WINDOW, Z_MIN = 24, 6          # previous surprises used for the spread, and the minimum needed
Z_CAP = 10.0                     # |surprise_z| is capped here
RATE_FAMILIES = {"fed_rate", "rbi_rate"}
DEFAULT_COUNTRIES = ("US", "IN")

COLUMNS = [
    "event_id", "source", "country", "family", "measure", "variant", "series_key", "event_name", "event_utc", "event_ist",
    "time_known", "impact_fmp", "star3", "star3_basis", "in_manual_list", "actual", "forecast", "previous", "unit",
    "released", "surprise", "surprise_z", "surprise_dir", "rate_move", "direction", "india_reaction_date",
    "reaction_calendar", "forecast_alt", "previous_alt", "values_conflict", "fetched_at",
]
UNIT_SCALE = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}

_SUFFIX = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def parse_value(x: Any) -> float:
    """'0.4%' -> 0.4, '4.657M' -> 4657000.0, '200K' -> 200000.0, blanks and junk -> NaN. Percent stays in percent units."""
    if x is None:
        return math.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else math.nan
    s = str(x).strip().replace(",", "")
    if not s or s.lower() in {"-", "nan", "none", "n/a"}:
        return math.nan
    if s.endswith("%"):
        s = s[:-1]
    mult = 1.0
    if s and s[-1].upper() in _SUFFIX:
        mult, s = _SUFFIX[s[-1].upper()], s[:-1]
    try:
        v = float(s) * mult
    except ValueError:
        return math.nan
    return v if math.isfinite(v) else math.nan


def event_id(country: str, name: str, event_utc: pd.Timestamp) -> str:
    key = f"{country}|{fam.clean_name(name)}|{pd.Timestamp(event_utc).isoformat()}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Family, measure, series key, three-star flags from country, name and FMP impact."""
    fams, meas, keys, stars, basis, variants = [], [], [], [], [], []
    for c, n, imp in zip(df["country"], df["event_name"], df["impact_fmp"]):
        f, m = fam.classify(c, n), fam.measure(n)
        v = fam.variant(f, n)
        s, b = fam.is_star3(c, f, imp, headline=not v)
        fams.append(f), meas.append(m), keys.append(fam.series_key(c, f, m, n)), stars.append(s), basis.append(b), variants.append(v)
    df["family"], df["measure"], df["variant"] = fams, meas, variants
    df["series_key"], df["star3"], df["star3_basis"] = keys, stars, basis
    return df


def normalize_fmp(rows: Iterable[dict[str, Any]], countries: Iterable[str] = DEFAULT_COUNTRIES,
                  fetched_at: str | None = None) -> pd.DataFrame:
    """Raw FMP calendar rows -> the table, before surprise and reaction fields."""
    raw = pd.DataFrame(list(rows))
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    raw = raw[raw["country"].isin(list(countries))].copy()
    utc = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw[utc.notna()].copy()
    utc = utc[utc.notna()]
    out = pd.DataFrame({
        "source": "fmp", "country": raw["country"].to_numpy(), "event_name": raw["event"].astype(str).str.strip().to_numpy(),
        "event_utc": utc.to_numpy(),
        "impact_fmp": raw.get("impact", pd.Series("", index=raw.index)).fillna("").replace({"None": ""}).astype(str).to_numpy(),
        "actual": pd.to_numeric(raw.get("actual"), errors="coerce").to_numpy(),
        "forecast": pd.to_numeric(raw.get("estimate"), errors="coerce").to_numpy(),
        "previous": pd.to_numeric(raw.get("previous"), errors="coerce").to_numpy(),
        "unit": raw.get("unit", pd.Series("", index=raw.index)).fillna("").astype(str).to_numpy(),
    })
    out["time_known"] = ~((out["event_utc"].dt.hour == 0) & (out["event_utc"].dt.minute == 0))
    out["in_manual_list"] = False
    out["forecast_alt"], out["previous_alt"], out["values_conflict"] = math.nan, math.nan, False
    out["fetched_at"] = fetched_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = out.drop_duplicates(["country", "event_name", "event_utc"], keep="last")
    return _enrich(out)


# ---------------------------------------------------------------------------
# Hand-kept upcoming list
# ---------------------------------------------------------------------------

def load_manual(path: Path | None) -> pd.DataFrame:
    """config/events_upcoming_manual.csv -> rows in the same shape as normalize_fmp (times in the file are IST)."""
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, comment="#")
    rows = []
    for r in raw.to_dict("records"):
        d = pd.to_datetime(r.get("date_ist"), errors="coerce")
        if pd.isna(d):
            continue
        t = (r.get("time_ist") or "").strip()
        known = bool(t)
        local = d + (pd.Timedelta(hours=int(t[:2]), minutes=int(t[3:5])) if known else pd.Timedelta(0))
        rows.append({
            "source": "manual", "country": r.get("country", "").strip().upper(), "event_name": r.get("event", "").strip(),
            "event_utc": local - IST if known else local, "impact_fmp": "", "actual": math.nan,
            "forecast": parse_value(r.get("forecast")), "previous": parse_value(r.get("previous")), "unit": "",
            "time_known": known, "in_manual_list": True, "forecast_alt": math.nan, "previous_alt": math.nan,
            "values_conflict": False, "fetched_at": "",
        })
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    return _enrich(pd.DataFrame(rows))


def merge_manual(df: pd.DataFrame, manual: pd.DataFrame, tolerance_hours: float = 36.0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Mark the FMP rows the list refers to; list rows FMP lacks are added as source 'manual'.

    The list is the live investing.com view, so for an event not yet released its numbers are primary and FMP's are kept
    in ``forecast_alt`` / ``previous_alt``. Values are compared in the series' own unit (FMP keeps thousands and millions
    as 200 and 7.523, the list spells them 200K and 7.523M); a gap above 2% sets ``values_conflict``. The report counts
    agreement, which is also the check of the assumption that a lone number in the list is the previous value."""
    rep: dict[str, Any] = {"manual_rows": int(len(manual)), "matched": 0, "added": 0,
                           "forecast_agree": 0, "forecast_compared": 0, "previous_agree": 0, "previous_compared": 0,
                           "conflicts": [], "unmatched": []}
    if manual.empty:
        return df, rep
    df = df.copy()
    by_key = {k: g for k, g in df.groupby("series_key")}
    unit_of = {k: (g["unit"].astype(str).replace("", pd.NA).dropna().mode().iloc[0]
                   if g["unit"].astype(str).replace("", pd.NA).dropna().size else "") for k, g in by_key.items()}
    tol = pd.Timedelta(hours=tolerance_hours)

    def to_unit(value: float, unit: str) -> float:
        scale = UNIT_SCALE.get(unit, 1.0)
        return value / scale if scale > 1 and not math.isnan(value) and abs(value) >= scale else value

    add = []
    for m in manual.to_dict("records"):
        unit = unit_of.get(m["series_key"], "")
        m["forecast"], m["previous"] = to_unit(m["forecast"], unit), to_unit(m["previous"], unit)
        g = by_key.get(m["series_key"])
        hit = None
        if g is not None:
            gap = (g["event_utc"] - m["event_utc"]).abs()
            if len(gap) and gap.min() <= tol:
                hit = gap.idxmin()
        if hit is None:
            m["unit"] = unit
            if m["family"] not in fam.HOLIDAY_FAMILIES:
                m["star3"], m["star3_basis"] = True, "manual_list"
            add.append(m)
            rep["added"] += 1
            rep["unmatched"].append(f"{m['event_utc']:%Y-%m-%d} {m['country']} {m['event_name']}")
            continue
        rep["matched"] += 1
        released = not math.isnan(df.at[hit, "actual"])
        conflict = False
        for col in ("forecast", "previous"):
            mv, fv = m[col], df.at[hit, col]
            if not math.isnan(mv) and not math.isnan(fv) and fv != 0:
                for scale in (1e3, 1e6, 1e9):   # the list spells 676K where FMP stores 676 with no unit label
                    if math.isclose(mv / scale, fv, rel_tol=0.02):
                        mv = m[col] = mv / scale
                        break
            if not math.isnan(mv) and not math.isnan(fv):
                rep[f"{col}_compared"] += 1
                same = math.isclose(mv, fv, rel_tol=0.02, abs_tol=1e-6)
                rep[f"{col}_agree"] += int(same)
                conflict = conflict or not same
            if not math.isnan(mv) and not released:
                df.at[hit, f"{col}_alt"] = fv
                df.at[hit, col] = mv
            elif not math.isnan(mv) and math.isnan(fv):
                df.at[hit, col] = mv
        if conflict:
            df.at[hit, "values_conflict"] = True
            rep["conflicts"].append(f"{m['event_utc']:%Y-%m-%d} {m['event_name']}")
        df.at[hit, "in_manual_list"] = True
        if df.at[hit, "source"] == "fmp":
            df.at[hit, "source"] = "fmp+manual"
        if not df.at[hit, "star3"] and m["family"] not in fam.HOLIDAY_FAMILIES:
            df.at[hit, "star3"], df.at[hit, "star3_basis"] = True, "manual_list"
    if add:
        extra = pd.DataFrame(add)
        for col in df.columns:
            if col not in extra.columns:
                extra[col] = pd.NA
        df = pd.concat([df, extra[df.columns]], ignore_index=True)
    return df, rep


# ---------------------------------------------------------------------------
# Derived fields
# ---------------------------------------------------------------------------

def add_surprise(df: pd.DataFrame) -> pd.DataFrame:
    """surprise = actual - forecast; surprise_z uses only earlier surprises of the same series; rate moves and directions."""
    df = df.sort_values(["series_key", "event_utc"]).reset_index(drop=True)
    surprise = df["actual"] - df["forecast"]
    df["surprise"] = surprise
    z = pd.Series(np.nan, index=df.index, dtype=float)
    for _, idx in df.groupby("series_key").groups.items():
        s = surprise.loc[idx]
        spread = s.shift(1).rolling(Z_WINDOW, min_periods=Z_MIN).std()
        z.loc[idx] = (s / spread.where(spread > 0)).to_numpy()
    df["surprise_z"] = z.clip(-Z_CAP, Z_CAP)   # a surprise after a run of near-identical ones would otherwise explode
    dirs = pd.Series("", index=df.index, dtype=object)
    has = surprise.notna()
    dirs[has & (surprise == 0)] = "INLINE"
    zz = df["surprise_z"]
    dirs[zz.notna() & (zz > Z_DEADBAND)] = "ABOVE"
    dirs[zz.notna() & (zz < -Z_DEADBAND)] = "BELOW"
    dirs[zz.notna() & (zz.abs() <= Z_DEADBAND)] = "INLINE"
    df["surprise_dir"] = dirs
    rate = df["family"].isin(RATE_FAMILIES)
    move = (df["actual"] - df["previous"]).where(rate & df["actual"].notna() & df["previous"].notna())
    df["rate_move"] = move
    d = pd.Series("", index=df.index, dtype=object)
    d[move.notna() & (move.abs() < 1e-9)] = "HOLD"
    d[move > 1e-9] = "UP"
    d[move < -1e-9] = "DOWN"
    df["direction"] = d
    df["released"] = df["actual"].notna()
    return df


def add_reaction(df: pd.DataFrame, sessions: pd.DatetimeIndex | None) -> pd.DataFrame:
    """event_ist and the first NSE session that can react. `sessions` is the NSE calendar (None: weekdays only)."""
    df = df.copy()
    df["event_utc"] = pd.to_datetime(df["event_utc"])
    df["event_ist"] = df["event_utc"] + IST
    known_last = None
    in_holidays = pd.DatetimeIndex(df.loc[(df["country"] == "IN") & (df["family"] == "holiday"), "event_utc"]).normalize()
    if sessions is not None and len(sessions):
        known_last = sessions.max()
        extra = pd.bdate_range(known_last + pd.Timedelta(days=1), known_last + pd.Timedelta(days=500))
        extra = extra.difference(in_holidays)            # beyond the price archive: skip the Indian market holidays we know of
        cal = sessions.append(extra).unique().sort_values()
    else:
        cal = pd.bdate_range("2005-01-01", "2030-12-31")
    cal_vals = cal.to_numpy(dtype="datetime64[ns]")
    day = df["event_utc"].dt.normalize()
    after_close = df["time_known"].astype(bool) & (df["event_utc"].dt.hour >= NSE_CLOSE_UTC_HOUR)
    target = day + pd.to_timedelta(after_close.astype(int), unit="D")
    pos = np.searchsorted(cal_vals, target.to_numpy(dtype="datetime64[ns]"), side="left")
    pos = np.minimum(pos, len(cal_vals) - 1)
    react = pd.Series(cal_vals[pos]).dt.date
    df["india_reaction_date"] = react.to_numpy()
    approx = np.ones(len(df), dtype=bool) if known_last is None else (pd.to_datetime(react) > known_last).to_numpy()
    df["reaction_calendar"] = np.where(approx, "weekday_approx", "nse")
    return df


def nifty_close(config: Any = None) -> pd.Series | None:
    """Nifty 50 closes by date from the price archive plus its extension folder; None when absent."""
    try:
        from mirofish.impact import loader

        series = None
        arch = loader.archive_dir(config)
        for folder in (arch, loader.ext_dir(config, arch)):
            if folder is None:
                continue
            for name in ("_NSEI.parquet", "_NSEI.csv"):
                p = Path(folder) / name
                if p.exists():
                    s = loader._read_close(p)
                    if s is not None:
                        series = s if series is None else loader.merge_series(series, s)
        return series.sort_index() if series is not None and len(series) else None
    except Exception:  # noqa: BLE001 - callers fall back to a weekday approximation
        return None


def nse_sessions(config: Any = None) -> pd.DatetimeIndex | None:
    """NSE session dates (the Nifty's trading days); None when the price archive is absent."""
    series = nifty_close(config)
    return pd.DatetimeIndex(series.index) if series is not None else None


# ---------------------------------------------------------------------------
# Build, save, load, audit
# ---------------------------------------------------------------------------

def build_dataset(rows: Iterable[dict[str, Any]], manual: pd.DataFrame | None = None, sessions: pd.DatetimeIndex | None = None,
                  countries: Iterable[str] = DEFAULT_COUNTRIES, fetched_at: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = normalize_fmp(rows, countries, fetched_at)
    merge_rep: dict[str, Any] = {}
    if manual is not None and not manual.empty:
        df, merge_rep = merge_manual(df, manual)
    df = add_surprise(df)
    df = add_reaction(df, sessions)
    df["event_id"] = [event_id(c, n, t) for c, n, t in zip(df["country"], df["event_name"], df["event_utc"])]
    df = df.drop_duplicates("event_id", keep="last").sort_values("event_utc").reset_index(drop=True)
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[COLUMNS]
    return df, audit(df, merge_rep)


def audit(df: pd.DataFrame, merge_rep: dict[str, Any] | None = None) -> dict[str, Any]:
    """Plain facts about the table: sizes, coverage of forecasts for three-star events, families, caveats."""
    s3 = df[df["star3"].astype(bool)]
    rel = s3[s3["released"].astype(bool)]
    hist = s3[pd.to_datetime(s3["event_utc"]) < pd.Timestamp.now()]
    return {
        "rows": int(len(df)), "star3_rows": int(len(s3)),
        "date_from": str(pd.to_datetime(df["event_utc"]).min().date()) if len(df) else None,
        "date_to": str(pd.to_datetime(df["event_utc"]).max().date()) if len(df) else None,
        "by_country": {k: int(v) for k, v in df["country"].value_counts().items()},
        "star3_by_country": {k: int(v) for k, v in s3["country"].value_counts().items()},
        "star3_basis": {k: int(v) for k, v in s3["star3_basis"].value_counts().items()},
        "star3_past": int(len(hist)),
        "star3_past_with_actual_pct": round(float(hist["released"].astype(bool).mean() * 100), 1) if len(hist) else None,
        "star3_released_with_forecast_pct": round(float(rel["forecast"].notna().mean() * 100), 1) if len(rel) else None,
        "star3_released_with_surprise_z_pct": round(float(rel["surprise_z"].notna().mean() * 100), 1) if len(rel) else None,
        "other_family_share_star3_pct": round(float((s3["family"] == "other").mean() * 100), 1) if len(s3) else None,
        "star3_families": {k: int(v) for k, v in s3["family"].value_counts().head(40).items()},
        "reaction_calendar": {k: int(v) for k, v in df["reaction_calendar"].value_counts().items()},
        "manual": merge_rep or {},
        "caveats": [
            "FMP keeps the latest value of 'actual'; a revised print may replace the first release.",
            "India has few releases rated High by FMP; India three-star rows are a curated list (basis curated_india).",
            "Rate-decision forecasts usually equal the previous rate, so their surprise is mostly zero; use rate_move/direction.",
            "A forecast of 'previous' in the manual list was assumed when only one number was given.",
        ],
    }


def save_dataset(df: pd.DataFrame, report: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq, csv, js = out_dir / "events.parquet", out_dir / "events.csv", out_dir / "events_audit.json"
    out = df.copy()
    for col in ("event_utc", "event_ist"):
        out[col] = pd.to_datetime(out[col])
    out["india_reaction_date"] = pd.to_datetime(out["india_reaction_date"])
    out.to_parquet(pq, index=False)
    out.to_csv(csv, index=False, date_format="%Y-%m-%d %H:%M:%S")
    js.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return {"parquet": pq, "csv": csv, "audit": js}


def load_events(path: Path | None = None, config: Any = None) -> pd.DataFrame:
    """Read data/events/events.parquet (or an explicit path)."""
    if path is None:
        root = Path(getattr(config, "root", None) or Path(__file__).resolve().parents[3])
        path = root / "data" / "events" / "events.parquet"
    return pd.read_parquet(path)
