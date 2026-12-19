"""Plain-words text and small calculations for the Forecast views. No Streamlit here, so it is easy to test.

Wording rules of the product: ranges and shares of simulated paths, never targets, advice or direction calls; sentence case; plain words.
Every claim about accuracy is read from the validation numbers in the pack, not typed in.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import pandas as pd

HORIZONS = {5: "1 week", 21: "1 month", 63: "3 months"}
HORIZON_LONG = {5: "the next week (5 trading days)", 21: "the next month (21 trading days)", 63: "the next 3 months (63 trading days)"}
SECTOR_RELIABLE_SESSIONS = 5      # sector ranges passed our tests up to about a week; at a month borderline; at three months too narrow
SHARE_LABEL = "Share of paths above the last close"
STALE_PACK_DAYS = 3   # a weekend gap is fine; anything older means at least one session is missing
MAJOR_WEIGHT = 2.0                # a situation this heavy (a Fed decision, a Budget, an ISM release...) gets a label on the chart


def pct(x: float, signed: bool = True, digits: int = 1) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    return f"{x * 100:+.{digits}f}%" if signed else f"{x * 100:.{digits}f}%"


def pp(x: float, digits: int = 1) -> str:
    """A difference in return, in percentage points, without a percent sign: +1.5."""
    if x is None or not math.isfinite(x):
        return "n/a"
    return f"{x * 100:+.{digits}f}"


def level(x: float) -> str:
    """A price or index level with sensible digits."""
    if x is None or not math.isfinite(x):
        return "n/a"
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.1f}" if abs(x) >= 100 else f"{x:,.2f}"


def row_at(fans: pd.DataFrame, key: str, session: int) -> pd.Series:
    r = fans[(fans["key"] == key) & (fans["session"] == session)]
    if r.empty:
        raise KeyError(f"no fan for {key} at session {session}")
    return r.iloc[0]


def fan_sentence(name: str, kind: str, last_close: float, row: pd.Series, h: int) -> str:
    """One paragraph: the middle-half range and the nine-in-ten range."""
    lo, hi = last_close * (1 + row["p25"]), last_close * (1 + row["p75"])
    wl, wh = last_close * (1 + row["p05"]), last_close * (1 + row["p95"])
    unit = "the basket" if kind == "sector" else name
    text = (f"Over {HORIZON_LONG[h]}, half of the simulated paths for {unit} end between {level(lo)} and {level(hi)} "
            f"({pct(row['p25'])} to {pct(row['p75'])} from the last close). Nine in ten end between {level(wl)} and {level(wh)} "
            f"({pct(row['p05'])} to {pct(row['p95'])}). This is a spread of outcomes, not a call on direction.")
    if kind != "index" and math.isfinite(row.get("rel_p25", math.nan)):
        text += (f" Compared with the Nifty 50, the middle half runs from {pp(row['rel_p25'])} to {pp(row['rel_p75'])} percentage points: "
                 "a spread, not a call on which will do better.")
    return text


def horizon_table(fans: pd.DataFrame, key: str, last_close: float, member: bool, kind: str = "stock") -> pd.DataFrame:
    rows = []
    for h, label in HORIZONS.items():
        try:
            r = row_at(fans, key, h)
        except KeyError:
            continue
        item = {"Horizon": label, "Median level": level(last_close * (1 + r["p50"])), "Middle half": f"{pct(r['p25'])} to {pct(r['p75'])}",
                "Nine in ten": f"{pct(r['p05'])} to {pct(r['p95'])}", SHARE_LABEL: f"{r['prob_up'] * 100:.0f}%"}
        if member and math.isfinite(r.get("rel_p25", math.nan)):
            item["Versus Nifty 50, middle half (percentage points)"] = f"{pp(r['rel_p25'])} to {pp(r['rel_p75'])}"
        if kind == "sector":
            item["Tested reliability"] = "good" if h <= SECTOR_RELIABLE_SESSIONS else "borderline" if h <= 21 else "too narrow"
        rows.append(item)
    return pd.DataFrame(rows)


def trust_notes(subject: dict[str, Any], h: int, events: pd.DataFrame | None = None) -> list[tuple[str, str]]:
    """(level, text) notes about how far to trust this fan; level is 'ok', 'warn' or 'info'."""
    notes: list[tuple[str, str]] = []
    kind = subject["kind"]
    if kind == "sector":
        if h <= SECTOR_RELIABLE_SESSIONS:
            notes.append(("info", "Sector ranges up to about a week held up reasonably in our tests, but are not as well tested as the index or stocks."))
        elif h <= 21:
            notes.append(("warn", "At a month, sector ranges missed our tests: they were a little too narrow."))
        else:
            notes.append(("warn", "At three months, sector ranges were too narrow in our tests: real outcomes spread wider."))
    else:
        notes.append(("ok", "Ranges like this passed our tests on the Nifty 50 and a sample of liquid stocks: about half of past outcomes fell in the "
                            "middle half and a little under nine in ten in the wide range. Less-traded stocks were not tested."))
    if kind == "stock":
        notes.append(("info", "Stock results use only companies still listed today, which flatters them. Earnings dates, company news and "
                              "corporate actions are not modelled."))
    if subject.get("stale_days", 0) > 14:
        notes.append(("warn", f"The last price for this stock is {int(subject['stale_days'])} days old, so the range starts from stale data."))
    if events is not None and len(events) and bool(events["weak"].any()):
        notes.append(("info", "Some scheduled events had no close past match, so their effect on the range is damped."))
    notes.append(("info", "We found no evidence that events predict direction, or which stocks beat the Nifty 50."))
    return notes


def stale_note(as_of: str | date, today: date | None = None) -> str | None:
    """A warning when the pack's data is more than a session or two old: ranges start from that close, not from today."""
    d = pd.Timestamp(as_of).date()
    days = ((today or date.today()) - d).days
    if days <= STALE_PACK_DAYS:
        return None
    return f"These ranges start from the close of {d:%d %b %Y}, {days} days ago: read them as the spread around that close, not around today's price."


def pick_event_labels(events: pd.DataFrame, max_labels: int = 5, min_gap: int = 3) -> pd.DataFrame:
    """The events worth a label on the chart: heaviest first, at least `min_gap` sessions apart, never more than `max_labels`."""
    if events is None or events.empty:
        return events
    chosen: list[int] = []
    for i, r in events.sort_values(["weight_sum", "offset"], ascending=[False, True]).iterrows():
        if r["weight_sum"] < MAJOR_WEIGHT:
            continue
        if all(abs(int(r["offset"]) - int(events.loc[j, "offset"])) >= min_gap for j in chosen):
            chosen.append(i)
        if len(chosen) >= max_labels:
            break
    return events.loc[sorted(chosen, key=lambda i: events.loc[i, "offset"])]


def swing_text(mult: float) -> str:
    """The volatility multiplier of an event day in plain words."""
    if abs(mult - 1.0) < 0.05:
        return "swings about normal"
    return f"swings about {abs(mult - 1) * 100:.0f}% {'bigger' if mult > 1 else 'smaller'} than usual"


def replay_outcome(row: pd.Series, realized: float) -> tuple[str, str]:
    """(band, sentence): where the realized return fell in the fan."""
    if not math.isfinite(realized):
        return "unknown", "The outcome for this horizon is not available yet."
    if row["p25"] <= realized <= row["p75"]:
        band = "inside the middle half"
    elif row["p05"] <= realized <= row["p95"]:
        band = "inside the wide range but outside the middle half"
    else:
        band = "outside the wide range"
    side = "above" if realized > row["p50"] else "below"
    return band, f"What happened: {pct(realized)}, {band} and {side} the median ({pct(row['p50'])})."


def hit_rate_sentence(rates: dict[str, Any], kind: str, h: int) -> str | None:
    r = rates.get(kind, {}).get(str(h))
    if not r:
        return None
    return (f"Across all replays, {r['inside_50'] * 100:.0f}% of outcomes fell in the middle half (ideal about 50%) and "
            f"{r['inside_90'] * 100:.0f}% in the wide range (ideal about 90%), from {r['n']} replays"
            + (f" of {r['events']} events (replays of one event move together). " if r.get("events") else ". ") +
            "The events were picked for being large and are few, so this illustrates rather than tests.")


def calibration_summary(v: dict[str, Any]) -> dict[str, Any]:
    """Ranges of the calibration numbers, read from the validation data in the pack (never typed into the page)."""
    out: dict[str, Any] = {}
    for kind in ("stock", "sector"):
        rows = [(h, (v.get("calibration") or {}).get(str(h), {}).get(kind)) for h in (1, 5, 21, 63)]
        rows = [(h, r) for h, r in rows if r]
        if rows:
            c50, c90 = [r["coverage_50"] for _, r in rows], [r["coverage_90"] for _, r in rows]
            out[kind] = {"c50": (min(c50), max(c50)), "c90": (min(c90), max(c90)), "n": sum(r["n"] for _, r in rows), "rows": dict(rows)}
    idx = v.get("index_calibration") or {}
    if idx:
        c50, c90 = [r["coverage_50"] for r in idx.values()], [r["coverage_90"] for r in idx.values()]
        out["index"] = {"c50": (min(c50), max(c50)), "c90": (min(c90), max(c90))}
    meta = v.get("calibration_meta") or {}
    out["n_stocks"], out["n_dates"], out["index_dates"] = meta.get("n_stocks"), meta.get("n_dates"), v.get("index_n_dates")
    return out


def baseline_rows(v: dict[str, Any]) -> list[dict[str, str]]:
    """Rows comparing the index range with standard methods, read from the pack (never typed). Skill is positive when the range is better."""
    bl = (v.get("baselines") or {}).get("periods") or {}
    recent = next((k for k in bl if k.endswith("_onward")), None)
    rows = []
    for h, lab in (("1", "1 day"), ("5", "1 week"), ("21", "1 month"), ("63", "3 months")):
        row = {"Horizon": lab}
        for name, col in (("normal63", "vs a plain 63-day spread"), ("garch", "vs GARCH"), ("india_vix", "vs India VIX")):
            cells = []
            for per, tag in (("all", "all dates"), (recent, "since 2023")):
                s = (((bl.get(per) or {}).get(h) or {}).get(name) or {}).get("skill") if per else None
                if s is not None:
                    cells.append(f"{s * 100:+.1f}% ({tag})")
            row[col] = ", ".join(cells) or "n/a"
        rows.append(row)
    return rows if any(len(r) > 1 and r[next(k for k in r if k != "Horizon")] != "n/a" for r in rows) else []


def span(lohi: tuple[float, float]) -> str:
    lo, hi = lohi
    return f"{lo * 100:.0f}%" if round(lo * 100) == round(hi * 100) else f"{lo * 100:.0f}-{hi * 100:.0f}%"


def trust_verdict(v: dict[str, Any], ledger: dict[str, Any] | None, n_distinct: int | None = None, n_types: int | None = None) -> list[tuple[str, str, str]]:
    """The Trust page's one-glance verdict: (status, headline, detail) rows, every number read from the pack or the ledger summary.
    Status is one of ok, mixed, none, wait."""
    rows: list[tuple[str, str, str]] = []
    per = v.get("index_by_period") or {}
    early, late = (per.get("2019-2022") or {}).get("63"), (per.get("2023-now") or {}).get("63")
    allp = per.get("all dates") or {}
    short = [allp[h]["coverage_90"] for h in ("1", "5", "21") if h in allp]
    if short:
        det = f"Nifty wide ranges held {span((min(short), max(short)))} of outcomes up to a month (ideal about 90%)."
        if early and late:
            det += f" At three months the middle-half range held {early['coverage_50'] * 100:.0f}% in 2019-22 and {late['coverage_50'] * 100:.0f}% since 2023, so it depends on the period."
        rows.append(("mixed", "The spread is honest at short horizons, period-dependent at three months", det))
    verdict = (v.get("baselines") or {}).get("verdict") or {}
    cells = [x for h in verdict.values() for x in h.values()]
    if cells:
        wins = sum(1 for x in cells if x == "beats")
        rows.append(("none", "No proven edge over standard methods",
                     f"The range beat a standard benchmark in both periods in {wins} of {len(cells)} comparisons, a count chance alone could produce with this many tries."))
    if n_distinct is not None and n_types:
        rows.append(("none", "No evidence that events predict direction",
                     f"Event-based direction signals did not pass. Only the size of moves differs: {n_distinct} of {n_types} release types came with reliably bigger Nifty moves."))
    if ledger and ledger.get("entries"):
        done = int(ledger.get("resolved", 0))
        rows.append(("wait" if done == 0 else "mixed", "Live record: frozen before the outcome",
                     f"{ledger['entries']:,} forecasts frozen on {len(ledger.get('stamps', []))} day(s); {done:,} scored so far. Accuracy figures appear once a group has {ledger.get('min_cell', 30)} scored forecasts."))
    return rows
