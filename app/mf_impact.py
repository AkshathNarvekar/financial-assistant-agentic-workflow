"""Event impact for the dashboard: reads `outputs.event_impact` from a run artifact and turns it into
plain-language text (Level 1), sector and stock tables (Level 2) and the two figures (sector map and
stock price-path view).

Everything is read defensively: the engine that writes `event_impact` is built separately, so a missing
block, a missing horizon or a null value must never raise. Text is written by Python templates, never by a
language model. No instruction wording (buy, sell, targets, stops, exposure) is produced anywhere.

Keys relied on in `outputs.event_impact`:
  event_type, as_of, horizons, n_events_used, evidence_level, quality, warnings, limitations,
  market{h: median,p25,p75,n,hit_rate},
  sectors[{sector,n_stocks,evidence,rel{h: median,p25,p75,hit_rate,n_events}}],
  stocks[{symbol,name,sector,phase,traded_value,n_events_stock,rel{h: ... ,shrunk_to}}],
  paths{symbol:[{event,date,path[0..max h]}]}, sector_paths{sector:[...]}, validation_ref.
Validation report (docs/impact_validation.json): verdict, generated_on, n_events, n_stocks, horizons, rows, notes.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import streamlit as st

import mf_data as mf

SCHEMA = 1  # part of every cache key below: bump when the shape of what is cached changes
VALIDATION_PATH = mf.PROJECT_ROOT / "docs" / "impact_validation.json"

LEVELS = ("NONE", "THIN", "SOME", "STRONG")
LEVEL_WORD = {"NONE": "None", "THIN": "Thin", "SOME": "Some", "STRONG": "Strong"}
LEVEL_COLOR = {"NONE": "gray", "THIN": "orange", "SOME": "blue", "STRONG": "green"}
DEFAULT_HORIZONS = (1, 5, 21)
LIQUID_MIN_RUPEES = 1e8  # about 10 crore of shares traded a day

EVENT_PHRASES = {
    "RATE_DECISION": "central-bank rate decisions", "BUDGET": "Union Budgets", "ELECTION": "elections",
    "GEOPOLITICAL": "geopolitical shocks", "GLOBAL_SHOCK": "global market shocks",
    "SHORT_SELLER_REPORT": "short-seller reports", "CORPORATE_GOVERNANCE": "corporate governance scandals",
    "REGULATORY": "regulatory changes", "EARNINGS_SHOCK": "big earnings surprises", "OTHER": "events of this kind",
}

# Words never shown, even when they sit in free text written by another component.
_EXTRA_REDACT = re.compile(r"(?<![\w-])(?:stops?|exits?|entry)(?![\w-])", re.IGNORECASE)
_TARGET = re.compile(r"(?<![\w-])targets?(?![\w-])", re.IGNORECASE)


def clean(value: Any) -> str:
    """Free text from the artifact or the validation report, with instruction-style wording removed."""
    text = _TARGET.sub("measured outcome", mf.safe_text(value))
    return _EXTRA_REDACT.sub("[removed]", text)


def clean_lines(values: Any) -> list[str]:
    return [clean(v) for v in mf.as_list(values) if v not in (None, "")]


# ---------------------------------------------------------------------------
# Reading the artifact
# ---------------------------------------------------------------------------

def impact(art: dict | None) -> dict | None:
    """The event_impact block when it carries anything usable, else None."""
    block = mf.output(art or {}, "event_impact")
    return block if usable(block) else None


def hget(d: Any, h: int) -> Any:
    d = mf.as_dict(d)
    return d.get(str(h), d.get(h))


def stat(block: Any, h: int) -> dict:
    """{median,p25,p75,hit_rate,n,shrunk_to} at one horizon from a `rel` (or `market`) mapping; absent values are None."""
    s = mf.as_dict(hget(block, h))
    n = mf.num(s.get("n_events"))
    if n is None:
        n = mf.num(s.get("n"))
    return {"median": mf.num(s.get("median")), "p25": mf.num(s.get("p25")), "p75": mf.num(s.get("p75")),
            "hit_rate": mf.num(s.get("hit_rate")), "n": None if n is None else int(n), "shrunk_to": s.get("shrunk_to")}


def horizons(ei: dict) -> list[int]:
    hs = sorted({int(h) for h in mf.as_list(ei.get("horizons")) if isinstance(h, (int, float)) and not isinstance(h, bool) and h > 0})
    return hs or list(DEFAULT_HORIZONS)


def level_of(ei: dict) -> str:
    raw = str(ei.get("evidence_level") or "").upper()
    if raw in LEVELS:
        return raw
    n = n_events(ei)
    return "NONE" if not n else "THIN" if n < 5 else "SOME"


def n_events(ei: dict) -> int:
    """Past events behind the study. The run artifact calls it n_events_used; the study engine's overview calls it n_events."""
    n = mf.num(ei.get("n_events_used"))
    if n is None:
        n = mf.num(ei.get("n_events"))
    return int(n) if n else 0


def event_type_phrase(ei: dict) -> str:
    return EVENT_PHRASES.get(str(ei.get("event_type") or "").upper(), "similar events")


def cap(level: str, ceiling: str) -> str:
    return LEVELS[min(LEVELS.index(level), LEVELS.index(ceiling))]


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_validation(path: str, mtime: float, schema: int = SCHEMA) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_validation() -> dict | None:
    try:
        mtime = VALIDATION_PATH.stat().st_mtime
    except OSError:
        return None
    return _load_validation(str(VALIDATION_PATH), mtime, SCHEMA)


def verdict_text(report: dict | None) -> str:
    v = mf.as_dict(report).get("verdict")
    if isinstance(v, dict):
        v = v.get("text") or v.get("label") or v.get("verdict") or v.get("summary")
    return "" if v in (None, "") else clean(v)


def verdict_caveat(report: dict | None) -> str:
    v = mf.as_dict(mf.as_dict(report).get("verdict"))
    return clean(v.get("caveat")) if v.get("caveat") else ""


def _gap_includes_zero(report: dict | None) -> bool:
    """True when the headline's model-minus-momentum interval starts at or below zero (not clearly better than momentum)."""
    ci = mf.as_list(mf.as_dict(mf.as_dict(mf.as_dict(report).get("verdict")).get("headline")).get("model_minus_momentum_ci"))
    lo = mf.num(ci[0]) if ci else None
    return lo is not None and lo <= 0


def verdict_kind(report: dict | None) -> str:
    """'missing' (no report), 'no_skill', 'marginal', 'useful' or 'unclear'.
    A 'useful' label is never taken at face value: with a caveat, or a model-minus-momentum interval that reaches zero,
    it is 'marginal' (about as good as simple momentum)."""
    if not report:
        return "missing"
    text = verdict_text(report).lower()
    if not text:
        return "unclear"
    if re.search(r"no evidence|not useful|no skill|does not beat|did not beat|not beat|not supported|inconclusive", text):
        return "no_skill"
    if re.search(r"\buseful\b|beats|supports|supported", text):
        return "marginal" if (verdict_caveat(report) or _gap_includes_zero(report)) else "useful"
    return "unclear"


MARGINAL_BADGE = "Marginal: about as good as simple momentum"


def effective_level(ei: dict, report: dict | None) -> str:
    """The reported level, held down when the validation says the ranking has not earned more."""
    level, kind = level_of(ei), verdict_kind(report)
    if kind == "no_skill":
        return cap(level, "THIN")
    if kind != "useful":
        return cap(level, "SOME")  # STRONG needs a validation that clearly supports it (marginal does not)
    return level


METRIC_WORDS = {"stock_spearman": "Stock ranking (rank correlation)", "sector_spearman": "Sector ranking (rank correlation)",
                "sector_hit_rate": "Sector direction right (share)", "quintile_spread": "Best fifth minus worst fifth of stocks (points)"}
SERIES_WORDS = {"model": "Impact ranking", "stock_momentum": "12-month momentum (stocks)",
                "sector_momentum": "12-month momentum (sectors)", "shuffle": "Random shuffle"}


def validation_rows(report: dict | None) -> list[dict]:
    """Rows of the report as a flat table; whatever field names the script used, the common ones are kept."""
    out = []
    for r in mf.as_list(mf.as_dict(report).get("rows")):
        if not isinstance(r, dict):
            continue
        ci = r.get("ci")
        lo = mf.num(r.get("ci_low", r.get("lo")))
        hi = mf.num(r.get("ci_high", r.get("hi")))
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            lo, hi = mf.num(ci[0]), mf.num(ci[1])
        metric = r.get("metric") or r.get("measure") or r.get("name") or r.get("label")
        method = r.get("series") or r.get("baseline") or r.get("method") or r.get("model") or r.get("source")
        out.append({"Group": clean(r.get("scope")) or "ALL", "Horizon": r.get("horizon", r.get("horizon_days")),
                    "Measure": METRIC_WORDS.get(str(metric), clean(metric)), "Method": SERIES_WORDS.get(str(method), clean(method)),
                    "Value": mf.num(r.get("value")), "Low": lo, "High": hi, "Events": mf.num(r.get("n_events")),
                    "Ahead of the simple rule": mf.num(r.get("model_minus_baseline"))})
    return out


def headline_sentence(report: dict | None) -> str:
    """The headline test in a sentence, from verdict.headline when present."""
    return headline_text(mf.as_dict(mf.as_dict(mf.as_dict(report).get("verdict")).get("headline")))


def exploratory_block(report: dict | None) -> dict | None:
    """The exploratory (type plus direction) section of the report, or None."""
    block = mf.as_dict(report).get("exploratory")
    return block if isinstance(block, dict) and block else None


def headline_text(h: dict, label: str = "Headline test") -> str:
    h = mf.as_dict(h)
    mean, ci = mf.num(h.get("model_mean")), mf.as_list(h.get("model_ci"))
    if mean is None:
        return ""
    bits = [f"{label} ({int(mf.num(h.get('n_events')) or 0)} past events, {h.get('horizon', '?')} sessions after each): "
            f"the impact ranking had a rank correlation of {mean:.3f}"
            + (f" (plausible range {mf.num(ci[0]):.3f} to {mf.num(ci[1]):.3f})" if len(ci) == 2 and None not in (mf.num(ci[0]), mf.num(ci[1])) else "")
            + "."]
    mom, diff = mf.num(h.get("stock_momentum_mean")), mf.as_list(h.get("model_minus_momentum_ci"))
    if mom is not None:
        bits.append(f"Plain 12-month momentum scored {mom:.3f}.")
    if len(diff) == 2 and None not in (mf.num(diff[0]), mf.num(diff[1])):
        lo, hi = mf.num(diff[0]), mf.num(diff[1])
        bits.append(f"The difference from momentum ranged from {lo:+.3f} to {hi:+.3f}, which "
                    + ("includes zero, so it does not show a real edge." if lo <= 0 <= hi else "excludes zero."))
    return " ".join(bits)


# ---------------------------------------------------------------------------
# Level 1: the plain-words card
# ---------------------------------------------------------------------------

def horizon_phrase(h: int) -> str:
    return {1: "the next day", 5: "the next week (5 trading days)", 21: "the next month (21 trading days)"}.get(
        h, f"the next {h} trading days")


def short_horizon(h: int) -> str:
    return {1: "Next day", 5: "Next week", 21: "Next month"}.get(h, f"Next {h} days")


def _points(x: float) -> str:
    return f"{abs(x):.1f}".removesuffix(".0")


def _sgn(x: float, digits: int = 1) -> str:
    """Signed number that never prints a negative zero."""
    r = round(x, digits)
    return f"{(0.0 if r == 0 else r):+.{digits}f}"


def rel_phrase(s: dict) -> str:
    """How a sector or stock did compared with the market, in everyday words, from one stat block."""
    med, lo, hi = s["median"], s["p25"], s["p75"]
    if med is None:
        return "no past data"
    if lo is not None and hi is not None and lo * hi > 0:
        a, b = sorted((abs(lo), abs(hi)))
        side = "better" if lo > 0 else "worse"
        return f"about {_points(a)} to {_points(b)} points {side} than the market"
    if abs(med) < 0.25:
        rng = f", typical range {_sgn(lo)} to {_sgn(hi)} points" if lo is not None and hi is not None else ""
        return f"roughly in line with the market{rng}"
    side = "better" if med > 0 else "worse"
    rng = f", but it could go either way (typical range {_sgn(lo)} to {_sgn(hi)} points)" if lo is not None and hi is not None else ""
    return f"about {_points(med)} points {side} than the market on average{rng}"


def market_phrase(s: dict) -> str:
    med, lo, hi = s["median"], s["p25"], s["p75"]
    if med is None:
        return "no past data"
    word = "barely move" if abs(med) < 0.15 else f"{'rise' if med > 0 else 'fall'} about {abs(med):.1f}%"
    rng = f" (typical range {_sgn(lo)}% to {_sgn(hi)}%)" if lo is not None and hi is not None else ""
    return f"{word}{rng}"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def sector_extremes(ei: dict, h: int, level: str = "THIN") -> tuple[dict | None, dict | None]:
    """(most helped, most hurt) sector at horizon h among sectors that have past data; None when no sector qualifies
    on that side. Each is {'sector','stat','n_stocks'}."""
    rows = []
    for sec in mf.as_list(ei.get("sectors")):
        if not isinstance(sec, dict) or not sec.get("sector"):
            continue
        s = stat(sec.get("rel"), h)
        if s["median"] is None or str(sec.get("evidence") or "").upper() == "NONE" or s["n"] == 0:
            continue
        rows.append({"sector": clean(sec["sector"]), "stat": s, "n_stocks": mf.num(sec.get("n_stocks"))})
    best = max(rows, key=lambda r: r["stat"]["median"], default=None)
    worst = min(rows, key=lambda r: r["stat"]["median"], default=None)
    return (best if best and best["stat"]["median"] > 0 else None), (worst if worst and worst["stat"]["median"] < 0 else None)


def past_event_names(art: dict, ei: dict, limit: int = 8) -> list[str]:
    """'Name (date)' for the past events behind the numbers, newest first, from the paths the engine stored."""
    seen: dict[tuple, None] = {}
    groups = list(mf.as_dict(ei.get("sector_paths")).values()) + list(mf.as_dict(ei.get("paths")).values())
    for group in groups:
        for p in mf.as_list(group):
            if isinstance(p, dict) and p.get("event"):
                seen[(str(p.get("date") or ""), clean(p["event"]))] = None
    rows = sorted(seen, reverse=True)
    if not rows:  # fall back to the study of the index, which lists its matched events
        for a in mf.as_list(mf.output(art, "event_analogue").get("analogues")):
            if isinstance(a, dict) and a.get("name"):
                rows.append((str(a.get("event_date") or ""), clean(a["name"])))
    out = []
    for d, name in rows[:limit]:
        out.append(f"{name} ({d})" if d and d not in name else name)
    return out


DIRECTION_NOUN = {
    "RATE_DECISION": {"UP": ("rate hike", "rate hikes"), "DOWN": ("rate cut", "rate cuts"),
                      "HOLD": ("decision to hold rates", "decisions to hold rates")},
}
DIRECTION_WORD = {"UP": "went up", "DOWN": "went down", "HOLD": "were held"}
_MIN_DIRECTION_MATCH = 3


def direction_info(event: dict | None, ei: dict) -> dict | None:
    """What the comparison set was when the event carried a direction: {'matched': bool, 'n': int|None, 'line': str}.
    None when no direction was given (or it was NONE)."""
    event = mf.as_dict(event)
    direction = str(event.get("direction") or "").upper()
    n_same = mf.num(ei.get("n_events_same_direction"))
    n_same = None if n_same is None else int(n_same)
    warnings = [str(w) for w in mf.as_list(ei.get("warnings"))]
    not_matched = next((w for w in warnings if "direction not matched" in w.lower()), None)
    narrowed = any(w.lower().startswith("analogues narrowed") for w in warnings)
    if direction == "NONE" or (direction == "" and n_same is None and not not_matched and not narrowed):
        return None
    if not_matched and n_same is None:
        m = re.search(r"direction not matched:\s*(\d+)", not_matched)
        n_same = int(m.group(1)) if m else None
    matched = not not_matched and (narrowed or (n_same is not None and n_same >= _MIN_DIRECTION_MATCH))
    etype = str(ei.get("event_type") or event.get("event_type") or "").upper()
    kind = event_type_phrase(ei)
    if matched:
        nouns = DIRECTION_NOUN.get(etype, {}).get(direction)
        if nouns and n_same is not None:
            line = f"Compared with {n_same} past {nouns[0] if n_same == 1 else nouns[1]}."
        elif n_same is not None and direction in DIRECTION_WORD:
            line = f"Compared with {_plural(n_same, 'past event')} of this kind that {DIRECTION_WORD[direction]}."
        elif n_same is not None:
            line = f"Compared with {_plural(n_same, 'past event')} that moved the same way."
        else:
            line = "Compared only with past events that moved the same way."
    else:
        have = ("too few past events moved the same way" if n_same is None else
                "no past event moved the same way" if n_same == 0 else f"only {_plural(n_same, 'past event')} moved the same way")
        line = f"We could not match the direction ({have}), so the comparison uses all past {kind}."
    return {"matched": matched, "n": n_same, "line": line}


def stock_extremes(ei: dict, h: int) -> tuple[dict | None, dict | None]:
    """(did best, did worst) stock at horizon h among stocks with figures; None when none is clearly better or worse than the Nifty."""
    rows = []
    for x in mf.as_list(ei.get("stocks")):
        if not isinstance(x, dict) or not x.get("symbol"):
            continue
        s = stat(x.get("rel"), h)
        if s["median"] is not None:
            sym = clean(x["symbol"]).replace(".NS", "")
            rows.append({"sector": f"{sym} ({clean(x.get('name')) or sym})", "stat": s, "n_stocks": 1})
    best = max(rows, key=lambda r: r["stat"]["median"], default=None)
    worst = min(rows, key=lambda r: r["stat"]["median"], default=None)
    return (best if best and best["stat"]["median"] > 0 else None), (worst if worst and worst["stat"]["median"] < 0 else None)


def _one_stock(ei: dict, scope: Any) -> dict | None:
    sym = getattr(scope, "symbol", None)
    return next((x for x in mf.as_list(ei.get("stocks")) if isinstance(x, dict) and clean(x.get("symbol")).replace(".NS", "").upper() == sym), None)


def _one_sector(ei: dict, scope: Any) -> dict | None:
    name = getattr(scope, "sector", None)
    return next((x for x in mf.as_list(ei.get("sectors")) if isinstance(x, dict) and clean(x.get("sector")) == name), None)


def _cell(item: dict | None) -> str:
    return "none clear" if item is None else f"{item['sector']} ({item['stat']['median']:+.1f})"


def scope_parts(ei: dict, scope: Any, hs: list[int], lead: int, level: str, run_level: str) -> dict:
    """What the card says about a coverage: bullets, the small table, the evidence level for the subject, and an extra line.
    Universe and Nifty 50 compare sectors; a sector compares its stocks; one stock speaks for itself."""
    kind = scope.kind.value if scope is not None else "UNIVERSE"
    when = horizon_phrase(lead)
    market = stat(ei.get("market"), lead)
    bullets = []
    if market["median"] is not None:
        tail = f", in {_plural(market['n'], 'similar past event')}" if market["n"] else ""
        bullets.append(f"Over {when}, the Nifty (the main market index) tended to {market_phrase(market)}{tail}.")
    out = {"level": level, "extra": "", "headers": ["When", "Nifty", "Sector that did best", "Sector that did worst"],
           "columns": ["horizon", "market", "helped", "hurt"], "n_override": None}

    def mkt(h: int) -> str:
        m = stat(ei.get("market"), h)
        return "n/a" if m["median"] is None else ("flat" if abs(m["median"]) < 0.15 else f"{m['median']:+.1f}%")

    if kind == "STOCK":
        x = _one_stock(ei, scope)
        sym = getattr(scope, "symbol", "") or ""
        if x is None:
            bullets.append(f"{sym} is not in the study, so there is no past data to show for it.")
            out.update(level="NONE")
        else:
            s = stat(x.get("rel"), lead)
            own = mf.num(x.get("n_events_stock"))
            own = None if own is None else int(own)
            out["level"] = stock_evidence(s, own, run_level)
            tail = f", in {_plural(s['n'], 'similar past event')}" if s["n"] else ""
            bullets.append(f"{sym} tended to do {rel_phrase(s)}{tail}." if s["median"] is not None else
                           f"There is no past data for {sym} after events like this.")
            based = {"sector": "its sector", "market": "the whole market"}.get(str(s["shrunk_to"]))
            if based:
                out["extra"] = (f"{'Only ' + _plural(own, 'past event') + ' have' if own else 'No past events have'} {sym}'s own data, "
                                f"so the estimate is borrowed from {based}.")
            out["n_override"] = own if own is not None else s["n"]
        out.update(headers=["When", "Nifty", f"{sym} compared with the Nifty (points)", "Middle half of cases"],
                   columns=["horizon", "market", "subject", "range"])
        rows = []
        for h in hs:
            s = stat((x or {}).get("rel"), h)
            rows.append({"horizon": short_horizon(h), "market": mkt(h), "subject": "n/a" if s["median"] is None else f"{s['median']:+.1f}",
                         "range": range_text(s)})
        out["rows"] = rows
    elif kind == "SECTOR":
        sec = _one_sector(ei, scope)
        name = getattr(scope, "sector", "") or "This sector"
        if sec is not None:
            s = stat(sec.get("rel"), lead)
            tail = f", in {_plural(s['n'], 'similar past event')}" if s["n"] else ""
            bullets.append(f"The {name} sector tended to do {rel_phrase(s)}{tail}." if s["median"] is not None else
                           f"There is no past data for the {name} sector after events like this.")
        else:
            bullets.append(f"The {name} sector is not in the study, so there is no past data to show for it.")
        best, worst = stock_extremes(ei, lead)
        for tag, item in (("Stock that did best", best), ("Stock that did worst", worst)):
            if item:
                bullets.append(f"{tag}: {item['sector']}, which tended to do {rel_phrase(item['stat'])}.")
        out.update(headers=["When", "Nifty", f"{name} compared with the Nifty (points)", "Stock that did best", "Stock that did worst"],
                   columns=["horizon", "market", "subject", "helped", "hurt"])
        rows = []
        for h in hs:
            s = stat((sec or {}).get("rel"), h)
            b, w = stock_extremes(ei, h)
            rows.append({"horizon": short_horizon(h), "market": mkt(h), "subject": "n/a" if s["median"] is None else f"{s['median']:+.1f}",
                         "helped": _cell(b), "hurt": _cell(w)})
        out["rows"] = rows
    else:
        best, worst = sector_extremes(ei, lead)
        for tag, item in (("Most helped", best), ("Most hurt", worst)):
            if item:
                tail = f", in {_plural(item['stat']['n'], 'similar past event')}" if item["stat"]["n"] else ""
                bullets.append(f"{tag}: {item['sector']}, which tended to do {rel_phrase(item['stat'])}{tail}.")
        rows = []
        for h in hs:
            b, w = sector_extremes(ei, h)
            rows.append({"horizon": short_horizon(h), "market": mkt(h), "helped": _cell(b), "hurt": _cell(w)})
        out["rows"] = rows
    if not bullets:
        bullets.append("No sector or market numbers are available for this event yet.")
    out["bullets"] = bullets
    return out


def usable(block: Any) -> bool:
    return isinstance(block, dict) and any(block.get(k) not in (None, [], {}) for k in ("evidence_level", "n_events_used", "n_events", "sectors", "market", "stocks"))


def plain_card(art: dict, report: dict | None = None, *, ei: dict | None = None, event: dict | None = None, scope: Any = None,
               min_analogues: int | None = None) -> dict | None:
    """Everything Level 1 shows, as plain data (the page and the downloadable report both render it).
    By default it reads the run's event_impact block and event; `ei`, `event` and `scope` let the page ask the same question
    about a coverage (Nifty 50, a sector, one stock) from a block that is not in the artifact. None when nothing usable is there."""
    ei = ei if ei is not None else impact(art)
    if not usable(ei):
        return None
    hs = horizons(ei)
    lead = hs[-1] if 21 not in hs else 21
    reported, level = level_of(ei), effective_level(ei, report)
    kind = verdict_kind(report)
    n = n_events(ei)
    event = event if event is not None else mf.event_of(art or {})
    phrase = event_type_phrase(ei)
    thin_by_choice = bool(min_analogues and n < min_analogues and level not in ("NONE", "THIN"))
    if thin_by_choice:
        level = cap(level, "THIN")

    parts = scope_parts(ei, scope, hs, lead, level, level)
    n_subject = n
    if scope is not None and scope.kind.value == "STOCK":
        level = cap(level, parts["level"])
        n_subject = parts["n_override"] if parts["n_override"] is not None else n
    elif scope is not None and scope.kind.value == "SECTOR" and parts["level"] == "NONE":
        level = "NONE"

    if event:
        event_line = f"{clean(event.get('title'))} ({event.get('event_date') or ei.get('as_of') or 'date not given'})"
    else:
        event_line = f"A typical event of this kind: {phrase} (as of {ei.get('as_of') or 'unknown date'})"

    if level == "NONE" or n == 0:
        status, headline = "weak", "Not enough evidence to call it."
        why = "We found no similar past events, so there is no pattern to show yet."
    elif level == "THIN":
        status, headline = "weak", "Not enough evidence to call it."
        why = (f"We found only {_plural(n_subject, 'similar past event')}. That is too few to trust, so read the numbers below as a "
               "rough hint, not an answer.")
        if thin_by_choice:
            why = (f"We found {_plural(n, 'similar past event')}, fewer than the {min_analogues} you asked for, so read the numbers "
                   "below as a rough hint, not an answer.")
        elif kind == "no_skill" and reported in ("SOME", "STRONG"):
            why = ("In our own test, rankings like this did not do better than simple rules, so read the numbers below as a "
                   "rough hint, not an answer.")
    elif level == "SOME":
        status, headline = "some", "A pattern from a handful of past events."
        why = (f"It is based on {_plural(n_subject, 'similar past event')}. " +
               ("We have not yet tested how well this kind of pattern holds up on new events." if kind in ("missing", "unclear")
                else "In our own test it was only about as good as a simple rule based on last year's winners, so treat it as a rough guide."
                if kind == "marginal" else "Treat it as a guide, not a promise."))
    else:
        status, headline = "strong", "A fairly consistent pattern."
        why = f"It is based on {_plural(n_subject, 'similar past event')} and passed our own test on events it had not seen."

    if kind == "no_skill":
        validation_line = "Our own test: no evidence that this kind of pattern predicts later moves better than simple rules."
    elif kind == "marginal":
        validation_line = "Our own test: about as good as a simple rule based on last year's winners, not clearly better."
    elif kind == "useful":
        validation_line = "Our own test: this kind of pattern did better than simple rules on events it had not seen."
    elif kind == "unclear":
        validation_line = "Our own test: the result could not be read."
    else:
        validation_line = "Our own test: not run yet, so we cannot say how well this holds up on new events."

    direction = direction_info(event, ei)
    hidden = ("direction not matched", "analogues narrowed")  # said in plain words by direction_line
    return {
        "scope_label": scope.label() if scope is not None else "",
        "direction_line": direction["line"] if direction else "", "direction_matched": direction["matched"] if direction else None,
        "validation_caveat": verdict_caveat(report) if kind == "marginal" else "", "extra_line": parts["extra"],
        "event_line": event_line, "status": status, "headline": headline, "why": why,
        "based_on": (f"Based on {_plural(n, 'similar past event')} of {phrase}." if n else f"No similar past events of {phrase}."),
        "level": level, "level_word": LEVEL_WORD[level], "level_color": LEVEL_COLOR[level], "n_events": n,
        "bullets": parts["bullets"], "rows": parts["rows"], "headers": parts["headers"], "columns": parts["columns"],
        "past_events": past_event_names(art or {}, ei), "validation_line": validation_line, "validation_kind": kind,
        "caveat": ("This describes what happened after similar events in the past. It is not a forecast, and other news moves "
                   "markets at the same time."),
        "points_note": "Numbers in brackets are points better (+) or worse (-) than the Nifty. One point is one percentage point.",
        "warnings": [w for w in clean_lines(ei.get("warnings")) if not w.lower().startswith(hidden)],
        "limitations": clean_lines(ei.get("limitations")) + clean_lines(ei.get("notes")),
    }


# ---------------------------------------------------------------------------
# Level 2: tables
# ---------------------------------------------------------------------------

def sector_rows(ei: dict, h: int, run_level: str = "SOME") -> list[dict]:
    rows = []
    for sec in mf.as_list(ei.get("sectors")):
        if not isinstance(sec, dict) or not sec.get("sector"):
            continue
        s = stat(sec.get("rel"), h)
        ev = str(sec.get("evidence") or "").upper()
        ev = ev if ev in LEVELS else ("NONE" if not s["n"] else "THIN")
        if s["median"] is None:
            ev = "NONE"
        rows.append({"sector": clean(sec["sector"]), "n_stocks": int(mf.num(sec.get("n_stocks")) or 0), "evidence": cap(ev, run_level),
                     **s, "traded": sum(mf.num(x.get("traded_value")) or 0.0 for x in mf.as_list(ei.get("stocks"))
                                        if isinstance(x, dict) and clean(x.get("sector")) == clean(sec["sector"]))})
    return rows


def stock_tile_rows(rows: list[dict], limit: int = 40) -> list[dict]:
    """Stock rows shaped like sector rows, so the same tile map can draw the stocks of one sector or of the Nifty 50:
    the most traded `limit` stocks, one tile each."""
    top = sorted(rows, key=lambda r: -(r["traded_rs"] or 0.0))[:limit]
    return [{"sector": r["symbol"], "name": r["name"], "n_stocks": 1, "evidence": r["evidence"], "median": r["median"], "p25": r["p25"],
             "p75": r["p75"], "n": r["n"], "traded": r["traded_rs"] or 0.0} for r in top]


def _unit_scale(stocks: list) -> float:
    """Rupees per displayed crore: traded_value is meant to be rupees, but a value that is clearly already in crore is kept."""
    top = max((mf.num(s.get("traded_value")) or 0.0 for s in stocks if isinstance(s, dict)), default=0.0)
    return 1e7 if top > 1e6 else 1.0


def stock_evidence(s: dict, own_events: int | None, run_level: str) -> str:
    n = own_events if own_events is not None else (s["n"] or 0)
    base = "NONE" if not n else "THIN" if n < 3 else "SOME"
    if s["shrunk_to"] in ("sector", "market"):
        base = cap(base, "THIN")
    if s["median"] is None:
        base = "NONE"
    return cap(base, run_level)


def stock_rows(ei: dict, h: int, run_level: str = "SOME") -> list[dict]:
    stocks = [x for x in mf.as_list(ei.get("stocks")) if isinstance(x, dict) and x.get("symbol")]
    scale = _unit_scale(stocks)
    based = {"stock": "Its own history", "sector": "Its sector", "market": "The whole market"}
    rows = []
    for x in stocks:
        s = stat(x.get("rel"), h)
        own = mf.num(x.get("n_events_stock"))
        tv = mf.num(x.get("traded_value"))
        rows.append({
            "symbol": clean(x["symbol"]).replace(".NS", ""), "name": clean(x.get("name")), "sector": clean(x.get("sector")),
            "phase": mf.title(x.get("phase")) if x.get("phase") else "n/a", **s,
            "own_events": None if own is None else int(own), "evidence": stock_evidence(s, None if own is None else int(own), run_level),
            "based_on": based.get(str(s["shrunk_to"]), "n/a"), "traded_rs": tv, "traded_cr": None if tv is None else tv / scale,
            "liquid": bool(tv is not None and tv >= LIQUID_MIN_RUPEES / (1e7 / scale))})
    return rows


SORTS = {
    "Most traded": lambda r: -(r["traded_rs"] or 0.0),
    "Did best compared with the market": lambda r: -(r["median"] if r["median"] is not None else -1e9),
    "Did worst compared with the market": lambda r: (r["median"] if r["median"] is not None else 1e9),
    "Most past events": lambda r: -(r["own_events"] or 0),
    "A to Z": lambda r: r["symbol"],
}


def filter_stock_rows(rows: list[dict], sector: str | None, query: str, liquid_only: bool, sort: str) -> list[dict]:
    q = (query or "").strip().lower()
    out = [r for r in rows if (not sector or r["sector"] == sector) and (not liquid_only or r["liquid"])
           and (not q or q in r["symbol"].lower() or q in r["name"].lower())]
    return sorted(out, key=SORTS.get(sort, SORTS["Most traded"]))


def range_text(s: dict) -> str:
    if s["p25"] is None or s["p75"] is None:
        return "n/a"
    return f"{s['p25']:+.1f} to {s['p75']:+.1f}"


# ---------------------------------------------------------------------------
# Level 2: figures
# ---------------------------------------------------------------------------

# Diverging, colourblind-safe: blue (did better than the market) to red (did worse), neutral grey in the middle.
DIVERGING = [[0.0, "#b3332f"], [0.25, "#e58a86"], [0.5, "#e6e5e1"], [0.75, "#7fb0e8"], [1.0, "#1f64b8"]]
HATCH = {"NONE": "x", "THIN": "/", "SOME": "", "STRONG": ""}
LINE_COLORS = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#e34948", "#008300"]  # categorical slots 2 to 8


def treemap_figure(rows: list[dict], h: int, size_by: str = "stocks"):
    """Sector tiles: colour = typical move compared with the market, size = stocks (or traded value), hatching = thin evidence."""
    import plotly.graph_objects as go

    if not rows:
        return None
    use_value = size_by == "traded" and any(r["traded"] > 0 for r in rows)
    sizes = [max(r["traded"] if use_value else r["n_stocks"], 0.0) or 1.0 for r in rows]
    colours = [r["median"] if r["median"] is not None else 0.0 for r in rows]
    bound = max(1.0, max((abs(c) for c in colours), default=1.0))
    labels, hover = [], []
    for r in rows:
        sign = "n/a" if r["median"] is None else f"{r['median']:+.1f} pts"
        labels.append(f"{sign}")
        hover.append(
            f"<b>{r['sector']}</b><br>{r.get('name') or str(format(r['n_stocks'], ',')) + ' stocks'}<br>"
            + ("No similar past events" if r["median"] is None else
               f"Typical move vs market: {r['median']:+.1f} points<br>Middle half of cases: {range_text(r)}<br>"
               f"Past events: {r['n'] if r['n'] is not None else 'n/a'}")
            + f"<br>Evidence: {LEVEL_WORD[r['evidence']]}")
    fills = [diverging_color(c, bound) for c in colours]
    fig = go.Figure(go.Treemap(
        ids=[r["sector"] for r in rows], labels=[r["sector"] for r in rows], parents=[""] * len(rows), values=sizes,
        text=labels, texttemplate="<b>%{label}</b><br>%{text}", hovertext=hover, hoverinfo="text",
        customdata=[r["sector"] for r in rows],
        marker=dict(colors=fills, line=dict(width=2),
                    pattern=dict(shape=[HATCH[r["evidence"]] for r in rows], fgcolor="rgba(70,70,70,0.45)", size=8, solidity=0.3,
                                 fillmode="overlay")),
        tiling=dict(packing="squarify"), textposition="middle center", pathbar=dict(visible=False),
        domain=dict(x=[0.0, 1.0], y=[0.12, 1.0])))
    # A colour scale for the reader: a hidden scatter point carries the colour bar (a treemap with hatching cannot).
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(color=[0.0], colorscale=DIVERGING, cmin=-bound, cmax=bound, showscale=True,
                                         colorbar=dict(title=dict(text="Points better (+) or worse (-) than the market", side="top", font=dict(size=11)),
                                                       orientation="h", thickness=10, len=0.45, x=0.5, xanchor="center", y=0.0,
                                                       yanchor="bottom", tickfont=dict(size=10))))
    )
    fig.update_layout(margin=dict(t=6, l=6, r=6, b=6), height=400, xaxis=dict(visible=False), yaxis=dict(visible=False), clickmode="select")
    return fig


def diverging_color(value: float, bound: float) -> str:
    """The colour DIVERGING gives to `value` on a scale running from -bound to +bound, as an rgb() string."""
    t = 0.5 if bound <= 0 else min(max((value + bound) / (2 * bound), 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(DIVERGING, DIVERGING[1:]):
        if t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            rgb = [round(int(c0[i:i + 2], 16) + f * (int(c1[i:i + 2], 16) - int(c0[i:i + 2], 16))) for i in (1, 3, 5)]
            return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
    return DIVERGING[-1][1]


def cone_points(rel: dict, hs: list[int]) -> tuple[list[int], list[float], list[float], list[float]]:
    """x, p25, median, p75 from session 0 (no move yet) through the horizons that have a range. Straight lines between points."""
    xs, lo, mid, hi = [0], [0.0], [0.0], [0.0]
    for h in hs:
        s = stat(rel, h)
        if None in (s["p25"], s["median"], s["p75"]):
            continue
        xs.append(h)
        lo.append(s["p25"])
        mid.append(s["median"])
        hi.append(s["p75"])
    return xs, lo, mid, hi


def path_figure(label: str, rel: dict, hs: list[int], past: list[dict], history: tuple | None, event_date: date | None):
    """Left: the stock's recent price up to the event day. Right: the shaded range after similar past events (25th to 75th
    percentile of the move compared with the Nifty) with each past event's own path as a thin line. Two panels, each with one axis."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    xs, lo, mid, hi = cone_points(rel, hs)
    if len(xs) < 2 and not past:
        return None
    has_price = bool(history and len(history[0]) > 1)
    fig = make_subplots(rows=1, cols=2 if has_price else 1, column_widths=[0.38, 0.62] if has_price else [1.0],
                        horizontal_spacing=0.07,
                        subplot_titles=(["Recent price (rupees)", "After similar past events: move vs the Nifty (%)"] if has_price
                                        else ["After similar past events: move vs the Nifty (%)"]))
    col = 2 if has_price else 1
    if has_price:
        d, c = history
        fig.add_trace(go.Scatter(x=d, y=c, mode="lines", name="Price", line=dict(color="#6a7a8c", width=2), showlegend=False,
                                 hovertemplate="%{x|%d %b %Y}: %{y:,.1f}<extra></extra>"), row=1, col=1)
        if event_date:
            ed = event_date.isoformat()
            fig.add_shape(type="line", x0=ed, x1=ed, y0=0, y1=1, xref="x", yref="y domain", line=dict(color="#c77700", width=2, dash="dot"))
            fig.add_annotation(x=ed, y=1.0, xref="x", yref="y domain", text="Event day", showarrow=False, xanchor="right",
                               yanchor="top", font=dict(color="#c77700"))
    if len(xs) >= 2:
        fig.add_trace(go.Scatter(x=xs, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=col)
        fig.add_trace(go.Scatter(x=xs, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(37,106,191,0.20)",
                                 name="Middle half of cases", hoverinfo="skip"), row=1, col=col)
        fig.add_trace(go.Scatter(x=xs, y=mid, mode="lines+markers", name="Typical move", line=dict(color="#256abf", width=2.5, dash="dash"),
                                 marker=dict(size=8, line=dict(width=2, color="white")),
                                 hovertemplate="Session %{x}: %{y:+.1f}%<extra>Typical move</extra>"), row=1, col=col)
    for i, p in enumerate(past):
        path = [mf.num(v) for v in mf.as_list(p.get("path"))]
        fig.add_trace(go.Scatter(x=list(range(len(path))), y=path, mode="lines", connectgaps=False,
                                 name=clean(p.get("event") or f"Past event {i + 1}"),
                                 line=dict(color=LINE_COLORS[i % len(LINE_COLORS)], width=1.2), opacity=0.85,
                                 hovertemplate="%{fullData.name}<br>Session %{x}: %{y:+.1f}%<extra></extra>"), row=1, col=col)
    fig.add_hline(y=0, line=dict(color="rgba(120,120,120,0.6)", width=1), row=1, col=col)
    fig.add_vline(x=0, line=dict(color="#c77700", width=2, dash="dot"), row=1, col=col)
    fig.update_xaxes(title_text="Trading days after the event", dtick=5, row=1, col=col)
    fig.update_yaxes(ticksuffix="%", zeroline=False, row=1, col=col)
    fig.update_layout(height=430, margin=dict(t=40, l=10, r=10, b=10), legend=dict(orientation="h", y=-0.22, font=dict(size=11)))
    return fig


# ---------------------------------------------------------------------------
# Scenario levels as a plain table (fallback when the chart module is absent, the compare fallback, and the report)
# ---------------------------------------------------------------------------

LEVEL_COLUMNS = ("Lower (p25)", "Median (p50)", "Upper (p75)")


def _interp_level(points: list, session: int, attr: str) -> float | None:
    pts = sorted((p.session, getattr(p, attr)) for p in points)
    if not pts:
        return None
    if session < pts[0][0] or session > pts[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= session <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (session - x0) / (x1 - x0)
    return pts[-1][1] if pts[-1][0] == session else None


def level_text(value: float, basis: str) -> str:
    if basis == "relative":
        return f"{value:+.1f}%"
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:,.1f}"


def levels_table(view: Any, basis: str = "absolute") -> tuple[str, list[dict]]:
    """(basis actually used, rows) from a ScenarioView: one row per horizon with the lower, median and upper level of past
    analogues. Falls back to the other basis when the asked one has no data; ('none', []) when neither has."""
    want = "relative" if str(basis).lower().startswith("rel") else "absolute"
    have = {"absolute": list(getattr(view, "levels_abs", []) or []), "relative": list(getattr(view, "levels_rel", []) or [])}
    use = want if have[want] else ("relative" if want == "absolute" else "absolute")
    pts = have[use]
    if not pts:
        return "none", []
    rows = []
    for h in getattr(view, "horizons", []) or []:
        vals = [_interp_level(pts, h, a) for a in ("p25", "median", "p75")]
        if None in vals:
            continue
        rows.append({"Horizon": short_horizon(h), **{c: level_text(v, use) for c, v in zip(LEVEL_COLUMNS, vals)}})
    return use, rows


# ---------------------------------------------------------------------------
# Local price history (cached)
# ---------------------------------------------------------------------------

HISTORY_SCHEMA = 1
HISTORY_BARS = 160


@st.cache_resource(ttl=3600, show_spinner=False)
def _provider():
    try:
        from mirofish.core.config import get_config
        from mirofish.providers.local_history import LocalHistoryProvider

        p = LocalHistoryProvider(get_config())
        return p if p.available else None
    except Exception:
        return None


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def _history_cached(symbol: str, stamp: float, schema: int = HISTORY_SCHEMA) -> tuple[list, list] | None:
    prov = _provider()
    if prov is None:
        return None
    try:
        series = prov.fetch_ohlcv(symbol)
    except Exception:
        return None
    if not series or len(series.bars) < 30:
        return None
    bars = series.bars[-3000:]
    return [b.d for b in bars], [float(b.close) for b in bars]


def price_history(symbol: str) -> tuple[list, list] | None:
    """(dates, closes) of one stock from the local archive, cached on the archive folder's modification time."""
    prov = _provider()
    if prov is None:
        return None
    try:
        stamp = prov.root.stat().st_mtime
    except OSError:
        stamp = 0.0
    return _history_cached(str(symbol).upper().replace(".NS", ""), stamp, HISTORY_SCHEMA)


def history_window(history: tuple | None, event_date: date | None, bars: int = HISTORY_BARS) -> tuple[tuple | None, str]:
    """The last `bars` closes up to the event day (never later, so no outcome is shown as history), and a note when absent."""
    if not history:
        return None, "No local price history is stored for this stock."
    dates, closes = history
    cutoff = event_date or dates[-1]
    n = sum(1 for d in dates if d <= cutoff)
    if n < 30:
        return None, "The local price history for this stock starts after the event."
    if (cutoff - dates[n - 1]) > timedelta(days=45):
        return None, f"Local price history for this stock ends on {dates[n - 1]}, well before the event."
    return (dates[max(0, n - bars):n], closes[max(0, n - bars):n]), ""
