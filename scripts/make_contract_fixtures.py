"""Regenerate the contract fixtures in tests/fixtures (deterministic, seeded).

    python scripts/make_contract_fixtures.py

Writes context_bundle_sample.json and scenario_view_{nifty50,sector,stock}.json.
All numbers are invented (real tickers, fictional results). Every file carries a
top-level ``_fixture: true`` marker, which the contract models forbid, so loaders
must pop it before validating. Each file is validated against the contract before
it is written.
"""

from __future__ import annotations

import json
import math
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.contracts import (  # noqa: E402
    ContextBundle,
    Scope,
    ScopeKind,
    ScenarioView,
)

OUT = ROOT / "tests" / "fixtures"
SEED = 20261009
AS_OF = date(2026, 10, 9)  # a Friday
EVENT_TITLE = "RBI raises repo rate (illustrative event)"
HORIZON_MAX = 21
PAST_EVENTS = [  # real catalogue events (config/events.yaml), invented paths
    ("RBI surprise off-cycle repo hike to 4.40%", date(2022, 5, 4)),
    ("RBI raises repo rate 50 bps to 4.90%", date(2022, 6, 8)),
    ("RBI raises repo rate 50 bps to 5.40%", date(2022, 8, 5)),
    ("RBI raises repo rate to 6.25%", date(2018, 6, 6)),
    ("RBI hikes repo rate 35 bps to 6.25%", date(2022, 12, 7)),
    ("RBI hikes repo rate 25 bps to 6.50%", date(2023, 2, 8)),
]


def _bdays_back(end: date, n: int) -> list[date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return out[::-1]


def _history(rng: random.Random, last_close: float, n: int, daily_vol: float) -> list[dict]:
    """Random walk that ends exactly at last_close on AS_OF."""
    closes = [1.0]
    for _ in range(n - 1):
        closes.append(closes[-1] * (1 + rng.gauss(0.0003, daily_vol)))
    scale = last_close / closes[-1]
    closes = [c * scale for c in closes]
    bars = []
    for d, c in zip(_bdays_back(AS_OF, n), closes):
        o = c * (1 + rng.gauss(0, daily_vol / 3))
        hi = max(o, c) * (1 + abs(rng.gauss(0, daily_vol / 2)))
        lo = min(o, c) * (1 - abs(rng.gauss(0, daily_vol / 2)))
        bars.append({"date": d.isoformat(), "open": round(o, 2), "high": round(hi, 2),
                     "low": round(lo, 2), "close": round(c, 2)})
    bars[-1]["close"] = round(last_close, 2)
    for b in bars:  # rounding must never put open or close outside the high-low range
        b["high"] = max(b["high"], b["open"], b["close"])
        b["low"] = min(b["low"], b["open"], b["close"])
    return bars


def _levels(med21: float, sigma_day: float, skew: float = 0.15) -> list[dict]:
    """Quartile cone in percent for sessions 0..HORIZON_MAX."""
    pts = []
    for s in range(HORIZON_MAX + 1):
        med = med21 * s / HORIZON_MAX
        w = 0.6745 * sigma_day * math.sqrt(s)
        pts.append({"session": s, "p25": med - w * (1 - skew), "median": med, "p75": med + w * (1 + skew)})
    return pts


def _to_abs(pct_levels: list[dict], last_close: float) -> list[dict]:
    f = lambda p: round(last_close * (1 + p / 100.0), 2)  # noqa: E731
    return [{"session": p["session"], "p25": f(p["p25"]), "median": f(p["median"]), "p75": f(p["p75"])}
            for p in pct_levels]


def _round_levels(levels: list[dict]) -> list[dict]:
    return [{"session": p["session"], "p25": round(p["p25"], 3), "median": round(p["median"], 3),
             "p75": round(p["p75"], 3)} for p in levels]


def _walk(rng: random.Random, drift_total: float, sigma_day: float) -> list[float]:
    path, x = [0.0], 0.0
    for _ in range(HORIZON_MAX):
        x += drift_total / HORIZON_MAX + rng.gauss(0, sigma_day)
        path.append(round(x, 3))
    return path


def _analogues(rng: random.Random, n: int, last_close: float, rel_sigma: float, nifty_sigma: float,
               drift_rel: float, with_rel: bool) -> list[dict]:
    lines = []
    for name, d in PAST_EVENTS[:n]:
        nifty = _walk(rng, 0.4, nifty_sigma)
        rel = _walk(rng, drift_rel, rel_sigma) if with_rel else []
        total = [a + (b if with_rel else 0.0) for a, b in zip(nifty, rel or [0.0] * len(nifty))]
        lines.append({
            "event": name, "date": d.isoformat(),
            "path_abs": [round(last_close * (1 + t / 100.0), 2) for t in total],
            "path_rel": rel,
        })
    return lines


def _band(last_close: float, sigma_day: float) -> list[dict]:
    out = []
    for s in range(HORIZON_MAX + 1):
        w = sigma_day * math.sqrt(s) / 100.0
        out.append({"session": s, "low": round(last_close * (1 - w), 2), "high": round(last_close * (1 + w), 2)})
    return out


def _view(rng, *, subject, scope, last_close, hist_vol, abs_med, abs_sigma, rel_med, rel_sigma,
          with_rel, n_events, n_subject, evidence, shrunk_to, warnings, limitations):
    return {
        "_fixture": True,
        "schema_version": "1.0",
        "subject": subject,
        "scope": scope.model_dump(mode="json"),
        "event_type": "RATE_DECISION",
        "event_title": EVENT_TITLE,
        "event_date": AS_OF.isoformat(),
        "direction": "UP",
        "as_of": AS_OF.isoformat(),
        "horizons": [1, 5, 21],
        "last_close": round(last_close, 2),
        "history": _history(rng, last_close, 120, hist_vol),
        "levels_abs": _to_abs(_levels(abs_med, abs_sigma), last_close),
        "levels_rel": _round_levels(_levels(rel_med, rel_sigma)) if with_rel else [],
        "baseline_band": _band(last_close, hist_vol * 100.0),
        "analogues": _analogues(rng, rng.choice([5, 6]) if n_events >= 6 else n_events, last_close,
                                rel_sigma * 0.9, abs_sigma * 0.9, rel_med, with_rel),
        "n_events": n_events,
        "n_events_subject": n_subject,
        "evidence_level": evidence,
        "shrunk_to": shrunk_to,
        "validation_label": "Marginal: about as good as simple momentum",
        "validation_caveat": "Invented fixture value; the real label comes from docs/impact_validation.json.",
        "honesty_strip": "Tested: no better than 12-month momentum. Scenario context only, not a forecast.",
        "warnings": warnings,
        "limitations": limitations,
        "caption": "Illustrative scenario levels from past events. Not a forecast or advice.",
    }


def make_views() -> dict[str, dict]:
    rng = random.Random(SEED)
    lim = ["Only stocks that still trade are included (survivorship).",
           "Small samples are shrunk toward the sector, then the market."]
    nifty = _view(
        rng, subject={"kind": "INDEX", "id": "NIFTY50", "name": "Nifty 50", "n_members": 50, "basket_note": None},
        scope=Scope(kind=ScopeKind.NIFTY50), last_close=24850.0, hist_vol=0.0075,
        abs_med=0.4, abs_sigma=0.75, rel_med=0.0, rel_sigma=0.0, with_rel=False,
        n_events=6, n_subject=6, evidence="SOME", shrunk_to="market",
        warnings=["analogues narrowed to the 6 same-direction event(s)"], limitations=lim)
    sector = _view(
        rng, subject={"kind": "SECTOR", "id": "Financial Services", "name": "Financial Services",
                      "n_members": 42,
                      "basket_note": "Equal-weight average of the 42 liquid Financial Services stocks."},
        scope=Scope(kind=ScopeKind.SECTOR, sector="Financial Services"), last_close=1000.0,
        hist_vol=0.0095, abs_med=-0.5, abs_sigma=1.0, rel_med=-1.1, rel_sigma=0.55, with_rel=True,
        n_events=6, n_subject=6, evidence="SOME", shrunk_to="sector",
        warnings=[], limitations=lim + ["The sector level is an index built from its stocks, not a traded instrument."])
    stock = _view(
        rng, subject={"kind": "STOCK", "id": "HDFCBANK", "name": "HDFC Bank", "n_members": None, "basket_note": None},
        scope=Scope(kind=ScopeKind.STOCK, symbol="HDFCBANK"), last_close=1720.0, hist_vol=0.0105,
        abs_med=-0.8, abs_sigma=1.15, rel_med=-0.8, rel_sigma=0.65, with_rel=True,
        n_events=6, n_subject=2, evidence="THIN", shrunk_to="sector",
        warnings=["Only 2 past events have this stock's own data; the range is shrunk toward its sector."],
        limitations=lim)
    return {"scenario_view_nifty50.json": nifty, "scenario_view_sector.json": sector,
            "scenario_view_stock.json": stock}


def _env(slice_, summary, tags, scores, payload, name):
    return {
        "schema_version": "1.0", "slice": slice_, "status": "SAMPLE",
        "source": {"kind": "fixture", "name": name, "version": "0.1"},
        "quality": "SYNTHETIC", "as_of": AS_OF.isoformat(),
        "fetched_at": datetime(2026, 10, 9, 10, 0, tzinfo=timezone.utc).isoformat().replace("+00:00", "Z"),
        "summary": summary, "tags": tags, "scores": scores, "payload": payload,
        "warnings": ["Sample values for layout testing; not real readings."],
        "limitations": ["Fixture data. Descriptive context only."],
        "max_age_days": 7,
    }


def make_bundle() -> dict:
    return {
        "_fixture": True,
        "schema_version": "1.0",
        "scope": {"kind": "NIFTY50", "sector": None, "symbol": None},
        "as_of": AS_OF.isoformat(),
        "macro": _env("macro", "Sample macro reading: inflation near the middle of its recent range, rates on hold.",
                      ["rates", "inflation"], {"policy_rate_pct": 6.5, "cpi_yoy_pct": 4.4},
                      {"note": "invented"}, "sample_macro"),
        "breadth": _env("breadth", "Sample breadth reading: about half of Nifty 50 stocks above their 200-day average.",
                        ["breadth"], {"share_above_200dma": 0.52, "advance_decline_ratio": 1.05},
                        {"note": "invented"}, "sample_breadth"),
        "cycle": _env("cycle", "Sample cycle reading: the index is in an Expansion phase.",
                      ["expansion"], {"share_change_building": 0.12},
                      {"index_phase": "Expansion", "phase_counts": {"Expansion": 26, "Accumulation": 10,
                                                                    "Distribution": 9, "Contraction": 5}},
                      "sample_cycle"),
        "price_band": _env("price_band", "Sample price band: a fictional one-month range of about minus 3 to plus 3 percent.",
                           ["price_band"], {"low_pct": -3.1, "high_pct": 3.0},
                           {"horizon_days": 21, "note": "fictional values"}, "sample_price_band"),
        "forensics": _env("forensics", "Sample forensics reading: no accounting flags raised for the sample basket.",
                          ["forensics"], {"flagged_share": 0.04},
                          {"flagged_symbols": ["FICTIONALCO"], "note": "fictional values"}, "sample_forensics"),
        "built_at": "2026-10-09T10:05:00Z",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = {**make_views(), "context_bundle_sample.json": make_bundle()}
    for name, doc in files.items():
        body = {k: v for k, v in doc.items() if k != "_fixture"}
        (ScenarioView if name.startswith("scenario_view") else ContextBundle).model_validate(body)
        (OUT / name).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
