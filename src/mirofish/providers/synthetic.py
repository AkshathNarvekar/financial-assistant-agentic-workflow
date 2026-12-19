"""Deterministic synthetic data generator for offline runs and tests.

Explicitly NOT a market simulator. It produces plausibly-shaped series (GBM with
regime shifts, mean-reverting VIX, sector betas) so that all 18 agents can be
exercised end-to-end without credentials. Every payload it produces is stamped
DataQuality.SYNTHETIC, and the report renders a banner when synthetic data
touched the decision path. Never use it to make a claim about the market.
"""

from __future__ import annotations

import hashlib
import math
import random
from datetime import date, timedelta
from typing import Any

from mirofish.contracts.events import CorporateEvent, EventType
from mirofish.contracts.macro import MacroPoint, MacroSeries
from mirofish.contracts.market import OHLCVBar, SymbolSeries
from mirofish.contracts.news import NewsArticle


def _seed_for(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _trading_days(end: date, count: int) -> list[date]:
    days: list[date] = []
    cur = end
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur -= timedelta(days=1)
    return sorted(days)


def generate_series(
    symbol: str,
    end: date,
    days: int = 750,
    start_price: float = 1000.0,
    annual_drift: float = 0.10,
    annual_vol: float = 0.22,
) -> SymbolSeries:
    """Geometric Brownian motion with two regime shifts, seeded by symbol."""
    rng = random.Random(_seed_for(f"{symbol}:{end}:{days}"))
    dates = _trading_days(end, days)

    dt = 1.0 / 252.0
    mu, sigma = annual_drift, annual_vol
    price = start_price * (0.5 + rng.random())
    bars: list[OHLCVBar] = []

    # two regime shifts at deterministic points in the series
    shift_a, shift_b = int(days * 0.35), int(days * 0.72)

    for i, d in enumerate(dates):
        if i == shift_a:
            mu, sigma = -0.05, annual_vol * 1.6      # drawdown regime
        elif i == shift_b:
            mu, sigma = 0.18, annual_vol * 0.9       # recovery regime

        shock = rng.gauss(0.0, 1.0)
        ret = (mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * shock
        price = max(price * math.exp(ret), 1.0)

        intraday = abs(rng.gauss(0.0, sigma * math.sqrt(dt) * 0.7))
        high = price * (1.0 + intraday)
        low = price * (1.0 - intraday)
        open_ = low + (high - low) * rng.random()

        bars.append(
            OHLCVBar(
                symbol=symbol,
                d=d,
                open=round(open_, 2),
                high=round(max(high, price, open_), 2),
                low=round(min(low, price, open_), 2),
                close=round(price, 2),
                volume=round(rng.uniform(1e5, 5e6), 0),
            )
        )
    return SymbolSeries(symbol=symbol, bars=bars)


def generate_vix(end: date, days: int = 750) -> SymbolSeries:
    """Ornstein-Uhlenbeck around 15, floored - VIX mean-reverts, GBM does not."""
    rng = random.Random(_seed_for(f"VIX:{end}"))
    dates = _trading_days(end, days)
    level, mean, theta, vol = 15.0, 15.0, 0.08, 1.1
    bars: list[OHLCVBar] = []
    for d in dates:
        level = max(8.0, level + theta * (mean - level) + rng.gauss(0.0, vol))
        bars.append(
            OHLCVBar(
                symbol="^INDIAVIX", d=d,
                open=round(level, 2), high=round(level * 1.03, 2),
                low=round(level * 0.97, 2), close=round(level, 2), volume=0.0,
            )
        )
    return SymbolSeries(symbol="^INDIAVIX", bars=bars)


def generate_macro(series_id: str, name: str, unit: str, freq: str, end: date) -> MacroSeries:
    rng = random.Random(_seed_for(f"macro:{series_id}"))
    anchors = {
        "repo_rate": (6.5, 0.10), "cpi_yoy": (5.2, 0.45), "gdp_yoy": (6.8, 0.55),
        "usdinr": (83.5, 0.35), "gsec_10y": (7.05, 0.12), "crude_brent": (82.0, 3.0),
    }
    base, noise = anchors.get(series_id, (100.0, 2.0))
    n = {"daily": 260, "monthly": 60, "quarterly": 20}.get(freq, 60)
    step = {"daily": 1, "monthly": 30, "quarterly": 91}.get(freq, 30)

    points: list[MacroPoint] = []
    value = base
    for i in range(n):
        d = end - timedelta(days=step * (n - 1 - i))
        value = value + rng.gauss(0.0, noise) * 0.25 + (base - value) * 0.05
        points.append(MacroPoint(d=d, value=round(value, 3)))
    return MacroSeries(
        series_id=series_id, name=name, unit=unit, freq=freq,
        points=points, source="synthetic",
    )


def generate_events(symbols: list[str], end: date, count: int = 24) -> list[CorporateEvent]:
    rng = random.Random(_seed_for(f"events:{end}"))
    out: list[CorporateEvent] = []
    for i in range(count):
        sym = symbols[i % len(symbols)] if symbols else "RELIANCE"
        offset = rng.randint(-80, 40)
        d = end + timedelta(days=offset)
        kind = rng.choice([EventType.EARNINGS, EventType.DIVIDEND, EventType.BUYBACK])
        ev = CorporateEvent(
            symbol=sym, event_type=kind, event_date=d, is_upcoming=offset > 0,
            headline=f"{sym} {kind.value} ({'scheduled' if offset > 0 else 'reported'})",
        )
        if kind is EventType.EARNINGS and offset <= 0:
            est = round(rng.uniform(8.0, 40.0), 2)
            ev.eps_estimate = est
            ev.eps_actual = round(est * rng.uniform(0.88, 1.15), 2)
        elif kind is EventType.DIVIDEND:
            ev.dividend_amount = round(rng.uniform(2.0, 25.0), 2)
        else:
            ev.buyback_value = round(rng.uniform(5e8, 8e10), 0)
        out.append(ev)
    return out


def generate_news(end: date, count: int = 30) -> list[NewsArticle]:
    rng = random.Random(_seed_for(f"news:{end}"))
    templates = [
        ("RBI holds repo rate steady at {r}%, flags food inflation risk", ["BANKING", "FINANCIAL_SERVICES"]),
        ("FII inflows turn positive for the third straight session", ["BANKING", "IT"]),
        ("IT majors guide cautiously as US discretionary spend stays soft", ["IT"]),
        ("Capital goods order book at multi-year high on infra push", ["CAPITAL_GOODS"]),
        ("Crude slips below ${c}/bbl, easing import bill concerns", ["ENERGY", "AUTO"]),
        ("Rupee weakens past {f} against the dollar", ["IT", "PHARMA"]),
        ("Auto volumes beat estimates on rural demand recovery", ["AUTO"]),
        ("Metal stocks rally on China stimulus expectations", ["METAL"]),
        ("Pharma exporter flags USFDA observation at key facility", ["PHARMA"]),
        ("FMCG margins expand as input costs moderate", ["FMCG"]),
    ]
    out: list[NewsArticle] = []
    for i in range(count):
        tmpl, sectors = templates[i % len(templates)]
        title = tmpl.format(
            r=round(rng.uniform(6.0, 6.75), 2),
            c=round(rng.uniform(70, 92), 1),
            f=round(rng.uniform(82, 85), 2),
        )
        out.append(
            NewsArticle(
                title=title,
                summary=f"Synthetic offline article #{i + 1} for pipeline demonstration.",
                url=None,
                source="synthetic",
                published_at=None,
                sectors=sectors,
            )
        )
    return out


def sector_profile(sector: str) -> dict[str, Any]:
    """Per-sector drift/vol so rotation and breadth have something to detect."""
    profiles = {
        "BANKING":        {"drift": 0.14, "vol": 0.24},
        "IT":             {"drift": 0.02, "vol": 0.26},
        "AUTO":           {"drift": 0.16, "vol": 0.28},
        "PHARMA":         {"drift": 0.09, "vol": 0.22},
        "FMCG":           {"drift": 0.07, "vol": 0.16},
        "METAL":          {"drift": 0.05, "vol": 0.34},
        "ENERGY":         {"drift": 0.11, "vol": 0.25},
        "CAPITAL_GOODS":  {"drift": 0.22, "vol": 0.30},
        "REALTY":         {"drift": 0.18, "vol": 0.36},
        "FINANCIAL_SERVICES": {"drift": 0.12, "vol": 0.26},
    }
    return profiles.get(sector, {"drift": 0.10, "vol": 0.24})
