"""screener.in shareholding-pattern connector -- covers A2 (promoter holding
changes), the one rule this build could not get from FMP, BSE, or NSE
(BSE's announcement feed doesn't carry this filing type; NSE is blocked;
BSE's own shareholding-pattern page is a client-rendered app whose API
isn't visible without browser dev tools -- all checked directly, not
assumed).

screener.in serves the quarterly Promoters/FIIs/DIIs/Public breakdown as
plain server-rendered HTML (verified: no anti-bot block, robots.txt allows
the /company/<SYMBOL>/ path used here), so this is a legitimate scrape, not
a bypass of any access control. It is a data aggregator, not the original
regulatory filing -- treated as Tier 2/secondary, same as FMP, with the
screener.in page linked as the citable source.

Pledge % (A3) is NOT surfaced by screener.in at this level (checked two
real companies, zero mentions in either page) -- still data_unavailable.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Optional

import requests
import yaml
from bs4 import BeautifulSoup

with open("config/settings.yaml") as f:
    _SETTINGS = yaml.safe_load(f)

CACHE_DIR = Path(_SETTINGS["cache"]["directory"]) / "screener"
CACHE_TTL_SECONDS = _SETTINGS["cache"]["ttl_hours"] * 3600
MIN_REQUEST_INTERVAL = max(_SETTINGS["http"]["min_request_interval_seconds"], 0.5)
TIMEOUT = _SETTINGS["http"]["request_timeout_seconds"]

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
}

_last_request_ts = 0.0


def _throttle():
    global _last_request_ts
    elapsed = time.time() - _last_request_ts
    if elapsed < MIN_REQUEST_INTERVAL:
        time.sleep(MIN_REQUEST_INTERVAL - elapsed)
    _last_request_ts = time.time()


def _cache_path(symbol: str) -> Path:
    return CACHE_DIR / f"{hashlib.sha256(symbol.encode()).hexdigest()}.html"


def _fetch_html(symbol: str) -> Optional[str]:
    """`symbol` is the NSE/BSE trading symbol (e.g. PCJEWELLER, PRICOLLTD),
    which is also screener.in's URL slug for most listings."""
    cache_file = _cache_path(symbol)
    if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < CACHE_TTL_SECONDS:
        return cache_file.read_text()

    _throttle()
    try:
        r = requests.get(f"https://www.screener.in/company/{symbol}/", headers=_HEADERS, timeout=TIMEOUT)
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(r.text)
    return r.text


def get_quarterly_shareholding(symbol: str) -> Optional[dict]:
    """Returns {"quarters": [...], "promoters_pct": [...], "fii_pct": [...],
    "dii_pct": [...], "public_pct": [...]} newest-last (matches the table's
    left-to-right chronological order), or None if the page/table wasn't
    found."""
    html = _fetch_html(symbol.upper().replace(".NS", "").replace(".BO", ""))
    if not html:
        return None

    soup = BeautifulSoup(html, "html.parser")
    shp_div = soup.find("div", id="quarterly-shp")
    if not shp_div:
        return None

    table = shp_div.find("table")
    if not table:
        return None

    header_cells = table.find("thead").find_all("th")
    quarters = [th.get_text(strip=True) for th in header_cells[1:]]

    series = {}
    label_map = {"promoters": "promoters_pct", "fiis": "fii_pct", "diis": "dii_pct", "public": "public_pct"}
    # Iterating every row and relying on the label_map match (below) to skip
    # non-matching rows (e.g. the "No. of Shareholders" summary row) is more
    # robust than filtering by CSS class here -- BeautifulSoup's class_
    # lambda filter behaves inconsistently depending on whether the tag has
    # other classes (verified: silently dropped the FIIs/Public rows, which
    # have class=[], while keeping Promoters/DIIs, which have class=['stripe']).
    for row in table.find("tbody").find_all("tr"):
        cells = row.find_all("td")
        if not cells:
            continue
        label = cells[0].get_text(strip=True).lower().replace("+", "").strip()
        key = next((v for k, v in label_map.items() if k.rstrip("s") in label), None)
        if not key:
            continue
        values = []
        for td in cells[1:]:
            txt = td.get_text(strip=True).replace("%", "")
            try:
                values.append(float(txt))
            except ValueError:
                values.append(None)
        series[key] = values

    if "promoters_pct" not in series:
        return None

    return {
        "quarters": quarters,
        "promoters_pct": series.get("promoters_pct", []),
        "fii_pct": series.get("fii_pct", []),
        "dii_pct": series.get("dii_pct", []),
        "public_pct": series.get("public_pct", []),
        "source_url": f"https://www.screener.in/company/{symbol.upper().replace('.NS', '').replace('.BO', '')}/",
    }
