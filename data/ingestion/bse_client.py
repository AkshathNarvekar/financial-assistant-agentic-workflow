"""BSE India data connector.

Verified against BSE's own public JSON endpoints (the same ones bseindia.com
itself calls) with a normal browser User-Agent and Referer header -- no
authentication bypass, no CAPTCHA solving, no anti-bot evasion. NSE's
equivalent endpoints returned a hard 403 (Akamai bot-protection) from this
environment even on a fresh session with realistic headers; that is treated
as a real access control, not a header-tuning problem, and is NOT attempted
further (see config/sources.yaml note on `nse`).

BSE limits the announcements endpoint to a 1-month date range per call, so
get_announcements_range() chunks a longer request into <=28-day windows,
throttling between calls and caching each window to disk (same pattern as
data/ingestion/fmp_client.py) so repeat runs don't re-hit the API.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Optional

import requests
import yaml

with open("config/settings.yaml") as f:
    _SETTINGS = yaml.safe_load(f)

CACHE_DIR = Path(_SETTINGS["cache"]["directory"]) / "bse"
CACHE_TTL_SECONDS = _SETTINGS["cache"]["ttl_hours"] * 3600
MIN_REQUEST_INTERVAL = max(_SETTINGS["http"]["min_request_interval_seconds"], 0.5)
TIMEOUT = _SETTINGS["http"]["request_timeout_seconds"]

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.bseindia.com/",
}

_last_request_ts = 0.0


def _throttle():
    global _last_request_ts
    elapsed = time.time() - _last_request_ts
    if elapsed < MIN_REQUEST_INTERVAL:
        time.sleep(MIN_REQUEST_INTERVAL - elapsed)
    _last_request_ts = time.time()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()}.json"


def _cached_get(url: str, params: dict, ttl: int = CACHE_TTL_SECONDS) -> Optional[dict]:
    cache_key = url + json.dumps(params, sort_keys=True)
    cache_file = _cache_path(cache_key)
    if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < ttl:
        try:
            return json.loads(cache_file.read_text())
        except json.JSONDecodeError:
            pass

    _throttle()
    try:
        r = requests.get(url, headers=_HEADERS, params=params, timeout=TIMEOUT)
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None
    try:
        data = r.json()
    except ValueError:
        return None

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data))
    return data


def search_scrip_code(company_name: str) -> Optional[dict]:
    """Returns {'scrip_code','symbol','isin','name'} for the best match, or
    None if BSE's search returns nothing. BSE serves this as an HTML
    fragment, not JSON, so it's parsed with a narrow regex against the
    known li/ng-click pattern -- if BSE changes this markup the function
    fails closed (returns None) rather than guessing."""
    _throttle()
    # BSE's fuzzy search reliably matches the core company name but returns
    # nothing when a "Limited"/"Ltd" suffix is included (verified: "PC
    # Jeweller Limited" -> no match, "PC Jeweller" -> match). Strip common
    # suffixes rather than send the query as-is.
    query = re.sub(r"\b(limited|ltd\.?|pvt\.?|private)\b", "", company_name, flags=re.IGNORECASE).strip()
    query = query or company_name

    try:
        r = requests.get(
            "https://api.bseindia.com/BseIndiaAPI/api/PeerSmartSearch/w",
            headers=_HEADERS, params={"Type": "SS", "text": query}, timeout=TIMEOUT,
        )
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return None

    m_click = re.search(r"liclick\('(\d+)','([^']+)'\)", r.text)
    if not m_click:
        return None
    scrip_code, name = m_click.group(1), m_click.group(2)

    symbol, isin = None, None
    m_span = re.search(r"<span>(.*?)</span>", r.text)
    if m_span:
        span_text = re.sub(r"</?strong>", "", m_span.group(1))
        parts = [p for p in span_text.split("&nbsp;") if p]
        if len(parts) >= 2:
            symbol = parts[0] or None
            isin = next((p for p in parts if re.fullmatch(r"[A-Z0-9]{12}", p)), None)

    return {"scrip_code": scrip_code, "name": name, "symbol": symbol, "isin": isin}


def get_announcements(scrip_code: str, from_date: dt.date, to_date: dt.date) -> list[dict]:
    """Single call, must be <=1 month per BSE's own API restriction."""
    if (to_date - from_date).days > 28:
        raise ValueError("BSE's announcements API rejects ranges over ~1 month; use get_announcements_range().")
    data = _cached_get(
        "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w",
        {"pageno": 1, "strCat": -1, "strPrevDate": from_date.strftime("%Y%m%d"),
         "strScrip": scrip_code, "strSearch": "P", "strToDate": to_date.strftime("%Y%m%d"),
         "strType": "C", "subcategory": -1},
    )
    if not data or "Table" not in data:
        return []
    return data["Table"]


def get_announcements_range(scrip_code: str, from_date: dt.date, to_date: dt.date,
                             max_windows: int = 200) -> list[dict]:
    """Chunks a multi-year request into <=28-day windows. Each window is
    cached independently, so a repeat call (e.g. extending an existing
    history scan) mostly hits disk, not the network."""
    results = []
    window_end = to_date
    windows_fetched = 0
    while window_end >= from_date and windows_fetched < max_windows:
        window_start = max(from_date, window_end - dt.timedelta(days=28))
        results.extend(get_announcements(scrip_code, window_start, window_end))
        window_end = window_start - dt.timedelta(days=1)
        windows_fetched += 1
    # de-duplicate (windows can overlap by construction at the boundary day)
    seen = set()
    deduped = []
    for row in results:
        key = row.get("NEWSID")
        if key and key not in seen:
            seen.add(key)
            deduped.append(row)
    return sorted(deduped, key=lambda r: r.get("NEWS_DT", ""), reverse=True)


def pdf_url(attachment_name: str) -> str:
    """BSE serves recent filings under AttachLive and older ones under
    AttachHis; AttachHis has been reliable for both in testing, so it's
    used as the canonical link (BSE redirects/serves consistently)."""
    return f"https://www.bseindia.com/xml-data/corpfiling/AttachHis/{attachment_name}"


# BSE's own CATEGORYNAME/SUBCATNAME values, mapped to the Section 18 event
# vocabulary. Built from actually-observed values (see conversation), not
# guessed -- unmapped combinations fall through to "Other" rather than being
# silently dropped.
EVENT_TYPE_MAP = {
    ("Board Meeting", "Board Meeting"): "Board meeting",
    ("Board Meeting", "Outcome of Board Meeting"): "Board meeting",
    ("Result", "Financial Results"): "Financial results",
    ("Company Update", "Allotment of Equity Shares"): "Preferential allotment / warrant conversion",
    ("Company Update", "Issue of Securities"): "Fund raising",
    ("Company Update", "Change in Directorate"): "Management change",
    ("Company Update", "Change in Management"): "Management change",
    ("Company Update", "Acquisition"): "Acquisition",
    ("Company Update", "Amendments to Memorandum & Articles of Association"): "Corporate action",
    ("Company Update", "Monitoring Agency Report"): "Debt / monitoring agency report",
    ("Company Update", "Reg. 32 (1), (3) - Statement of Deviation & Variation"): "Debt / fund utilization deviation",
    ("Company Update", "Memorandum of Understanding /Agreements"): "Order win / agreement",
    ("Insider Trading / SAST", "Disclosures under Reg. 29(1) of SEBI (SAST) Regulations, 2011"): "Substantial acquisition disclosure",
    ("Insider Trading / SAST", "Disclosures under Reg. 29(2) of SEBI (SAST) Regulations, 2011"): "Substantial acquisition disclosure",
    ("Insider Trading / SAST", "Closure of Trading Window"): "Regulatory notice",
    ("AGM/EGM", "AGM"): "Corporate action",
    ("AGM/EGM", "Postal Ballot"): "Corporate action",
    ("Others", "Reg. 34 (1) Annual Report"): "Annual report filed",
    ("Others", "Business Responsibility and Sustainability Reporting (BRSR)"): "Regulatory notice",
    ("Company Update", "Credit Rating"): "Credit rating action",
}


def classify_event(category: str, subcategory: str) -> str:
    return EVENT_TYPE_MAP.get((category, subcategory), "Other")


def evidence_from_row(row: dict) -> dict:
    """Standard evidence-dict shape for a BSE announcement row, used by
    every agent that cites BSE filings (governance/auditor/promoter/
    announcements) so DB provenance persistence (source_key) and UI
    rendering stay consistent."""
    return {
        "source_key": "bse",
        "source_name": "BSE India Corporate Filing",
        "source_type": "exchange",
        "document_title": row.get("HEADLINE") or row.get("NEWSSUB"),
        "document_date": (row.get("NEWS_DT") or "")[:10],
        "url": pdf_url(row["ATTACHMENTNAME"]) if row.get("ATTACHMENTNAME") else None,
        "label": "Open Filing (PDF) ↗",
    }
