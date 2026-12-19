"""Corporate Announcement Agent -- Section 18.

Real data from BSE's own announcements feed (data/ingestion/bse_client.py).
NSE's equivalent endpoint is blocked by Akamai bot-protection from this
environment (confirmed 403, not attempted further -- see config/sources.yaml).
If a company has no BSE listing/scrip code, this honestly reports
data_unavailable rather than guessing.
"""
from __future__ import annotations

import datetime as dt

from data.ingestion import bse_client
from data.source_registry import build_manual_verification_link

AGENT_NAME = "announcements"

DEFAULT_LOOKBACK_DAYS = 365


def _event_from_row(row: dict) -> dict:
    event_type = bse_client.classify_event(row.get("CATEGORYNAME"), row.get("SUBCATNAME"))
    return {
        "event_id": row.get("NEWSID"),
        "event_date": (row.get("NEWS_DT") or "")[:10],
        "event_type": event_type,
        "category": row.get("CATEGORYNAME"),
        "subcategory": row.get("SUBCATNAME"),
        "title": row.get("HEADLINE") or row.get("NEWSSUB"),
        "source_url": bse_client.pdf_url(row["ATTACHMENTNAME"]) if row.get("ATTACHMENTNAME") else None,
    }


def run(company_name: str, symbol: str, bse_scrip_code: str = None,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> dict:
    scrip = bse_scrip_code
    if not scrip:
        match = bse_client.search_scrip_code(company_name)
        scrip = match["scrip_code"] if match else None

    if not scrip:
        return {
            "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
            "status": "data_unavailable",
            "reason": "Could not resolve a BSE scrip code for this company name, and NSE's announcement feed is blocked by anti-bot protection from this environment.",
            "events": [],
            "manual_sources": [
                build_manual_verification_link("nse", company_name),
                build_manual_verification_link("bse", company_name),
            ],
        }

    to_date = dt.date.today()
    from_date = to_date - dt.timedelta(days=lookback_days)
    rows = bse_client.get_announcements_range(scrip, from_date, to_date)

    events = [_event_from_row(r) for r in rows]
    return {
        "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
        "status": "complete" if events else "not_triggered",
        "bse_scrip_code": scrip,
        "lookback_days": lookback_days,
        "event_count": len(events),
        "events": events,
        "source": {"source_name": "BSE India Corporate Announcements", "url": f"https://www.bseindia.com/stock-share-price/-/-/-/{scrip}/"},
    }
