"""Locates the most recent investor presentation / earnings-call transcript
via BSE (same announcement feed as documents/annual_report.py) and scans it
for guidance/capex/narrative language. Same contract as annual_report.py:
returns a page + text snippet as manual_verification_required evidence,
never an auto-extracted structured claim ("management said X will happen by
Y") -- turning free text into a verified claim record is a much bigger NLP
task than locating the passage, and this build only does the latter.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Optional

import pdfplumber

from data.ingestion import bse_client
from documents.annual_report import _download, _snippet, CACHE_DIR

INVESTOR_DOC_SUBCATS = {"Analyst / Investor Meet", "Investor Presentation", "Earnings Call Transcript", "Meeting Updates"}
INVESTOR_DOC_KEYWORDS_IN_HEADLINE = ["presentation", "concall", "con-call", "conference call", "transcript", "investor call"]

SECTION_KEYWORDS = {
    "B6": ("Guidance / Outlook", ["guidance", "we expect", "we target", "outlook for", "going forward, we",
                                    "on track to achieve", "remains firmly on track"]),
    "C1": ("Capex / Expansion Commentary", ["capex", "capital expenditure", "capacity expansion", "commissioning of",
                                              "new store", "store expansion", "expansion plan", "greenfield", "brownfield"]),
    "B5": ("Narrative / Metrics Discussion", ["order book", "capacity utilization", "capacity utilisation", "ebitda margin",
                                                "turnaround", "deleveraging", "debt-free", "growth strategy"]),
}

_MEMO: dict[str, dict] = {}


def find_latest_investor_doc(company_name: str) -> Optional[dict]:
    scrip_match = bse_client.search_scrip_code(company_name)
    if not scrip_match:
        return None
    scrip = scrip_match["scrip_code"]

    rows = bse_client.get_announcements_range(scrip, dt.date.today() - dt.timedelta(days=365), dt.date.today())
    candidates = [
        r for r in rows
        if r.get("SUBCATNAME") in INVESTOR_DOC_SUBCATS
        or any(kw in (r.get("HEADLINE") or r.get("NEWSSUB") or "").lower() for kw in INVESTOR_DOC_KEYWORDS_IN_HEADLINE)
    ]
    candidates = [r for r in candidates if r.get("ATTACHMENTNAME")]
    if not candidates:
        return None

    latest = sorted(candidates, key=lambda r: r.get("NEWS_DT", ""), reverse=True)[0]
    return {
        "scrip_code": scrip,
        "title": latest.get("HEADLINE") or latest.get("NEWSSUB"),
        "date": (latest.get("NEWS_DT") or "")[:10],
        "url": bse_client.pdf_url(latest["ATTACHMENTNAME"]),
        "attachment_name": latest["ATTACHMENTNAME"],
    }


def _scan_cache_path(attachment_name: str) -> Path:
    return CACHE_DIR / f"invdoc_{hashlib.sha256(attachment_name.encode()).hexdigest()}.json"


def scan_investor_doc(pdf_path: Path) -> dict:
    results = {rule_id: [] for rule_id in SECTION_KEYWORDS}
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if not text:
                continue
            for rule_id, (_, patterns) in SECTION_KEYWORDS.items():
                snippet = _snippet(text, patterns)
                if snippet:
                    results[rule_id].append({"page": page_num, "snippet": snippet})
    return results


def deep_scan(company_name: str) -> dict:
    if company_name in _MEMO:
        return _MEMO[company_name]

    doc = find_latest_investor_doc(company_name)
    if not doc:
        result = {"error": "Could not locate an investor presentation / earnings-call transcript on BSE for this company in the last 12 months."}
        _MEMO[company_name] = result
        return result

    scan_cache = _scan_cache_path(doc["attachment_name"])
    if scan_cache.exists():
        sections = json.loads(scan_cache.read_text())
        result = {"report_meta": doc, "sections": sections}
        _MEMO[company_name] = result
        return result

    pdf_path = _download(doc["url"], doc["attachment_name"])
    if not pdf_path:
        result = {"error": "Found the investor document filing but could not download the PDF."}
        _MEMO[company_name] = result
        return result

    try:
        sections = scan_investor_doc(pdf_path)
    except Exception as e:
        result = {"error": f"Could not parse the investor document PDF: {e}"}
        _MEMO[company_name] = result
        return result

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scan_cache.write_text(json.dumps(sections))
    result = {"report_meta": doc, "sections": sections}
    _MEMO[company_name] = result
    return result
