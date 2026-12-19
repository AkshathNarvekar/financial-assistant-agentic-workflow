"""Best-effort Annual Report note-locator -- Phase 2 of the pasted data-
coverage spec (contingent liabilities, CWIP, RPT, employee cost).

Deliberately NOT a numeric extractor: it finds the PAGE and a text snippet
around a note-section heading, and returns that as
manual_verification_required evidence for an analyst to read and confirm.
It never parses out and auto-triggers an exact rupee figure from free-form
PDF text -- that would be exactly the kind of unverified inference the
project's "Evidence > inference" principle warns against, especially given
how inconsistent Indian annual-report table layouts are between companies.

Runs automatically as part of the default screening (per-agent "deep scan"
buttons were removed). A full-document scan of a ~200+ page annual report
takes ~15-25s with pdfplumber, so results are cached to disk keyed by the
filing's own attachment id (a filed annual report never changes, so this
cache has no TTL) AND memoized in-process for the lifetime of one Python
process, so four agents each asking about the same company's annual report
within one screening run triggers exactly one scan, not four.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

import pdfplumber
import requests

from data.ingestion import bse_client

CACHE_DIR = Path("data/cache/annual_reports")
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.bseindia.com/",
}

# rule_id -> (label, [heading keywords to search for, case-insensitive])
SECTION_KEYWORDS = {
    "A4": ("Contingent Liabilities", ["contingent liabilit"]),
    "B7": ("Capital Work-in-Progress (CWIP)", ["capital work-in-progress", "capital work in progress", r"\bcwip\b"]),
    "B1": ("Related Party Transactions", ["related part"]),
    "C7": ("Employee Benefit Expense", ["employee benefit expense", "employee benefits expense"]),
    "B3": ("Statutory Dues", ["micro and small enterprise", "statutory dues", "msmed act"]),
    "C4": ("Key Audit Matters", ["key audit matter"]),
    "B4": ("Litigation / Material Regulatory Orders", ["material order", "penalty imposed", "material litigation",
                                                          "pending litigation", "show cause notice"]),
    "A5": ("Debt Restructuring / Lender Classification", ["one time settlement", "one-time settlement",
                                                             "corporate debt restructuring", "sma-1", "sma-2",
                                                             "special mention account", "debt restructuring"]),
}

_MEMO: dict[str, dict] = {}


def find_latest_annual_report(company_name: str) -> Optional[dict]:
    scrip_match = bse_client.search_scrip_code(company_name)
    if not scrip_match:
        return None
    scrip = scrip_match["scrip_code"]

    import datetime as dt
    rows = bse_client.get_announcements_range(scrip, dt.date.today() - dt.timedelta(days=3 * 365), dt.date.today())
    ar_rows = [r for r in rows if bse_client.classify_event(r.get("CATEGORYNAME"), r.get("SUBCATNAME")) == "Annual report filed"]
    if not ar_rows:
        return None

    latest = sorted(ar_rows, key=lambda r: r.get("NEWS_DT", ""), reverse=True)[0]
    return {
        "scrip_code": scrip,
        "title": latest.get("HEADLINE") or latest.get("NEWSSUB"),
        "date": (latest.get("NEWS_DT") or "")[:10],
        "url": bse_client.pdf_url(latest["ATTACHMENTNAME"]),
        "attachment_name": latest["ATTACHMENTNAME"],
    }


def _download(url: str, cache_key: str) -> Optional[Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{hashlib.sha256(cache_key.encode()).hexdigest()}.pdf"
    if path.exists():
        return path
    try:
        r = requests.get(url, headers=_HEADERS, timeout=60)
    except requests.RequestException:
        return None
    if r.status_code != 200 or not r.content:
        return None
    path.write_bytes(r.content)
    return path


def _snippet(text: str, keyword_patterns: list[str], context_chars: int = 300) -> Optional[str]:
    for pat in keyword_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            start = max(0, m.start() - context_chars // 2)
            end = min(len(text), m.end() + context_chars)
            return text[start:end].strip()
    return None


def _scan_cache_path(attachment_name: str) -> Path:
    return CACHE_DIR / f"scan_{hashlib.sha256(attachment_name.encode()).hexdigest()}.json"


def scan_annual_report(pdf_path: Path) -> dict:
    """Single pass over every page, checking all rule keyword sets at once
    (this is what keeps a 221-page document to ~20s instead of 20s per
    rule). Returns {rule_id: [{"page": n, "snippet": str}, ...]}."""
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
    """End-to-end: locate the latest annual report, download (cached), scan
    for note sections (cached -- a filed annual report never changes, and
    this is also memoized in-process so multiple agents scanning the same
    company in one screening run share the one real scan). Returns a dict
    with either an "error" key or "report_meta" + "sections"."""
    if company_name in _MEMO:
        return _MEMO[company_name]

    report = find_latest_annual_report(company_name)
    if not report:
        result = {"error": "Could not locate an Annual Report filing on BSE for this company."}
        _MEMO[company_name] = result
        return result

    scan_cache = _scan_cache_path(report["attachment_name"])
    if scan_cache.exists():
        sections = json.loads(scan_cache.read_text())
        result = {"report_meta": report, "sections": sections}
        _MEMO[company_name] = result
        return result

    pdf_path = _download(report["url"], report["attachment_name"])
    if not pdf_path:
        result = {"error": "Found the Annual Report filing but could not download the PDF."}
        _MEMO[company_name] = result
        return result

    sections = scan_annual_report(pdf_path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scan_cache.write_text(json.dumps(sections))

    result = {"report_meta": report, "sections": sections}
    _MEMO[company_name] = result
    return result
