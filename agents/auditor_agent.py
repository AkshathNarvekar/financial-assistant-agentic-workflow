"""Auditor Agent -- Section 16.

C3 (Auditor Rotation) runs on real BSE data: BSE happens to file statutory/
cost/secretarial auditor appointments and resignations under the same
"Change in Directorate" announcement subcategory as director/KMP changes
(verified against Pricol's real filing history), so the same headline
classifier from analysis/governance_events.py is reused here, filtered to
headlines that mention "auditor".

C4 (Key Audit Matters) is located automatically in the Annual Report via
documents/annual_report.py (cached, so this doesn't re-download/re-scan on
every call) -- never auto-summarized or classified, since the auditor's own
wording should be read verbatim (Section 16's "preserve the auditor's context").
"""
from __future__ import annotations

import datetime as dt

from data.ingestion import bse_client
from data.source_registry import build_manual_verification_link
from analysis.governance_events import classify_kmp_headline
from agents.base import get_rule, unavailable_signal, annual_report_signal, SEVERITY_LABEL

AGENT_NAME = "auditor"


def _evaluate_c3(scrip: str) -> dict:
    rule = get_rule("C3")
    to_date = dt.date.today()
    from_date = to_date - dt.timedelta(days=5 * 365)
    rows = bse_client.get_announcements_range(scrip, from_date, to_date)
    rows = [r for r in rows if bse_client.classify_event(r.get("CATEGORYNAME"), r.get("SUBCATNAME")) == "Management change"]

    auditor_events = []
    for row in rows:
        h = row.get("HEADLINE") or row.get("NEWSSUB") or ""
        if "auditor" in h.lower():
            cls = classify_kmp_headline(h)
            auditor_events.append({"date": (row.get("NEWS_DT") or "")[:10], "headline": h,
                                    "action": cls["action"], "row": row})

    midterm_resignations = [e for e in auditor_events if e["action"] == "exit"]
    return {
        "signal_id": "C3", "name": rule["name"], "category": "C",
        "severity": SEVERITY_LABEL["C"],
        "status": "triggered" if midterm_resignations else "not_triggered",
        "observation": f"{len(auditor_events)} auditor-related filing(s) found in 5 years of BSE announcements; {len(midterm_resignations)} read as a resignation/cessation.",
        "calculation": {"auditor_events": [{"date": e["date"], "headline": e["headline"], "action": e["action"]} for e in auditor_events]},
        "threshold": rule["threshold"],
        "confidence": "medium",
        "evidence": [bse_client.evidence_from_row(e["row"]) for e in auditor_events],
    }


def run(company_name: str, symbol: str) -> dict:
    scrip_match = bse_client.search_scrip_code(company_name)
    scrip = scrip_match["scrip_code"] if scrip_match else None

    signals = []
    if scrip:
        signals.append(_evaluate_c3(scrip))
    else:
        signals.append(unavailable_signal("C3", "No BSE scrip code resolved for this company.",
                                           build_manual_verification_link("company", company_name)))

    from documents.annual_report import deep_scan as ar_deep_scan
    ar_result = ar_deep_scan(company_name)
    signals.append(annual_report_signal("C4", ar_result))

    statuses = {s["status"] for s in signals}
    overall = "complete" if statuses <= {"triggered", "not_triggered"} else "partial"
    return {"agent": AGENT_NAME, "company": company_name, "symbol": symbol, "status": overall,
            "bse_scrip_code": scrip, "signals": signals}
