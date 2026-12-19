"""Narrative & Claim Tracker -- Sections 19, 21.

B5 (narrative consistency), B6 (guidance tracker), C1 (capex commentary)
locate the most recent investor presentation / earnings-call transcript
filed on BSE (documents/investor_communication.py) and find the page/
snippet discussing guidance, capex, and key operating metrics.

This is NOT full claim extraction/verification (turning "we expect capacity
to reach X by FY27" into a structured, dated, trackable claim record with a
status like Confirmed/Delayed) -- that requires comparing language across
multiple quarters' documents and is a materially bigger NLP task than
locating a passage. What this gives instead: a real, dated document and the
exact page where guidance/capex/metrics are discussed, for an analyst to
read and track by hand.
"""
from agents.base import document_signal

AGENT_NAME = "narrative"


def run(company_name: str, symbol: str) -> dict:
    from documents.investor_communication import deep_scan, SECTION_KEYWORDS

    scan_result = deep_scan(company_name)
    signals = [document_signal(rule_id, scan_result, SECTION_KEYWORDS, doc_label="Investor Presentation/Transcript")
               for rule_id in ["B5", "B6", "C1"]]

    status = "data_unavailable" if all(s["status"] == "data_unavailable" for s in signals) else "partial"
    return {"agent": AGENT_NAME, "company": company_name, "symbol": symbol, "status": status, "signals": signals}
