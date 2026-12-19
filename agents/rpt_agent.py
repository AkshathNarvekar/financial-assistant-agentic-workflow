"""Related-Party Transactions Agent -- Section 14.

B1's RPT note lives in the Annual Report -- scanned automatically via
documents/annual_report.py (cached, so repeated calls don't re-scan) and
returned as manual_verification_required with a real page/snippet, never
an auto-parsed rupee figure (RPT table layouts vary too much between
companies to trust a regex-extracted number).
"""
from agents.base import annual_report_signal

AGENT_NAME = "rpt"


def run(company_name: str, symbol: str) -> dict:
    from documents.annual_report import deep_scan
    ar_result = deep_scan(company_name)
    signal = annual_report_signal("B1", ar_result)

    return {
        "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
        "status": "partial" if signal["status"] == "data_unavailable" else "complete",
        "signals": [signal],
    }
