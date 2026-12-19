"""Financial Agent -- Section 12.

S2, A1, B8, C2 run on real FMP standardized-statement data. A4 (contingent
liabilities), A5 (debt restructuring), B7 (CWIP), C7 (employee cost) aren't
in FMP's data, but their note sections live in the Annual Report -- scanned
automatically via documents/annual_report.py (results cached, so this
doesn't re-download/re-scan on every call) rather than left
data_unavailable. B2 (rating-agency non-cooperation) locates BSE's own
"Credit Rating" announcement subcategory (verified real for Pricol -- a
short 1-2 page rating letter) and extracts the actual letter text as
evidence.
"""
from __future__ import annotations

import datetime as dt

from data.ingestion import fmp_client, bse_client
from data.source_registry import build_manual_verification_link, fmp_provenance
from analysis.financial_metrics import (
    cfo_pat_divergence, other_income_pat_proxy, working_capital_signal,
    quarterly_vs_annual_reconciliation,
)
from analysis.rating_metrics import extract_rating_letter_text
from agents.base import get_rule, unavailable_signal, manual_verification_signal, annual_report_signal, SEVERITY_LABEL

AGENT_NAME = "financial"

UNAVAILABLE_RULES = ["A4", "A5", "B2", "B7", "C7"]
IMPLEMENTED_RULES = ["S2", "A1", "B8", "C2"]


def _fmp_evidence(symbol: str, title: str, extra: dict) -> list[dict]:
    return [{**fmp_provenance(title, url=fmp_client.source_url("", symbol)), **extra}]


def _evaluate_b2_rating(company_name: str) -> dict:
    rule = get_rule("B2")
    scrip_match = bse_client.search_scrip_code(company_name)
    if not scrip_match:
        return unavailable_signal("B2", "No BSE scrip code resolved for this company.",
                                   build_manual_verification_link("rating_agency", company_name))

    to_date = dt.date.today()
    from_date = to_date - dt.timedelta(days=730)
    rows = bse_client.get_announcements_range(scrip_match["scrip_code"], from_date, to_date)
    rating_rows = [r for r in rows if r.get("SUBCATNAME") == "Credit Rating"]

    if not rating_rows:
        return unavailable_signal(
            "B2", "No 'Credit Rating' filings found on BSE in the last 24 months for this company.",
            build_manual_verification_link("rating_agency", company_name),
        )

    latest = sorted(rating_rows, key=lambda r: r.get("NEWS_DT", ""), reverse=True)[0]
    url = bse_client.pdf_url(latest["ATTACHMENTNAME"])
    snippet = extract_rating_letter_text(url)

    evidence = [{
        "source_name": "BSE India Credit Rating Filing", "source_key": "bse",
        "document_title": latest.get("HEADLINE") or latest.get("NEWSSUB"),
        "document_date": (latest.get("NEWS_DT") or "")[:10], "url": url,
        "label": "Open Rating Letter (PDF) ↗",
    }]
    return manual_verification_signal(
        "B2",
        f"Most recent credit-rating filing found ({(latest.get('NEWS_DT') or '')[:10]}, {len(rating_rows)} total in 24 months). "
        f"Read the extracted text / linked letter to check for an INC (Issuer Not Cooperating) tag or a downgrade below BBB-.",
        evidence,
        extracted={"letter_text": snippet} if snippet else {"note": "Could not extract text from the rating letter; open the PDF directly."},
    )


def run(company_name: str, symbol: str) -> dict:
    signals = []

    cash_flow = fmp_client.cash_flow(symbol, limit=5)
    income = fmp_client.income_statement(symbol, limit=5)
    quarterly_income = fmp_client.income_statement(symbol, period="quarter", limit=8)
    ratios = fmp_client.ratios(symbol, limit=6)
    growth = fmp_client.financial_growth(symbol, limit=2)

    # S2 -- Cross-Check vs Filings (quarterly sum vs audited annual)
    rule = get_rule("S2")
    if income and quarterly_income:
        result = quarterly_vs_annual_reconciliation(quarterly_income, income)
        if result["status"] == "data_unavailable":
            observation = result.get("reason")
        elif "revenue_variance_pct" not in result:
            # Rule condition not met: audited annual figure was not below the
            # sum of quarters, so the workbook says this rule doesn't apply
            # for this fiscal year -- not the same thing as "no variance".
            observation = (
                f"FY {result.get('fiscal_year_end')}: audited annual revenue/PAT is not below the sum of the four "
                f"quarters (revenue {result.get('sum_of_quarters_revenue')} vs annual {result.get('annual_revenue')}; "
                f"PAT {result.get('sum_of_quarters_pat')} vs annual {result.get('annual_pat')}) -- "
                f"rule condition not met, not evaluated this year."
            )
        else:
            observation = (
                f"FY {result.get('fiscal_year_end')}: sum(Q1-Q4) revenue {result.get('sum_of_quarters_revenue')} vs "
                f"annual {result.get('annual_revenue')} ({result.get('revenue_variance_pct')}% variance); "
                f"sum(Q1-Q4) PAT {result.get('sum_of_quarters_pat')} vs annual {result.get('annual_pat')} "
                f"({result.get('pat_variance_pct')}% variance)"
            )
        signals.append({
            "signal_id": "S2", "name": rule["name"], "category": "S",
            "severity": SEVERITY_LABEL["S"],
            "status": result["status"],
            "observation": observation,
            "calculation": result,
            "threshold": rule["threshold"],
            "confidence": "high" if result["status"] != "data_unavailable" else None,
            "evidence": _fmp_evidence(symbol, "Quarterly vs Annual Income Statement", {"page": None}) if result["status"] != "data_unavailable" else [],
        })
    else:
        signals.append(unavailable_signal("S2", "FMP returned insufficient quarterly/annual income-statement data for this symbol",
                                           build_manual_verification_link("company", company_name)))

    # A1 -- CFO less than PAT
    rule = get_rule("A1")
    if cash_flow:
        result = cfo_pat_divergence(cash_flow)
        signals.append({
            "signal_id": "A1", "name": rule["name"], "category": "A",
            "severity": SEVERITY_LABEL["A"],
            "status": result["status"],
            "observation": (
                f"CFO negative while PAT positive in {result.get('negative_cfo_positive_pat_years', 0)} "
                f"of last {result.get('years_evaluated', 0)} years; cumulative CFO/PAT = "
                f"{result.get('cumulative_cfo_pat_ratio')}"
            ) if result["status"] != "data_unavailable" else result.get("reason"),
            "calculation": result,
            "threshold": rule["threshold"],
            "confidence": "high" if result["status"] != "data_unavailable" else None,
            "evidence": _fmp_evidence(symbol, "Cash Flow Statement (annual)", {"page": None}) if result["status"] != "data_unavailable" else [],
        })
    else:
        signals.append(unavailable_signal("A1", "FMP returned no cash-flow-statement data for this symbol",
                                           build_manual_verification_link("company", company_name)))

    # B8 -- Other income as % of PAT (proxy)
    rule = get_rule("B8")
    if income:
        result = other_income_pat_proxy(income)
        signals.append({
            "signal_id": "B8", "name": rule["name"], "category": "B",
            "severity": SEVERITY_LABEL["B"],
            "status": result["status"],
            "observation": "Approximated from FMP's totalOtherIncomeExpensesNet -- verify against the exact P&L 'Other Income' line." if result["status"] != "data_unavailable" else result.get("reason"),
            "calculation": result,
            "threshold": rule["threshold"],
            "confidence": "low" if result["status"] != "data_unavailable" else None,  # proxy metric -> low confidence by construction
            "evidence": _fmp_evidence(symbol, "Income Statement (annual)", {"page": None}) if result["status"] != "data_unavailable" else [],
        })
    else:
        signals.append(unavailable_signal("B8", "FMP returned no income-statement data for this symbol",
                                           build_manual_verification_link("company", company_name)))

    # C2 -- CCC & Working Capital
    rule = get_rule("C2")
    if ratios:
        result = working_capital_signal(ratios, growth or [])
        signals.append({
            "signal_id": "C2", "name": rule["name"], "category": "C",
            "severity": SEVERITY_LABEL["C"],
            "status": result["status"],
            "observation": (
                f"CCC {result.get('current_ccc')} vs 3y baseline {result.get('ccc_3y_baseline_avg')}; "
                f"receivables/revenue growth ratio: {result.get('receivables_growth_vs_revenue_growth')}"
            ) if result["status"] != "data_unavailable" else result.get("reason"),
            "calculation": result,
            "threshold": rule["threshold"],
            "confidence": "medium" if result["status"] != "data_unavailable" else None,
            "evidence": _fmp_evidence(symbol, "Financial Ratios (annual)", {"page": None}) if result["status"] != "data_unavailable" else [],
        })
    else:
        signals.append(unavailable_signal("C2", "FMP returned no ratios data for this symbol",
                                           build_manual_verification_link("company", company_name)))

    # A4, A5, B7, C7 -- not in FMP's standardized data, but their note
    # sections live in the Annual Report, which is scanned automatically
    # (results cached -- see documents/annual_report.py) rather than left
    # data_unavailable outright.
    from documents.annual_report import deep_scan as ar_deep_scan
    ar_result = ar_deep_scan(company_name)
    for rule_id in ["A4", "A5", "B7", "C7"]:
        signals.append(annual_report_signal(rule_id, ar_result))

    # B2 -- BSE files credit-rating letters under a dedicated "Credit
    # Rating" subcategory (verified real for Pricol); scan for it, and if
    # found, extract the short letter's actual text as evidence (these are
    # 1-2 page letters, not 200-page filings, so a live per-signal fetch is
    # fast and doesn't need the same caching treatment as the annual report).
    signals.append(_evaluate_b2_rating(company_name))

    return {
        "agent": AGENT_NAME,
        "company": company_name,
        "symbol": symbol,
        "status": "partial" if any(s["status"] == "data_unavailable" for s in signals) else "complete",
        "implemented_rules": IMPLEMENTED_RULES,
        "unavailable_rules": UNAVAILABLE_RULES,
        "signals": signals,
    }
