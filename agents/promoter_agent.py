"""Promoter Agent -- Section 13.

A2 (promoter holding changes) runs on real quarterly data from screener.in
(data/ingestion/screener_client.py) -- the one source this build found for
it after checking FMP (doesn't have it), BSE's announcement feed (doesn't
carry this filing type), and BSE's own shareholding-pattern page (a
client-rendered app whose API isn't visible without browser dev tools).

A3 (promoter pledge %) is NOT surfaced by screener.in at the level checked
(verified: zero mentions on two real companies' pages) -- still
data_unavailable.

C6 (preferential issue to insiders) and S3 (promoter/director track record)
get real, dated BSE evidence: C6 from "Allotment of Equity Shares"/"Issue of
Securities" announcements (surfaced as manual_verification_required, since
confirming the allottee is actually a promoter/insider and the price was a
discount to market requires reading the linked PDF -- not inferred from the
headline alone). S3 remains data_unavailable (needs SEBI order records, not
scraped in this build).

Adds one signal beyond the 23-rule workbook, PROM-001, for real Reg. 29(1)/
(2) SAST substantial-acquisition disclosures -- valuable ownership-change
evidence that isn't the literal quarterly promoter %, so it's kept as its
own signal rather than mislabeled as A2.
"""
from __future__ import annotations

import datetime as dt

from data.ingestion import bse_client, screener_client
from data.source_registry import build_manual_verification_link
from analysis.promoter_metrics import promoter_holding_change_signal
from agents.base import get_rule, unavailable_signal, manual_verification_signal, insufficient_evidence_signal, SEVERITY_LABEL

AGENT_NAME = "promoter"

ALLOTMENT_SUBCATS = {"Allotment of Equity Shares", "Issue of Securities"}
SAST_CATEGORY = "Insider Trading / SAST"



def run(company_name: str, symbol: str, lookback_days: int = 730) -> dict:
    signals = []
    scrip_match = bse_client.search_scrip_code(company_name)
    scrip = scrip_match["scrip_code"] if scrip_match else None

    # A2 -- real data via screener.in
    rule_a2 = get_rule("A2")
    shareholding = screener_client.get_quarterly_shareholding(symbol)
    if not shareholding:
        signals.append(unavailable_signal("A2", "screener.in returned no shareholding-pattern table for this symbol.",
                                           build_manual_verification_link("bse" if scrip else "nse", company_name)))
    else:
        calc = promoter_holding_change_signal(shareholding)
        evidence = [{"source_name": "Screener.in Shareholding Pattern", "source_key": "screener",
                     "document_title": "Quarterly Shareholding Pattern", "url": shareholding["source_url"],
                     "label": "Open Screener.in ↗"}]
        if calc["status"] == "insufficient_evidence":
            signals.append(insufficient_evidence_signal("A2", calc["reason"], evidence))
        else:
            signals.append({
                "signal_id": "A2", "name": rule_a2["name"], "category": "A", "severity": SEVERITY_LABEL["A"],
                "status": calc["status"],
                "observation": (
                    f"Promoter holding is {calc['current_promoter_holding_pct']}% as of {calc['current_quarter']}. "
                    f"Change over 4 quarters: {calc['change_4q_pp']}pp (threshold: drop > 3pp). "
                    f"Change over 8 quarters: {calc['change_8q_pp']}pp (threshold: drop > 5pp)."
                ),
                "calculation": calc,
                "threshold": rule_a2["threshold"],
                "confidence": "medium",  # secondary-aggregator source, not the primary SEBI filing
                "evidence": evidence,
            })

    # A3 -- not surfaced by any source found so far.
    signals.append(unavailable_signal(
        "A3", "Promoter pledge % is disclosed on the NSE/BSE shareholding pattern filing; not exposed by screener.in at the level checked, and BSE's/NSE's own pages aren't scrapeable in this build.",
        build_manual_verification_link("bse" if scrip else "nse", company_name),
    ))

    if scrip:
        to_date = dt.date.today()
        from_date = to_date - dt.timedelta(days=lookback_days)
        rows = bse_client.get_announcements_range(scrip, from_date, to_date)

        allotment_rows = [r for r in rows if r.get("SUBCATNAME") in ALLOTMENT_SUBCATS]
        rule = get_rule("C6")
        if allotment_rows:
            signals.append(manual_verification_signal(
                "C6",
                f"{len(allotment_rows)} share allotment/securities-issue filing(s) found in the last {lookback_days} days. "
                f"Whether allottees are promoters/insiders and whether pricing was at a discount to market requires reading the linked filing.",
                [bse_client.evidence_from_row(r) for r in allotment_rows],
                extracted={"headlines": [r.get("HEADLINE") or r.get("NEWSSUB") for r in allotment_rows]},
            ))
        else:
            signals.append({
                "signal_id": "C6", "name": rule["name"], "category": "C", "severity": SEVERITY_LABEL["C"],
                "status": "not_triggered",
                "observation": f"No share allotment / securities-issue filings found in the last {lookback_days} days.",
                "threshold": rule["threshold"], "confidence": "medium", "evidence": [],
            })

        sast_rows = [r for r in rows if r.get("CATEGORYNAME") == SAST_CATEGORY]
        signals.append({
            "signal_id": "PROM-001", "name": "Substantial Acquisition Disclosures (SEBI SAST Reg. 29)",
            "status": "triggered" if sast_rows else "not_triggered",
            "observation": (
                f"{len(sast_rows)} Regulation 29(1)/29(2) substantial-acquisition disclosure(s) in the last "
                f"{lookback_days} days -- real disclosed large shareholder transactions, not the quarterly "
                f"promoter % itself. Read the linked filing for the acquirer identity and stake size."
            ),
            "calculation": {"filings": [{"date": (r.get("NEWS_DT") or "")[:10], "headline": r.get("HEADLINE") or r.get("NEWSSUB")} for r in sast_rows]},
            "confidence": "high" if sast_rows else "medium",
            "evidence": [bse_client.evidence_from_row(r) for r in sast_rows],
        })
    else:
        signals.append(unavailable_signal("C6", "No BSE scrip code resolved for this company.", build_manual_verification_link("nse", company_name)))

    signals.append(unavailable_signal("S3", "Promoter/director track record requires SEBI order records; not scraped in this build.",
                                       build_manual_verification_link("sebi", company_name)))

    statuses = {s["status"] for s in signals}
    overall = "complete" if statuses <= {"triggered", "not_triggered"} else "partial"

    return {"agent": AGENT_NAME, "company": company_name, "symbol": symbol, "status": overall,
            "bse_scrip_code": scrip, "signals": signals}
