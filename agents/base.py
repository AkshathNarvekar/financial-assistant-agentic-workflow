"""Shared helpers for every agent: rule lookup and the unadorned
"data unavailable" contract (Section 31 -- never fabricate, never treat
missing data as zero/clean).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import yaml

RULES_PATH = "config/forensic_rules.yaml"

SEVERITY_LABEL = {"S": "critical", "A": "high", "B": "medium", "C": "low"}


@lru_cache(maxsize=1)
def load_rules() -> dict:
    with open(RULES_PATH) as f:
        doc = yaml.safe_load(f)
    return {r["id"]: r for r in doc["rules"]}, doc.get("settings", {})


def get_rule(rule_id: str) -> dict:
    rules, _ = load_rules()
    return rules[rule_id]


def rule_setting(key: str, default=None):
    _, settings = load_rules()
    return settings.get(key, default)


def unavailable_agent(agent_name: str, company_name: str, symbol: str,
                       rule_reasons: dict, source_key: str = "company") -> dict:
    """Builds a full agent-result dict where every rule for this agent is
    data_unavailable, each with its own reason and a manual-verification
    link. Used for agents this build has no live data connector for yet."""
    from data.source_registry import build_manual_verification_link
    manual = build_manual_verification_link(source_key, company_name)
    signals = [unavailable_signal(rule_id, reason, manual) for rule_id, reason in rule_reasons.items()]
    return {
        "agent": agent_name, "company": company_name, "symbol": symbol,
        "status": "data_unavailable",
        "reason": f"No live connector implemented yet for {agent_name} data sources in this build.",
        "signals": signals,
    }


def unavailable_signal(rule_id: str, reason: str, manual_source: Optional[dict] = None) -> dict:
    rule = get_rule(rule_id)
    return {
        "signal_id": rule_id,
        "name": rule["name"],
        "category": rule["category"],
        "status": "data_unavailable",
        "severity": SEVERITY_LABEL[rule["category"]],
        "reason": reason,
        "action": "Manual verification required",
        "threshold": rule["threshold"],
        "source_types_required": rule["source_types"],
        "manual_source": manual_source,
        "confidence": None,
        "evidence": [],
    }


def manual_verification_signal(rule_id: str, observation: str, evidence: list[dict],
                                extracted: Optional[dict] = None) -> dict:
    """A document/page was found and a candidate passage located, but the
    number/fact was NOT auto-parsed into a trigger decision -- an analyst
    must read the linked page and confirm. Distinct from data_unavailable
    (which means no source was even found) and from triggered/not_triggered
    (which means the rule was actually evaluated). Never silently promoted
    to a triggered/not_triggered status elsewhere in the pipeline."""
    rule = get_rule(rule_id)
    return {
        "signal_id": rule_id,
        "name": rule["name"],
        "category": rule["category"],
        "status": "manual_verification_required",
        "severity": SEVERITY_LABEL[rule["category"]],
        "observation": observation,
        "extracted": extracted or {},
        "threshold": rule["threshold"],
        "confidence": "low",
        "evidence": evidence,
    }


def document_signal(rule_id: str, scan_result: dict, section_keywords: dict,
                     doc_label: str = "Annual Report Filing") -> dict:
    """Converts a documents/*.deep_scan()-shaped result ({report_meta,
    sections} or {error}) into a signal for one rule: manual_verification_
    required with a real page/snippet if the section was located, otherwise
    data_unavailable (never "not_triggered" -- a keyword-search miss is not
    the same thing as a confirmed absence, per Section 15's "never convert
    DATA_UNAVAILABLE -> NOT_TRIGGERED")."""
    if "error" in scan_result:
        return unavailable_signal(rule_id, scan_result["error"], None)

    report_meta = scan_result["report_meta"]
    hits = scan_result["sections"].get(rule_id, [])
    label = section_keywords[rule_id][0]
    if not hits:
        return unavailable_signal(
            rule_id, f"'{label}' not found by keyword search in {report_meta['title']}. "
                     f"This means the search missed it, NOT that the underlying fact is confirmed absent.",
            {"source_name": "BSE India", "url": report_meta["url"], "tier": 1, "status": "data_unavailable",
             "label": f"Open {doc_label} (PDF) ↗"},
        )
    evidence = [{
        "source_name": f"BSE India {doc_label}", "source_key": "bse",
        "document_title": report_meta["title"], "document_date": report_meta["date"],
        "url": report_meta["url"], "page": h["page"], "label": f"Open {doc_label} (PDF) ↗ p.{h['page']}",
    } for h in hits[:5]]
    return manual_verification_signal(
        rule_id,
        f"'{label}' located on page(s) {[h['page'] for h in hits]} of {report_meta['title']}. "
        f"Read the linked page(s) to confirm the actual figures/facts -- this is a located passage, not a parsed/verified claim.",
        evidence,
        extracted={"snippets": [{"page": h["page"], "text": h["snippet"]} for h in hits[:5]]},
    )


def annual_report_signal(rule_id: str, scan_result: dict) -> dict:
    """Convenience wrapper for documents/annual_report.py's keyword set."""
    from documents.annual_report import SECTION_KEYWORDS
    return document_signal(rule_id, scan_result, SECTION_KEYWORDS, doc_label="Annual Report")


def insufficient_evidence_signal(rule_id: str, reason: str, evidence: list[dict]) -> dict:
    """Some real evidence exists but not enough of it to reliably evaluate
    the rule's threshold (e.g. only 1 of 3 years of a metric found). Distinct
    from data_unavailable (nothing found at all)."""
    rule = get_rule(rule_id)
    return {
        "signal_id": rule_id,
        "name": rule["name"],
        "category": rule["category"],
        "status": "insufficient_evidence",
        "severity": SEVERITY_LABEL[rule["category"]],
        "reason": reason,
        "threshold": rule["threshold"],
        "confidence": "low",
        "evidence": evidence,
    }
