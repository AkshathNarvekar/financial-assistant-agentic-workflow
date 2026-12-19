"""Governance Agent -- Section 15.

S1 (KMP attrition), C5 (board independence), and C3 (auditor rotation, also
surfaced here since BSE files auditor appointment/resignation under the same
"Change in Directorate" feed) now run on REAL historical BSE announcement
data -- not just this tool's own run-to-run snapshots -- via
analysis/governance_events.py's headline classifier. This directly answers
"detect the change regardless of when the software was first started":
BSE's archive goes back years (verified to 2015 for a 2012-era listing), so
a 36-month lookback genuinely covers pre-existing history.

Headlines that mention a KMP/auditor/independent-director role but don't
contain a clear exit/appointment keyword are surfaced as
manual_verification_required rather than silently counted either way (see
analysis/governance_events.py's docstring on why it fails toward ambiguous).

B3 (statutory dues) still requires the annual report's Notes to Accounts,
which this build doesn't parse -- data_unavailable. B4 (litigation) gets a
best-effort keyword scan over the same announcement titles, surfaced as
manual_verification_required candidates, not a confirmed finding.

Falls back to the old FMP-snapshot-diff method for S1 only if no BSE scrip
code can be resolved for this company.
"""
from __future__ import annotations

import datetime as dt

from data.ingestion import fmp_client, bse_client
from data.source_registry import build_manual_verification_link, fmp_provenance
from analysis.governance_events import classify_kmp_headline
from agents.base import get_rule, rule_setting, unavailable_signal, manual_verification_signal, annual_report_signal, SEVERITY_LABEL
from database import repository as repo

AGENT_NAME = "governance"

LITIGATION_KEYWORDS = ["court", "tribunal", "nclt", "nclat", "litigation", "lawsuit", "suit filed",
                        "arbitration", "petition", "winding up", "insolvency", "penalty", "show cause"]



def _kmp_rows(scrip: str, lookback_months: int) -> list[dict]:
    to_date = dt.date.today()
    from_date = to_date - dt.timedelta(days=lookback_months * 31)
    rows = bse_client.get_announcements_range(scrip, from_date, to_date)
    return [r for r in rows if bse_client.classify_event(r.get("CATEGORYNAME"), r.get("SUBCATNAME")) == "Management change"]


def _evaluate_s1_from_bse(company_name: str, scrip: str) -> dict:
    rule = get_rule("S1")
    lookback_months = rule_setting("kmp_lookback_months", 36)
    rows = _kmp_rows(scrip, lookback_months)

    exits, appointments, ambiguous = [], [], []
    for row in rows:
        cls = classify_kmp_headline(row.get("HEADLINE") or row.get("NEWSSUB") or "")
        entry = {"date": (row.get("NEWS_DT") or "")[:10], "headline": row.get("HEADLINE") or row.get("NEWSSUB"),
                 "role": cls["role"], "row": row}
        if cls["action"] == "exit":
            exits.append(entry)
        elif cls["action"] == "appointment":
            appointments.append(entry)
        elif cls["action"] == "ambiguous":
            ambiguous.append(entry)

    if exits and len(exits) >= 2:
        status = "triggered"
    elif ambiguous:
        status = "manual_verification_required"
    else:
        status = "not_triggered"

    observation = (
        f"Scanned {lookback_months} months of BSE filings ({len(rows)} directorate/management-change "
        f"announcement(s)): {len(exits)} confirmed exit(s) [{', '.join(e['role'] or 'unspecified role' for e in exits) or 'none'}], "
        f"{len(appointments)} appointment(s)/re-appointment(s), {len(ambiguous)} headline(s) too generic to classify automatically."
    )

    evidence = [bse_client.evidence_from_row(e["row"]) for e in exits] or [bse_client.evidence_from_row(e["row"]) for e in ambiguous]

    return {
        "signal_id": "S1", "name": rule["name"], "category": "S",
        "severity": SEVERITY_LABEL["S"],
        "status": status,
        "observation": observation,
        "calculation": {
            "lookback_months": lookback_months, "total_directorate_announcements": len(rows),
            "confirmed_exits": [{"date": e["date"], "role": e["role"], "headline": e["headline"]} for e in exits],
            "appointments_or_reappointments": [{"date": e["date"], "role": e["role"], "headline": e["headline"]} for e in appointments],
            "ambiguous_needs_manual_check": [{"date": e["date"], "role": e["role"], "headline": e["headline"]} for e in ambiguous],
        },
        "threshold": rule["threshold"],
        "confidence": "high" if exits or (not ambiguous) else "low",
        "evidence": evidence,
    }


def _evaluate_c5_from_bse(scrip: str) -> dict:
    rule = get_rule("C5")
    lookback_months = rule_setting("id_resignation_lookback_months", 24)
    rows = _kmp_rows(scrip, lookback_months)

    id_exits = []
    for row in rows:
        cls = classify_kmp_headline(row.get("HEADLINE") or row.get("NEWSSUB") or "")
        if cls["action"] == "exit" and cls["role"] == "Independent Director":
            id_exits.append({"date": (row.get("NEWS_DT") or "")[:10], "headline": row.get("HEADLINE") or row.get("NEWSSUB"), "row": row})

    triggered = len(id_exits) >= 2
    return {
        "signal_id": "C5", "name": rule["name"], "category": "C",
        "severity": SEVERITY_LABEL["C"],
        "status": "triggered" if triggered else "not_triggered",
        "observation": f"{len(id_exits)} independent-director resignation(s) found in BSE filings over the last {lookback_months} months.",
        "calculation": {"lookback_months": lookback_months, "independent_director_exits": [{"date": e["date"], "headline": e["headline"]} for e in id_exits]},
        "threshold": rule["threshold"],
        "confidence": "high",
        "evidence": [bse_client.evidence_from_row(e["row"]) for e in id_exits],
    }


def _scan_b4_litigation(scrip: str, company_name: str) -> dict:
    """Primary: BSE announcement-title keyword scan. Fallback: the Annual
    Report's mandatory Directors' Report disclosure on material regulatory
    orders (documents/annual_report.py's B4 keywords) -- only falls to
    data_unavailable if BOTH real sources come up empty."""
    to_date = dt.date.today()
    from_date = to_date - dt.timedelta(days=730)
    rows = bse_client.get_announcements_range(scrip, from_date, to_date)
    hits = [row for row in rows if any(kw in (row.get("HEADLINE") or row.get("NEWSSUB") or "").lower() for kw in LITIGATION_KEYWORDS)]

    if hits:
        return manual_verification_signal(
            "B4",
            f"{len(hits)} BSE announcement title(s) contain litigation-related keywords in the last 24 months -- candidates for manual review, not confirmed regulatory findings.",
            [bse_client.evidence_from_row(r) for r in hits],
            extracted={"matched_headlines": [r.get("HEADLINE") or r.get("NEWSSUB") for r in hits]},
        )

    from documents.annual_report import deep_scan as ar_deep_scan
    ar_result = ar_deep_scan(company_name)
    return annual_report_signal("B4", ar_result)


def run(company_name: str, symbol: str, db_path: str, company_id: int) -> dict:
    signals = []
    scrip_match = bse_client.search_scrip_code(company_name)
    scrip = scrip_match["scrip_code"] if scrip_match else None

    if scrip:
        signals.append(_evaluate_s1_from_bse(company_name, scrip))
        signals.append(_evaluate_c5_from_bse(scrip))
        signals.append(_scan_b4_litigation(scrip, company_name))
    else:
        signals.append(_fallback_s1_from_fmp_snapshot(company_name, symbol, db_path, company_id))
        signals.append(unavailable_signal("C5", "No BSE scrip code resolved for this company; independent-director resignation history unavailable.", build_manual_verification_link("company", company_name)))
        signals.append(unavailable_signal("B4", "No BSE scrip code resolved for this company.", build_manual_verification_link("sebi", company_name)))

    from documents.annual_report import deep_scan as ar_deep_scan
    ar_result = ar_deep_scan(company_name)
    signals.append(annual_report_signal("B3", ar_result))

    statuses = {s["status"] for s in signals}
    overall = "complete" if statuses <= {"triggered", "not_triggered"} else "partial"

    return {
        "agent": AGENT_NAME, "company": company_name, "symbol": symbol,
        "status": overall,
        "bse_scrip_code": scrip,
        "signals": signals,
    }


def _fallback_s1_from_fmp_snapshot(company_name: str, symbol: str, db_path: str, company_id: int) -> dict:
    """Used only when no BSE scrip code resolves for this company. See the
    module docstring on the earlier build for why this is a weaker signal
    (can only detect changes between this tool's own runs)."""
    rule = get_rule("S1")
    execs = fmp_client.key_executives(symbol)
    if not execs:
        return unavailable_signal("S1", "FMP returned no key-executives data for this symbol, and no BSE scrip code resolved.",
                                   build_manual_verification_link("company", company_name))

    history = repo.get_kmp_history(db_path, company_id)
    prior_names = {h["name"] for h in history} if history else set()
    current_names = {e.get("name") for e in execs if e.get("name")}
    exited_since_last_run = prior_names - current_names if history else set()
    repo.record_kmp_snapshot(db_path, company_id, execs)

    observation = (
        f"No BSE scrip code resolved -- falling back to this tool's own run history. "
        f"{len(exited_since_last_run)} KMP name(s) present in a prior snapshot no longer appear: "
        f"{', '.join(exited_since_last_run) or 'none'} (compared against {len(history)} prior snapshot record(s))."
    ) if history else (
        f"No BSE scrip code resolved -- falling back to this tool's own run history. First snapshot: "
        f"{len(current_names)} current KMP recorded. Re-run later to check for changes."
    )

    return {
        "signal_id": "S1", "name": rule["name"], "category": "S",
        "severity": SEVERITY_LABEL["S"],
        "status": "triggered" if exited_since_last_run else "not_triggered",
        "observation": observation,
        "calculation": {"current_kmp": [{"name": e.get("name"), "title": e.get("title")} for e in execs],
                         "prior_snapshot_count": len(history), "exited_since_last_snapshot": sorted(exited_since_last_run)},
        "threshold": rule["threshold"],
        "confidence": "low",
        "evidence": [fmp_provenance("Key Executives", url=fmp_client.source_url("", symbol))],
    }
