"""Evidence Correlator + Investigation Priority -- Sections 22-24.

Two outputs, both deliberately NOT a fraud probability:
  1. Investigation clusters: triggered signals grouped by shared theme.
  2. Investigation Priority: a configurable-weight composite index over
     triggered signals, reported ALONGSIDE how many of the 24 tracked rules
     were actually evaluated with real data vs data_unavailable -- so a low
     index is never misread as "clean" when it may just mean "unmeasured".
"""
from __future__ import annotations

import yaml

with open("config/settings.yaml") as f:
    _SETTINGS = yaml.safe_load(f)

_WEIGHTS = _SETTINGS["investigation_priority_weights"]
_SEVERITY_WEIGHT = _SETTINGS["severity_weight"]

# Maps every rule id this system tracks to the agent (and therefore the
# investigation_priority_weights key) that owns it.
RULE_AGENT_MAP = {
    "S1": "governance", "S2": "financial", "S3": "promoter_ownership",
    "A1": "financial", "A2": "promoter_ownership", "A3": "promoter_ownership", "A4": "financial", "A5": "financial",
    "B1": "related_party", "B2": "financial", "B3": "governance", "B4": "governance",
    "B5": "narrative_consistency", "B6": "narrative_consistency", "B7": "financial", "B8": "financial",
    "C1": "narrative_consistency", "C2": "financial", "C3": "auditor", "C4": "auditor",
    "C5": "governance", "C6": "promoter_ownership", "C7": "financial",
    "MKT-001": "market_liquidity", "COMM-001": "communication", "PROM-001": "promoter_ownership",
}

THEME_CLUSTERS = {
    "Revenue & Cash Flow Quality": ["S2", "A1", "B8", "C2"],
    "Ownership & Insider Activity": ["A2", "A3", "C6", "S3", "PROM-001"],
    "Governance & Key Personnel": ["S1", "C5", "B3", "B4"],
    "Related-Party & Counterparty Risk": ["B1"],
    "Auditor & Financial Reporting Quality": ["C3", "C4"],
    "Guidance & Narrative Consistency": ["B5", "B6", "C1"],
    "Credit & Balance-Sheet Stress": ["A4", "A5", "B2", "B7", "C7"],
    "Market & Liquidity Behavior": ["MKT-001"],
    "Management Communication": ["COMM-001"],
}


def _all_signals(agent_results: dict[str, dict]) -> list[dict]:
    signals = []
    for agent_name, result in agent_results.items():
        for s in result.get("signals", []):
            s = dict(s)
            s["_agent"] = agent_name
            signals.append(s)
    return signals


def build_clusters(agent_results: dict[str, dict]) -> list[dict]:
    signals_by_id = {s["signal_id"]: s for s in _all_signals(agent_results)}
    clusters = []
    for theme, rule_ids in THEME_CLUSTERS.items():
        triggered = [signals_by_id[r] for r in rule_ids if r in signals_by_id and signals_by_id[r].get("status") == "triggered"]
        if len(triggered) >= 1:
            clusters.append({
                "theme": theme,
                "triggered_signal_ids": [s["signal_id"] for s in triggered],
                "signal_count": len(triggered),
                "evidence": [ev for s in triggered for ev in s.get("evidence", [])],
                "questions_for_analyst": [
                    f"What explains the observation behind {s['signal_id']} ({s['name']})?" for s in triggered
                ],
            })
    return sorted(clusters, key=lambda c: c["signal_count"], reverse=True)


def compute_investigation_priority(agent_results: dict[str, dict]) -> dict:
    all_signals = _all_signals(agent_results)

    # Five distinct states (never collapsed into each other -- in particular
    # data_unavailable and manual_verification_required are NOT the same as
    # not_triggered, and neither counts toward "evaluated").
    triggered = [s for s in all_signals if s.get("status") == "triggered"]
    not_triggered = [s for s in all_signals if s.get("status") == "not_triggered"]
    data_unavailable = [s for s in all_signals if s.get("status") in ("data_unavailable", "not_run")]
    manual_verification = [s for s in all_signals if s.get("status") == "manual_verification_required"]
    insufficient_evidence = [s for s in all_signals if s.get("status") == "insufficient_evidence"]
    evaluated = triggered + not_triggered

    raw_score = 0.0
    max_possible = 0.0
    for s in all_signals:
        agent_weight_key = RULE_AGENT_MAP.get(s["signal_id"])
        weight = _WEIGHTS.get(agent_weight_key, 0.0)
        severity_key = s.get("category") if s.get("category") in _SEVERITY_WEIGHT else "B"
        sev_weight = _SEVERITY_WEIGHT.get(severity_key, 0.45)
        contribution = weight * sev_weight
        max_possible += contribution
        if s.get("status") == "triggered":
            raw_score += contribution

    index = round(100 * raw_score / max_possible, 1) if max_possible else 0.0
    coverage_pct = round(100 * len(evaluated) / len(all_signals), 1) if all_signals else 0.0

    return {
        "investigation_priority_index": index,
        "note": "This is NOT a fraud probability. It is a configurable-weight composite over triggered, evidence-backed signals only.",
        "rules_tracked": len(all_signals),
        "rules_evaluated_with_data": len(evaluated),
        "rules_triggered": len(triggered),
        "rules_not_triggered": len(not_triggered),
        "rules_data_unavailable": len(data_unavailable),
        "rules_manual_verification_required": len(manual_verification),
        "rules_insufficient_evidence": len(insufficient_evidence),
        "coverage_pct": coverage_pct,
        "coverage_warning": (
            f"{len(evaluated)}/{len(all_signals)} tracked rules evaluated with real data ({coverage_pct}%). "
            f"{len(data_unavailable)} data unavailable, {len(manual_verification)} need manual verification, "
            f"{len(insufficient_evidence)} have insufficient evidence. A low index may reflect missing/unverified "
            "data, not a clean bill of health -- data_unavailable, manual_verification_required, and "
            "insufficient_evidence are never the same thing as not_triggered."
        ),
        "weights_used": _WEIGHTS,
    }


def run(agent_results: dict[str, dict]) -> dict:
    return {
        "clusters": build_clusters(agent_results),
        "investigation_priority": compute_investigation_priority(agent_results),
    }
