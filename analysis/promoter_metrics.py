"""Rule A2 (Promoter Holding Changes) evaluated against screener.in's real
quarterly shareholding series. Threshold copied verbatim from
config/forensic_rules.yaml: ">3pp drop in 4 quarters OR >5pp drop in 8 quarters".
"""
from __future__ import annotations


def promoter_holding_change_signal(shareholding: dict) -> dict:
    promoters = shareholding.get("promoters_pct") or []
    quarters = shareholding.get("quarters") or []
    if len(promoters) < 5 or any(v is None for v in promoters[-9:]):
        return {"status": "insufficient_evidence", "reason": f"Only {len(promoters)} quarter(s) of promoter-holding data available (need at least 5 for the 4-quarter comparison)."}

    current = promoters[-1]
    current_quarter = quarters[-1] if quarters else None

    change_4q = None
    if len(promoters) >= 5:
        change_4q = round(current - promoters[-5], 2)
    change_8q = None
    if len(promoters) >= 9:
        change_8q = round(current - promoters[-9], 2)

    triggered_4q = change_4q is not None and change_4q < -3
    triggered_8q = change_8q is not None and change_8q < -5
    triggered = triggered_4q or triggered_8q

    return {
        "status": "triggered" if triggered else "not_triggered",
        "current_promoter_holding_pct": current,
        "current_quarter": current_quarter,
        "change_4q_pp": change_4q,
        "change_8q_pp": change_8q,
        "triggered_4q_threshold": triggered_4q,
        "triggered_8q_threshold": triggered_8q,
        "quarterly_series": list(zip(quarters, promoters)),
    }
