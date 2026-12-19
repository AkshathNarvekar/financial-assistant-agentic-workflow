"""Deterministic financial-statement calculations backing the Financial
Agent's signals, evaluated against config/forensic_rules.yaml thresholds.

Only rules FMP's standardized data can actually back are implemented here:
  A1  CFO less than PAT
  B8  Other income as % of PAT   (proxy -- see caveat in the function)
  C2  Cash Conversion Cycle & Working Capital

Rules requiring data FMP does not expose for Indian filings (contingent
liabilities, CWIP schedule, employee cost, SMA/lender classification,
promoter/RPT figures) are NOT computed here -- they surface as
"data_unavailable" from agents/financial_agent.py instead of being guessed.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Optional


def quarterly_vs_annual_reconciliation(quarterly_data: list[dict], annual_data: list[dict]) -> dict:
    """Rule S2. Only evaluated when the audited annual figure is BELOW the
    sum of the four quarters that roll up to it (per the workbook's own
    wording) -- otherwise the rule does not apply for that year."""
    if not quarterly_data or not annual_data:
        return {"status": "data_unavailable", "reason": "Quarterly or annual income-statement data missing"}

    annual = annual_data[0]
    try:
        annual_date = dt.date.fromisoformat(annual["date"])
    except (KeyError, ValueError):
        return {"status": "data_unavailable", "reason": "Annual filing date unparseable"}

    window_start = annual_date - dt.timedelta(days=370)
    matching = [q for q in quarterly_data
                if q.get("date") and window_start < dt.date.fromisoformat(q["date"]) <= annual_date]
    if len(matching) < 4:
        return {"status": "data_unavailable", "reason": f"Only {len(matching)} matching quarters found for FY ending {annual_date}"}

    matching = matching[:4]
    q_rev_sum = sum(q.get("revenue", 0) or 0 for q in matching)
    q_pat_sum = sum(q.get("netIncome", 0) or 0 for q in matching)
    annual_rev = annual.get("revenue", 0) or 0
    annual_pat = annual.get("netIncome", 0) or 0

    rev_below = annual_rev < q_rev_sum
    pat_below = annual_pat < q_pat_sum
    if not (rev_below or pat_below):
        return {
            "status": "not_triggered",
            "reason": "Audited annual figure is not below the sum of quarters -- rule condition not met",
            "fiscal_year_end": str(annual_date),
            "sum_of_quarters_revenue": q_rev_sum, "annual_revenue": annual_rev,
            "sum_of_quarters_pat": q_pat_sum, "annual_pat": annual_pat,
        }

    pat_variance_pct = round(abs(q_pat_sum - annual_pat) / abs(annual_pat) * 100, 1) if annual_pat else None
    rev_variance_pct = round(abs(q_rev_sum - annual_rev) / abs(annual_rev) * 100, 1) if annual_rev else None
    triggered = (pat_below and pat_variance_pct is not None and pat_variance_pct > 15) or \
                (rev_below and rev_variance_pct is not None and rev_variance_pct > 3)

    return {
        "status": "triggered" if triggered else "not_triggered",
        "fiscal_year_end": str(annual_date),
        "sum_of_quarters_revenue": q_rev_sum, "annual_revenue": annual_rev, "revenue_variance_pct": rev_variance_pct,
        "sum_of_quarters_pat": q_pat_sum, "annual_pat": annual_pat, "pat_variance_pct": pat_variance_pct,
        "quarters_used": [q.get("date") for q in matching],
    }


def cfo_pat_divergence(cash_flow_data: list[dict]) -> dict:
    """Rule A1. Expects cash_flow_data newest-first, up to 5 years."""
    years = cash_flow_data[:5]
    if len(years) < 3:
        return {"status": "data_unavailable", "reason": "Fewer than 3 fiscal years of cash-flow data returned"}

    per_year = []
    negative_cfo_positive_pat_count = 0
    cfo_sum, pat_sum = 0.0, 0.0
    for y in years:
        cfo = y.get("netCashProvidedByOperatingActivities")
        pat = y.get("netIncome")
        if cfo is None or pat is None:
            continue
        cfo_sum += cfo
        pat_sum += pat
        if cfo < 0 and pat > 0:
            negative_cfo_positive_pat_count += 1
        per_year.append({
            "fiscal_year_end": y.get("date"),
            "cfo": cfo,
            "pat": pat,
            "ratio": round(cfo / pat, 3) if pat else None,
        })

    cumulative_ratio = round(cfo_sum / pat_sum, 3) if pat_sum else None
    triggered = negative_cfo_positive_pat_count >= 3 or (cumulative_ratio is not None and cumulative_ratio < 0.7)

    return {
        "status": "triggered" if triggered else "not_triggered",
        "per_year": per_year,
        "negative_cfo_positive_pat_years": negative_cfo_positive_pat_count,
        "cumulative_cfo_pat_ratio": cumulative_ratio,
        "years_evaluated": len(per_year),
    }


def other_income_pat_proxy(income_data: list[dict]) -> dict:
    """Rule B8 proxy. FMP's standardized statements do not expose the exact
    Indian P&L 'Other Income' line item; `totalOtherIncomeExpensesNet` is the
    closest standardized field. Flagged explicitly as an approximation so it
    is never mistaken for the audited figure."""
    years = income_data[:3]
    if not years:
        return {"status": "data_unavailable", "reason": "No income-statement data returned"}

    per_year = []
    any_trigger = False
    loss_converted = False
    for y in years:
        other = y.get("totalOtherIncomeExpensesNet")
        pat = y.get("netIncome")
        operating_income = y.get("operatingIncome")
        if other is None or pat is None:
            continue
        ratio = round(other / pat, 3) if pat else None
        if ratio is not None and pat > 0 and abs(ratio) > 0.25:
            any_trigger = True
        if operating_income is not None and operating_income < 0 and pat is not None and pat > 0:
            loss_converted = True
            any_trigger = True
        per_year.append({
            "fiscal_year_end": y.get("date"),
            "other_income_expense_net": other,
            "pat": pat,
            "operating_income": operating_income,
            "ratio_to_pat": ratio,
        })

    return {
        "status": "triggered" if any_trigger else "not_triggered",
        "per_year": per_year,
        "loss_converted_to_profit_by_other_income": loss_converted,
        "is_proxy_metric": True,
        "proxy_caveat": "Uses FMP's totalOtherIncomeExpensesNet as a proxy for the P&L 'Other Income' line; verify against the exact annual report figure before relying on this.",
    }


def working_capital_signal(ratios_data: list[dict], growth_data: list[dict]) -> dict:
    """Rule C2. Combines CCC vs 3y average, receivables growth vs revenue
    growth (>1.5x), and days-payables trend."""
    if not ratios_data:
        return {"status": "data_unavailable", "reason": "No ratios data returned"}

    ccc_series = [r.get("cashConversionCycle") for r in ratios_data if r.get("cashConversionCycle") is not None]
    current_ccc = ccc_series[0] if ccc_series else None
    baseline = ccc_series[1:4]
    baseline_avg = round(sum(baseline) / len(baseline), 1) if baseline else None
    ccc_worse = bool(current_ccc is not None and baseline_avg is not None and current_ccc > baseline_avg)

    receivables_vs_revenue_trigger = False
    receivables_detail = None
    if growth_data:
        g0 = growth_data[0]
        rev_g = g0.get("revenueGrowth")
        rec_g = g0.get("receivablesGrowth")
        if rev_g is not None and rec_g is not None and rev_g > 0:
            receivables_vs_revenue_trigger = rec_g > 1.5 * rev_g
            receivables_detail = {"revenue_growth": rev_g, "receivables_growth": rec_g, "ratio": round(rec_g / rev_g, 2) if rev_g else None}

    dpo_series = [r.get("daysOfPayablesOutstanding") for r in ratios_data[:3] if r.get("daysOfPayablesOutstanding") is not None]
    payables_trending_adversely = len(dpo_series) >= 3 and dpo_series[0] > dpo_series[1] > dpo_series[2]

    triggered = ccc_worse or receivables_vs_revenue_trigger or payables_trending_adversely

    return {
        "status": "triggered" if triggered else "not_triggered",
        "current_ccc": current_ccc,
        "ccc_3y_baseline_avg": baseline_avg,
        "ccc_worse_than_baseline": ccc_worse,
        "receivables_growth_vs_revenue_growth": receivables_detail,
        "receivables_outpacing_revenue_1_5x": receivables_vs_revenue_trigger,
        "days_payables_outstanding_recent_to_old": dpo_series,
        "payables_trending_adversely_2y": payables_trending_adversely,
    }
