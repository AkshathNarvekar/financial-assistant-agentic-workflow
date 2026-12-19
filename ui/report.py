import datetime as dt

import streamlit as st


def _agent_section(title: str, result: dict) -> str:
    lines = [f"## {title}", ""]
    for s in result.get("signals", []):
        lines.append(f"- **{s.get('signal_id')} — {s.get('name')}**: {s.get('status', '').upper()}")
        obs = s.get("observation") or s.get("reason")
        if obs:
            lines.append(f"  - {obs}")
    if not result.get("signals"):
        lines.append(f"- {result.get('reason', 'Data unavailable.')}")
    lines.append("")
    return "\n".join(lines)


def build_markdown_report(company_name: str, symbol: str, agent_results: dict, correlator_result: dict) -> str:
    ip = correlator_result["investigation_priority"]
    lines = [
        f"# Investigation Report — {company_name} ({symbol})",
        f"_Generated {dt.datetime.utcnow().isoformat(timespec='seconds')}Z — DEMO/RESEARCH BUILD, NOT AN INVESTMENT RECOMMENDATION_",
        "",
        "## 1. Investigation Priority",
        f"- Investigation Priority Index: **{ip['investigation_priority_index']}/100** (not a fraud probability)",
        f"- Total rules tracked: {ip['rules_tracked']}",
        f"- Triggered: {ip['rules_triggered']} | Not triggered: {ip['rules_not_triggered']} | "
        f"Data unavailable: {ip['rules_data_unavailable']} | Manual verification required: {ip['rules_manual_verification_required']} | "
        f"Insufficient evidence: {ip['rules_insufficient_evidence']}",
        f"- Coverage: {ip['rules_evaluated_with_data']}/{ip['rules_tracked']} tracked rules evaluated with real data ({ip['coverage_pct']}%)",
        f"- {ip['coverage_warning']}",
        "",
        "## 2. Executive Summary",
        f"{ip['rules_triggered']} signal(s) triggered across {len(correlator_result['clusters'])} investigation cluster(s). "
        "See each agent section below for calculation detail, threshold, and source evidence.",
        "",
    ]
    lines.append(_agent_section("3. Financial Statement Signals", agent_results["financial"]))
    lines.append(_agent_section("4. Promoter / Ownership", agent_results["promoter"]))
    lines.append(_agent_section("5. Related-Party Transactions", agent_results["rpt"]))
    lines.append(_agent_section("6. Governance", agent_results["governance"]))
    lines.append(_agent_section("7. Auditor", agent_results["auditor"]))
    lines.append(_agent_section("8. Liquidity & Market Behavior", agent_results["market"]))
    lines.append(_agent_section("9. Narrative & Claims", agent_results["narrative"]))

    lines.append("## 10. Investigation Clusters")
    for c in correlator_result["clusters"]:
        lines.append(f"### {c['theme']}")
        for q in c["questions_for_analyst"]:
            lines.append(f"- {q}")
    lines.append("")
    lines.append("## 11. Source Registry")
    lines.append("See the Sources tab for the full source registry and tiering.")
    return "\n".join(lines)


def render(company_name: str, symbol: str, agent_results: dict, correlator_result: dict):
    st.subheader("📋 Investigation Report")
    md = build_markdown_report(company_name, symbol, agent_results, correlator_result)
    st.download_button("📥 Download report (Markdown)", data=md,
                        file_name=f"{symbol}_investigation_report.md", mime="text/markdown")
    st.markdown(md)
