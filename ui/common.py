"""Shared Streamlit rendering helpers. Every signal card and source block in
this app goes through here so the provenance/clickable-link contract
(Section 5) is enforced in one place instead of per-tab.
"""
from __future__ import annotations

import streamlit as st

STATUS_ICON = {
    "triggered": "🔴",
    "not_triggered": "🟢",
    "data_unavailable": "⚪",
    "not_run": "⚪",
    "partial": "🟡",
    "manual_verification_required": "🟠",
    "insufficient_evidence": "🟣",
}


def render_evidence(evidence_list: list[dict]):
    if not evidence_list:
        st.caption("No evidence attached.")
        return
    for ev in evidence_list:
        with st.container(border=True):
            name = ev.get("source_name", "Unknown source")
            doc = ev.get("document_title", "")
            date = ev.get("document_date", "")
            page = ev.get("page")
            url = ev.get("url")
            st.markdown(f"**{name}**" + (f" — {doc}" if doc else ""))
            if date:
                st.caption(f"Date: {date}")
            if page:
                st.caption(f"Page: {page}")
            if ev.get("derived_notice"):
                st.caption(f"⚠️ {ev['derived_notice']}")
            if url:
                st.link_button(ev.get("label") or "Open source ↗", url)


def render_manual_source(manual: dict | None):
    if not manual:
        return
    with st.container(border=True):
        st.markdown(f"**{manual.get('source_name')}**  (Tier {manual.get('tier')})")
        st.caption(f"Status: {manual.get('status', 'data_unavailable').replace('_', ' ')}")
        if manual.get("url"):
            st.link_button(manual.get("label") or f"Open {manual.get('source_name')} ↗", manual["url"])


def render_signal(signal: dict):
    status = signal.get("status", "data_unavailable")
    icon = STATUS_ICON.get(status, "⚪")
    header = f"{icon} {signal.get('signal_id')} — {signal.get('name')}"
    if signal.get("confidence"):
        header += f"  ({signal['confidence']} confidence)"
    with st.expander(header, expanded=(status == "triggered")):
        st.markdown(f"**Status:** {status.replace('_', ' ').upper()}")
        if signal.get("threshold"):
            st.markdown(f"**Threshold:** {signal['threshold']}")
        if signal.get("observation") or signal.get("reason"):
            st.markdown(f"**Observation:** {signal.get('observation') or signal.get('reason')}")
        if signal.get("calculation"):
            with st.popover("Calculation detail"):
                st.json(signal["calculation"])
        if signal.get("extracted"):
            with st.popover("Extracted candidate text (unverified)"):
                st.json(signal["extracted"])
        if status in ("data_unavailable", "not_run"):
            st.info(f"{signal.get('action', 'Manual verification required')}.")
            render_manual_source(signal.get("manual_source"))
        elif status == "manual_verification_required":
            st.warning("A candidate document/passage was located automatically but NOT auto-verified. "
                       "An analyst must open the source and confirm the figure/fact before relying on it.")
            st.markdown("**Evidence:**")
            render_evidence(signal.get("evidence", []))
        elif status == "insufficient_evidence":
            st.warning("Partial data was found but not enough to reliably evaluate this rule's threshold.")
            st.markdown("**Evidence:**")
            render_evidence(signal.get("evidence", []))
        else:
            st.markdown("**Evidence:**")
            render_evidence(signal.get("evidence", []))


def render_agent_signals(result: dict, title: str):
    st.subheader(title)
    status = result.get("status", "data_unavailable")
    if status == "data_unavailable" and not result.get("signals"):
        st.warning(result.get("reason", "Data unavailable — manual verification required."))
        for m in result.get("manual_sources", []):
            render_manual_source(m)
        return
    badge = {"complete": "🟢 Complete", "partial": "🟡 Partial (some rules unavailable)",
             "data_unavailable": "⚪ Data unavailable", "not_run": "⚪ Not run"}.get(status, status)
    st.caption(f"Agent status: {badge}")
    for s in result.get("signals", []):
        render_signal(s)


def demo_banner():
    st.warning(
        "This system performs evidence-first forensic **screening**. It does not predict stock prices "
        "and does not accuse any company, promoter, director, auditor, or executive of fraud. Signals are "
        "observations for human analyst investigation, not conclusions. Where a rule shows **data "
        "unavailable**, that means manual verification is required — it is never treated as a clean result.",
        icon="⚠️",
    )
