from __future__ import annotations

import streamlit as st


def render(profile: dict | None, company_name: str, symbol: str, correlator_result: dict | None, last_run: dict | None):
    st.subheader(f"📊 Overview — {company_name} ({symbol})")

    if profile:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Exchange", profile.get("exchangeShortName", "—"))
        c2.metric("Sector", profile.get("sector") or profile.get("industry") or "—")
        c3.metric("Market Cap (₹)", f"{profile.get('mktCap'):,}" if profile.get("mktCap") else "—")
        c4.metric("Last Price (₹)", profile.get("price", "—"))
        st.caption(f"ISIN: {profile.get('isin', '—')}  |  {profile.get('companyName', company_name)}")
    else:
        st.warning("No company profile data returned by the current data source (FMP) for this symbol. Check the symbol is correct (e.g. SYMBOL.NS or SYMBOL.BO).")

    st.markdown("---")

    if correlator_result:
        ip = correlator_result["investigation_priority"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Investigation Priority Index", f"{ip['investigation_priority_index']}/100")
        c2.metric("Signals Triggered", ip["rules_triggered"])
        c3.metric("Data Coverage", f"{ip['coverage_pct']}%")
        st.caption(ip["coverage_warning"])
    else:
        st.info("Run a screening from the sidebar to populate Investigation Priority and per-agent signals.")

    if last_run:
        st.caption(f"Last screening run: {last_run['run_at']} — agents: {last_run['agents_run']} — {last_run['signal_count']} signal(s) triggered")

    st.markdown("---")
    st.caption(
        "This is a forensic SCREENING tool. It surfaces observable anomalies for a human analyst to "
        "investigate — it does not predict prices and does not accuse anyone of fraud."
    )
