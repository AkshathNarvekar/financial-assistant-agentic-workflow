import streamlit as st

from ui.common import render_evidence


def render(correlator_result: dict):
    st.subheader("🕸️ Evidence Correlator")

    ip = correlator_result["investigation_priority"]
    st.metric("Investigation Priority Index", f"{ip['investigation_priority_index']}/100")
    st.caption(ip["note"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Rules", ip["rules_tracked"])
    c2.metric("Triggered", ip["rules_triggered"])
    c3.metric("Not Triggered", ip["rules_not_triggered"])
    c4.metric("Data Unavailable", ip["rules_data_unavailable"])
    c5.metric("Manual Verification / Insufficient", ip["rules_manual_verification_required"] + ip["rules_insufficient_evidence"])
    st.caption(f"Coverage: {ip['rules_evaluated_with_data']}/{ip['rules_tracked']} ({ip['coverage_pct']}%) evaluated with real data.")
    st.warning(ip["coverage_warning"])

    with st.expander("Weights used (configurable in config/settings.yaml)"):
        st.json(ip["weights_used"])

    st.markdown("---")
    st.subheader("Investigation Clusters")
    clusters = correlator_result["clusters"]
    if not clusters:
        st.success("No investigation clusters formed — no triggered signals to correlate in this run.")
        return

    for c in clusters:
        with st.container(border=True):
            st.markdown(f"### {c['theme']}  ({c['signal_count']} triggered signal(s))")
            st.write("Triggered signals: " + ", ".join(c["triggered_signal_ids"]))
            st.markdown("**Questions for analyst:**")
            for q in c["questions_for_analyst"]:
                st.write(f"- {q}")
            st.markdown("**Evidence:**")
            render_evidence(c["evidence"])
