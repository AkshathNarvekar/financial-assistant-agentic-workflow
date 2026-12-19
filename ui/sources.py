import pandas as pd
import streamlit as st

from data.source_registry import load_sources


def render():
    st.subheader("🗂️ Source Registry")
    sources = load_sources()
    rows = []
    for key, s in sources.items():
        rows.append({
            "Key": key, "Name": s["name"], "Type": s["type"], "Tier": s["tier"],
            "Live in this build": "✅" if s.get("implemented") else "❌",
            "Note": s.get("note", ""),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Source Priority Hierarchy")
    st.markdown("""
    **Tier 1 — Primary:** NSE, BSE, SEBI, MCA, Company IR, Rating Agencies, Court/Regulatory records.
    **Tier 2 — Secondary:** Financial Modeling Prep (derived/aggregated data — the only live connector
    wired up in this build), reputable financial news.
    **Tier 3 — Not used as evidence:** anonymous social media, unverified blogs/forums, unsourced tips.
    """)

    st.markdown("---")
    st.subheader("Investigation Priority Weights (config/settings.yaml)")
    import yaml
    with open("config/settings.yaml") as f:
        settings = yaml.safe_load(f)
    st.dataframe(
        pd.DataFrame(settings["investigation_priority_weights"].items(), columns=["Component", "Weight"]),
        use_container_width=True, hide_index=True,
    )
    st.caption("Edit config/settings.yaml to change these weights or the market-agent thresholds.")
