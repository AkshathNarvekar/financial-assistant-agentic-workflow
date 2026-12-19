import streamlit as st

from ui.common import render_manual_source

EVENT_ICON_DEFAULT = "📄"


def render(result: dict):
    st.subheader("📰 Corporate Announcements")

    if result.get("status") == "data_unavailable":
        st.warning(result.get("reason", "Data unavailable."))
        for m in result.get("manual_sources", []):
            render_manual_source(m)
        return

    st.caption(
        f"Source: BSE India (scrip code {result.get('bse_scrip_code')}) — "
        f"{result.get('event_count', 0)} announcement(s) in the last {result.get('lookback_days')} days."
    )
    if result.get("source", {}).get("url"):
        st.link_button("Open BSE company page ↗", result["source"]["url"])

    events = result.get("events", [])
    if not events:
        st.info("No announcements found in this window.")
        return

    event_types = sorted({e["event_type"] for e in events})
    selected_types = st.multiselect("Filter by event type", event_types, default=event_types)

    for e in events:
        if e["event_type"] not in selected_types:
            continue
        with st.container(border=True):
            st.markdown(f"**{e['event_date']}** — {e['event_type']}")
            st.write(e["title"])
            st.caption(f"{e['category']} / {e['subcategory']}")
            if e.get("source_url"):
                st.link_button("Open filing (PDF) ↗", e["source_url"])
