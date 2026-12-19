import tempfile
from pathlib import Path

import streamlit as st

from agents import communication_agent
from data.ingestion.video_search import MAX_ANALYZABLE_DURATION_SEC
from ui.common import render_agent_signals

RELIABILITY_LABEL = {
    "possible_official_channel": "🟢 Channel name matches company",
    "known_business_news": "🔵 Known business-news / concall-hosting channel",
    "unverified": "⚪ Unverified — confirm before treating as management",
}


def render(company_name: str, symbol: str, db_path: str, company_id: int):
    st.subheader("🎙️ Management Communication Agent")
    st.caption(
        "Run only on a specific selected event, never automatically for every company. Produces observable "
        "audio features only — no sentiment or psychological inference. Video/gaze/gesture analysis is not "
        "available in this build (opencv/mediapipe not installed)."
    )

    tab_search, tab_upload = st.tabs(["🔎 Find videos on YouTube", "📁 Upload a file"])

    with tab_search:
        st.warning(
            "A keyword search cannot tell an official investor call apart from a news interview or an "
            "independent YouTuber's stock-tip video. The tags below are a heuristic, NOT verification — "
            "confirm the speaker is genuinely company management before treating results as management "
            "communication evidence.",
            icon="⚠️",
        )
        if st.button("Search for company videos", key="comm_search_btn"):
            with st.spinner(f"Searching YouTube for {company_name} earnings calls / management interviews..."):
                st.session_state["comm_video_results"] = communication_agent.search_videos(company_name, max_results=8)

        results = st.session_state.get("comm_video_results")
        if results:
            if results and "error" in results[0]:
                st.error(f"Search failed: {results[0]['error']}")
            for r in results:
                with st.container(border=True):
                    c1, c2 = st.columns([1, 4])
                    with c1:
                        if r.get("thumbnail_url"):
                            st.image(r["thumbnail_url"], width=160)
                    with c2:
                        st.markdown(f"**{r['title']}**")
                        dur = r.get("duration_sec")
                        dur_label = f"{int(dur // 60)}m {int(dur % 60)}s" if dur else "unknown length"
                        st.caption(f"{r.get('channel', 'Unknown channel')} · {dur_label} · {r.get('view_count', '?')} views")
                        st.caption(RELIABILITY_LABEL.get(r.get("reliability_tag"), r.get("reliability_tag")))
                        cc1, cc2 = st.columns(2)
                        cc1.link_button("Watch on YouTube ↗", r["url"])
                        analyze_disabled = bool(dur and dur > MAX_ANALYZABLE_DURATION_SEC)
                        if analyze_disabled:
                            cc2.caption(f"Too long to analyze (cap: {MAX_ANALYZABLE_DURATION_SEC // 60} min)")
                        elif cc2.button("Analyze this video", key=f"analyze_{r['video_id']}"):
                            speaker = st.session_state.get("comm_speaker_search", "") or "unspecified_speaker"
                            with st.spinner(f"Downloading audio and extracting features from '{r['title']}'..."):
                                result = communication_agent.run_from_youtube(
                                    company_name, symbol, db_path, company_id, r["url"], speaker_label=speaker,
                                )
                            st.session_state["communication_result"] = result
        st.text_input("Speaker label to attribute this analysis to (e.g. 'CFO')", key="comm_speaker_search")

    with tab_upload:
        speaker = st.text_input("Speaker label (e.g. 'CFO — Jane Doe')", key="comm_speaker")
        source_label = st.text_input("Source label (e.g. 'Q1 FY26 earnings call')", key="comm_source")
        uploaded = st.file_uploader("Upload an audio file (wav/mp3) of the management commentary", type=["wav", "mp3", "m4a"])

        if uploaded and st.button("Analyze audio", type="primary"):
            with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = tmp.name
            with st.spinner("Extracting observable audio features..."):
                result = communication_agent.run(
                    company_name, symbol, db_path, company_id,
                    audio_path=tmp_path, speaker_label=speaker or None, source_label=source_label,
                )
            st.session_state["communication_result"] = result

    st.markdown("---")
    result = st.session_state.get("communication_result")
    if result:
        render_agent_signals(result, "Latest Analysis")
        if result.get("video_metadata"):
            st.caption(f"Source video: {result['video_metadata'].get('title')} ({result['video_metadata'].get('channel')})")
        if result.get("audio_features"):
            st.json(result["audio_features"])
    else:
        st.info("No audio analyzed yet in this session.")
