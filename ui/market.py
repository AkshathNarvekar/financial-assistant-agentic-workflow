import streamlit as st
from ui.common import render_agent_signals


def render(result: dict):
    render_agent_signals(result, "📉 Liquidity & Market Agent")
    if result.get("status") == "complete":
        st.caption(f"Price/volume history evaluated: {result.get('price_history_days')} trading days")
