"""Microcap Forensic Research Agent -- Streamlit app.

Evidence-first forensic SCREENING for Indian listed micro/small-cap
companies. Not a stock-prediction engine; never accuses a company,
promoter, director, auditor, or executive of fraud.

Phase 1-3 status (see conversation / commit history for the full plan):
  - Financial Agent (S2, A1, B8, C2) and Liquidity & Market Agent (MKT-001)
    run on REAL data via Financial Modeling Prep (the only live API this
    deployment has).
  - Governance Agent's KMP-attrition check (S1) is real but can only detect
    changes BETWEEN runs made through this tool (no historical KMP feed
    exists upstream for this data source).
  - Promoter, RPT, Auditor, Narrative, and Corporate Announcement agents are
    honestly "data unavailable -- manual verification required" because
    NSE/BSE/SEBI/MCA/company-IR scraping is not wired up in this build; each
    points to the correct official source to check by hand.
  - Management Communication Agent runs real audio-feature extraction
    on-demand when you upload a file; video/gaze/gesture analysis needs
    opencv/mediapipe, not installed here.
"""
import yaml
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Microcap Forensic Research Agent", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    section[data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    .telemetry-box {
        background: #161b22; border: 1px solid #30363d; border-radius: 8px;
        padding: 12px 16px; text-align: center; margin-bottom: 8px;
    }
    .telemetry-label { font-size: 0.72rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.06em; }
    .telemetry-val { font-size: 1.25rem; font-weight: 700; color: #f0f6fc; margin-top: 4px; }
    div[data-testid="stMetric"] {
        background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 10px 14px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #161b22; border: 1px solid #30363d; border-radius: 6px 6px 0 0; color: #8b949e;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f6feb !important; color: #ffffff !important; border-color: #1f6feb !important;
    }
</style>
""", unsafe_allow_html=True)

with open("config/settings.yaml") as f:
    SETTINGS = yaml.safe_load(f)
DB_PATH = SETTINGS["database"]["path"]

from database.models import init_db
from database import repository as repo
from data.ingestion import fmp_client
from agents import (
    financial_agent, promoter_agent, rpt_agent, governance_agent, auditor_agent,
    market_agent, announcement_agent, narrative_agent, evidence_correlator,
)
from ui import (
    overview as ui_overview, financial as ui_financial, promoter as ui_promoter, rpt as ui_rpt,
    governance as ui_governance, auditor as ui_auditor, market as ui_market,
    announcements as ui_announcements, narrative as ui_narrative, communication as ui_communication,
    evidence as ui_evidence, report as ui_report, sources as ui_sources,
)
from ui.common import demo_banner

init_db(DB_PATH)

demo_banner()

_qp_sym = st.query_params.get("symbol", "")
_qp_co = st.query_params.get("company", "")
if _qp_sym and st.session_state.get("_last_qp_sym") != _qp_sym:
    st.session_state["symbol"] = _qp_sym
    st.session_state["company_name"] = _qp_co or _qp_sym.replace(".NS", "").replace(".BO", "")
    st.session_state["_last_qp_sym"] = _qp_sym

with st.sidebar:
    st.markdown("### 🔍 Forensic Deep-Dive")
    st.caption("Allen's 11-Agent Microcap Forensic Suite · Synchronized with Master Dashboard")
    _master_url = "https://financial-assistant-agentic-workflow-7pr3bflevcacudu769twd4.streamlit.app"
    try:
        _master_url = st.secrets.get("MASTER_DASHBOARD_URL", _master_url)
    except Exception:
        pass
    st.markdown(f"[← Back to Master Dashboard]({_master_url})")
    st.divider()
    st.header("Company Selection")
    company_name = st.text_input("Company name", value=st.session_state.get("company_name", ""))
    symbol = st.text_input("Symbol (NSE: SYMBOL.NS, BSE: SYMBOL.BO)", value=st.session_state.get("symbol", ""))

    if st.button("🔎 Search symbol by name", use_container_width=True) and company_name:
        results = fmp_client.search(company_name, limit=8) or []
        india_results = [r for r in results if r.get("exchangeShortName") in ("NSE", "BSE")]
        st.session_state["search_results"] = india_results or results

    if st.session_state.get("search_results"):
        for r in st.session_state["search_results"]:
            if st.button(f"{r['symbol']} — {r['name']} ({r.get('exchangeShortName', '?')})", key=f"pick_{r['symbol']}"):
                st.session_state["symbol"] = r["symbol"]
                st.session_state["company_name"] = r["name"]
                st.rerun()

    st.markdown("---")
    run_clicked = st.button("🚀 Run Screening", type="primary", use_container_width=True,
                             disabled=not (company_name and symbol))

if run_clicked:
    with st.spinner(f"Screening {company_name} ({symbol})..."):
        profile = fmp_client.profile(symbol)
        company_id = repo.get_or_create_company(
            DB_PATH, company_name, symbol,
            exchange=(profile or {}).get("exchangeShortName", ""),
            isin=(profile or {}).get("isin", ""),
            sector=(profile or {}).get("sector", ""),
            industry=(profile or {}).get("industry", ""),
        )

        agent_results = {
            "financial": financial_agent.run(company_name, symbol),
            "promoter": promoter_agent.run(company_name, symbol),
            "rpt": rpt_agent.run(company_name, symbol),
            "governance": governance_agent.run(company_name, symbol, DB_PATH, company_id),
            "auditor": auditor_agent.run(company_name, symbol),
            "market": market_agent.run(company_name, symbol),
            "announcements": announcement_agent.run(company_name, symbol),
            "narrative": narrative_agent.run(company_name, symbol),
        }
        correlator_result = evidence_correlator.run(agent_results)

        # Provenance persistence: record a source + evidence row for every
        # signal that actually had real evidence attached.
        for agent_name, result in agent_results.items():
            for s in result.get("signals", []):
                for ev in s.get("evidence", []):
                    source_id = repo.add_source(
                        DB_PATH, company_id, ev.get("source_key", agent_name), ev.get("source_name", agent_name),
                        source_type=ev.get("source_type", ""), document_title=ev.get("document_title", ""),
                        document_date=ev.get("document_date", ""), url=ev.get("url", ""),
                        page=str(ev.get("page", "")),
                    )
                    repo.add_evidence(
                        DB_PATH, company_id, agent_name, s["signal_id"],
                        s.get("observation", ""), value=s.get("status"), confidence=s.get("confidence", ""),
                        source_id=source_id,
                    )

        triggered_count = correlator_result["investigation_priority"]["rules_triggered"]
        repo.log_screening_run(DB_PATH, company_id, list(agent_results.keys()), triggered_count)

        st.session_state["profile"] = profile
        st.session_state["company_id"] = company_id
        st.session_state["agent_results"] = agent_results
        st.session_state["correlator_result"] = correlator_result
        st.session_state["company_name"] = company_name
        st.session_state["symbol"] = symbol

tabs = st.tabs([
    "Overview", "Financial Agent", "Promoter Agent", "RPT Agent", "Governance Agent",
    "Auditor Agent", "Liquidity & Market", "Corporate Announcements", "Narrative & Claims",
    "Management Communication", "Evidence Correlator", "Investigation Report", "Sources",
])

agent_results = st.session_state.get("agent_results")
correlator_result = st.session_state.get("correlator_result")
last_run = repo.get_last_run(DB_PATH, st.session_state["company_id"]) if st.session_state.get("company_id") else None

with tabs[0]:
    ui_overview.render(st.session_state.get("profile"), st.session_state.get("company_name", company_name or "—"),
                        st.session_state.get("symbol", symbol or "—"), correlator_result, last_run)

with tabs[1]:
    if agent_results: ui_financial.render(agent_results["financial"])
    else: st.info("Run a screening from the sidebar first.")

with tabs[2]:
    if agent_results: ui_promoter.render(agent_results["promoter"])
    else: st.info("Run a screening from the sidebar first.")

with tabs[3]:
    if agent_results: ui_rpt.render(agent_results["rpt"])
    else: st.info("Run a screening from the sidebar first.")

with tabs[4]:
    if agent_results: ui_governance.render(agent_results["governance"])
    else: st.info("Run a screening from the sidebar first.")

with tabs[5]:
    if agent_results: ui_auditor.render(agent_results["auditor"])
    else: st.info("Run a screening from the sidebar first.")

with tabs[6]:
    if agent_results: ui_market.render(agent_results["market"])
    else: st.info("Run a screening from the sidebar first.")

with tabs[7]:
    if agent_results: ui_announcements.render(agent_results["announcements"])
    else: st.info("Run a screening from the sidebar first.")

with tabs[8]:
    if agent_results: ui_narrative.render(agent_results["narrative"])
    else: st.info("Run a screening from the sidebar first.")

with tabs[9]:
    if st.session_state.get("company_id"):
        ui_communication.render(st.session_state.get("company_name", ""), st.session_state.get("symbol", ""),
                                 DB_PATH, st.session_state["company_id"])
    else:
        st.info("Run a screening from the sidebar first (needed to link this analysis to a company record).")

with tabs[10]:
    if correlator_result: ui_evidence.render(correlator_result)
    else: st.info("Run a screening from the sidebar first.")

with tabs[11]:
    if agent_results and correlator_result:
        ui_report.render(st.session_state.get("company_name", ""), st.session_state.get("symbol", ""),
                          agent_results, correlator_result)
    else:
        st.info("Run a screening from the sidebar first.")

with tabs[12]:
    ui_sources.render()
