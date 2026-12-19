"""
MiroFish dashboard: one screen, coverage and context first, answer first.

    Honesty strip   Always on top: what our own test found and that this is scenario context, not a forecast.
    Ask             Coverage (Nifty 50, Whole universe, A sector, One stock), an event card, a horizon and a view.
                    Under Advanced: direction, tags, as-of date, minimum past events, liquid stocks only, live mode.
    Answer          In plain words (scoped to the coverage), Context chips, Who is affected, Scenario levels, Compare.
    Analysts        The headline read, then tabs:
                    Scenarios | Past events | Replay with outcome (past events only) | Experts & consensus |
                    Evidence | Run details | Report | Scorecard | How it works.

Run:  streamlit run app/mirofish_dashboard.py     (from the mirofish folder)

Changing the coverage, event card, horizon or view never reruns the pipeline: those views come from the study (engine,
saved run or a labelled sample) and are cached. Press "Run full analysis" for the analyst layer.
The artifact JSON is read defensively: a missing field shows "not available in this run" instead of raising.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import streamlit as st

_APP = Path(__file__).resolve().parent
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))
# Make the package importable without installing it (hosted deployments).
_SRC = _APP.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

st.set_page_config(page_title="MiroFish", page_icon=":material/hub:", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    section[data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    div[data-testid="stMetric"] {
        background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 10px 14px;
    }
    div[data-testid="stMetricLabel"] * { color: #8b949e !important; }
    div[data-testid="stMetricValue"] * { color: #f0f6fc !important; }
    div[data-testid="stMetricDelta"] * { color: #7ee787 !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #161b22; border: 1px solid #30363d; border-radius: 6px 6px 0 0; color: #8b949e;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f6feb !important; color: #ffffff !important; border-color: #1f6feb !important;
    }
</style>
""", unsafe_allow_html=True)

import mf_context_panel  # noqa: E402
import mf_coverage as cov  # noqa: E402
import mf_forecast_home as fch  # noqa: E402
import mf_forecast_pages as fcp  # noqa: E402
import mf_forecast_view as fcv  # noqa: E402
import mf_testdate as fct  # noqa: E402
import mf_data as mf  # noqa: E402
import mf_impact_views  # noqa: E402
import mf_runner  # noqa: E402
import mf_views  # noqa: E402

MODE_DATE, MODE_EVENT = "Market view for a date", "Test an event"
DIRECTION_LABELS = {"Not specified": None, "Up": "UP", "Down": "DOWN", "Hold": "HOLD"}
DIRECTION_OF = {None: "Not specified", "NONE": "Not specified", "UP": "Up", "DOWN": "Down", "HOLD": "Hold"}
CUSTOM = "custom"
DEFAULT_PRESET = "hindenburg_adani_2023"
CARDS = [("rbi_hike_2026_10", "RBI rate hike"), ("budget_2025", "Budget day"), ("hindenburg_adani_2023", "Hindenburg / Adani"),
         ("covid_who_pandemic_2020", "COVID crash")]
HORIZON_LABELS = {1: "Next day", 5: "Next week", 21: "Next month"}
BASES = [mf_impact_views.BASIS_REL, mf_impact_views.BASIS_ABS]


@st.cache_resource(show_spinner=False)
def _warm() -> bool:
    mf_runner.warm_imports()
    return True


@st.cache_data(show_spinner=False)
def _presets(mtime: float) -> list[dict]:
    return mf_runner.presets()


def presets() -> list[dict]:
    try:
        return _presets(mf_runner.CATALOGUE.stat().st_mtime)
    except OSError:
        return []


# ---------------------------------------------------------------------------
# Ask panel
# ---------------------------------------------------------------------------

def apply_preset() -> None:
    chosen = next((p for p in presets() if p["id"] == st.session_state.get("preset")), None)
    if chosen:
        st.session_state.update(ev_title=chosen["title"], ev_desc=chosen["description"], ev_type=chosen["event_type"],
                                ev_date=chosen["event_date"], ev_symbols="", ev_sectors="",
                                ev_direction=DIRECTION_OF.get(chosen.get("direction"), "Not specified"), ev_tags=list(chosen.get("tags") or []))
    else:  # a custom event starts without a direction or tags borrowed from the previous preset
        st.session_state.update(ev_direction="Not specified", ev_tags=[])


def pick_card(preset_id: str) -> None:
    st.session_state["preset"] = preset_id
    apply_preset()


def init_state(catalogue: list[dict]) -> None:
    st.session_state.setdefault("mode", MODE_EVENT)
    st.session_state.setdefault("cov_kind", cov.DEFAULT_KIND)
    st.session_state.setdefault("horizon", 21)
    st.session_state.setdefault("basis", BASES[0])
    if "preset" not in st.session_state:
        ids = [p["id"] for p in catalogue]
        st.session_state["preset"] = DEFAULT_PRESET if DEFAULT_PRESET in ids else (ids[0] if ids else CUSTOM)
        if ids:
            apply_preset()
    for key, value in (("ev_title", ""), ("ev_desc", ""), ("ev_type", "OTHER"), ("ev_date", date.today()),
                       ("ev_symbols", ""), ("ev_sectors", ""), ("ev_direction", "Not specified"), ("ev_tags", [])):
        st.session_state.setdefault(key, value)


def build_request() -> dict | None:
    """The event the study views are about, read from the Ask panel's state; None for a market view without an event."""
    ss = st.session_state
    if ss.get("mode") == MODE_DATE:
        return None
    ev_date = ss["ev_date"]
    as_of = ev_date if ev_date <= date.today() else date.today()
    override = ss.get("adv_asof")
    if isinstance(override, date) and ev_date <= override <= date.today():
        as_of = override
    return {"title": (ss.get("ev_title") or "").strip() or "Custom event", "event_type": ss["ev_type"], "event_date": ev_date,
            "as_of": as_of, "direction": DIRECTION_LABELS.get(ss.get("ev_direction")), "tags": tuple(ss.get("ev_tags") or ()),
            "horizon": ss.get("horizon") or 21, "basis": ss.get("basis") or BASES[0], "min_analogues": int(ss.get("adv_min") or 3)}


def peek_run() -> dict | None:
    """The run the page will show, found before the sidebar is drawn (the Ask panel needs it only as a fallback data source)."""
    path = st.session_state.get("run_choice")
    if path:
        return mf.load_run(path)
    rows, _ = mf.list_runs()
    good = [r for r in rows if r["good"]]
    pick = (good or rows)[0] if rows else None
    return mf.load_run(pick["path"]) if pick else None


def event_cards(catalogue: list[dict]) -> None:
    by = {p["id"]: p for p in catalogue}
    cards = [(i, label) for i, label in CARDS if i in by] + [(CUSTOM, "Custom event")]
    cols = st.columns(len(cards))
    for col, (cid, label) in zip(cols, cards):
        selected = st.session_state.get("preset") == cid
        with col.container(border=True):
            st.markdown(f"**{label}**")
            p = by.get(cid)
            st.caption(f"{p['event_date']}  |  {mf_runner.type_label(p['event_type'])}" if p else "Describe your own event")
            st.button("Selected" if selected else "Use this", key=f"card_{cid}", type="primary" if selected else "secondary",
                      on_click=pick_card, args=(cid,), width="stretch")


def event_details_form() -> None:
    c1, c2 = st.columns([3, 2])
    c1.text_input("Title", key="ev_title")
    c2.selectbox("Event type", mf_runner.EVENT_TYPES, key="ev_type", format_func=mf_runner.type_label)
    st.text_area("Description", key="ev_desc", height=80)
    d1, d2, d3 = st.columns(3)
    d1.date_input("Event date", key="ev_date", min_value=date(2000, 1, 1), max_value=date(2035, 12, 31))
    d2.text_input("Symbols", key="ev_symbols", placeholder="RELIANCE.NS, TCS.NS")
    d3.text_input("Sectors", key="ev_sectors", placeholder="ENERGY, METAL")


def ask_panel() -> tuple[dict | None, dict]:
    """Draws the Ask panel. Returns (the run request when Run was pressed and the form is valid, the current selections)."""
    catalogue = presets()
    init_state(catalogue)
    request = None
    ctl: dict = {"mode": st.session_state["mode"]}
    with st.container(border=True):
        def stock_options() -> dict[str, str]:
            req = build_request()
            if not req:
                return {}
            return cov.stock_choices(cov.get_overview(cov.universe_scope(), req, peek_run())["ei"])

        ctl["scope"] = cov.render_controls(stock_options)
        ctl["cov_slot"] = st.container()
        event_form = None
        if st.session_state["mode"] == MODE_EVENT:
            st.markdown("**Event**")
            event_cards(catalogue)
            details_main = st.container()
            c1, c2 = st.columns(2, vertical_alignment="bottom")
            c1.segmented_control("Horizon", list(HORIZON_LABELS), key="horizon", required=True, format_func=HORIZON_LABELS.get,
                                 help="How far after the event to look: 1 trading day, 5 (a week) or 21 (about a month).")
            c2.segmented_control("View", BASES, key="basis", required=True,
                                 help="Versus the Nifty: how much better or worse than the market index. Price levels: rupee levels.")
        else:
            details_main = st.container()

        with st.expander("Advanced"):
            st.segmented_control("What would you like to run?", [MODE_EVENT, MODE_DATE], key="mode", required=True)
            as_of = date.today()
            if st.session_state["mode"] == MODE_DATE:
                as_of = st.date_input("Date", value=date.today(), max_value=date.today(), key="asof", help="Only data up to this date is used.")
                st.caption("A read of the whole market on that day, with no specific event. Coverage views need an event.")
            else:
                ids = [CUSTOM] + [p["id"] for p in catalogue]
                labels = {p["id"]: f"{p['event_date']}  |  {mf.safe_text(p['title'])}" for p in catalogue}
                labels[CUSTOM] = "Custom event"
                st.selectbox("Browse all catalogue events", ids, key="preset", format_func=lambda i: labels.get(i, i), on_change=apply_preset,
                             help="Pick any past event, or choose Custom event to describe your own.")
                details_adv = st.container()
                st.segmented_control("Direction", list(DIRECTION_LABELS), key="ev_direction", required=True,
                                     help="For example, a rate hike is Up and a cut is Down. It is used only to compare the event "
                                          "with past events that moved the same way.")
                tag_options = sorted({t for p in catalogue for t in p["tags"]} | set(st.session_state.get("ev_tags") or []))
                st.multiselect("Tags", tag_options, key="ev_tags", help="Narrows the comparison to past events with the same tags.")
                a1, a2 = st.columns(2)
                a1.date_input("As-of date (optional)", value=None, max_value=date.today(), key="adv_asof",
                              help="Only data up to this date is used. Leave empty to use the event date, or today for a future event.")
                a2.number_input("Minimum past events", min_value=1, max_value=20, value=3, step=1, key="adv_min",
                                help="With fewer similar past events than this, the evidence is shown as thin.")
                st.checkbox("Liquid stocks only", key="impact_liquid",
                            help="Hides stocks that trade less than about 10 crore rupees a day from the stock table and map. "
                                 "Their figures are less reliable.")
                ev_date = st.session_state["ev_date"]
                override = st.session_state.get("adv_asof")
                if isinstance(override, date) and override < ev_date:
                    st.caption("The as-of date is before the event, so it is ignored: the event would not be known yet.")
                replay = ev_date <= date.today()
                now = build_request()
                as_of = now["as_of"] if now else date.today()
                st.caption(f"Past event: the result uses only what was known up to {as_of}, so you can compare it with what happened next." if replay
                           else "A future event: the result is made as of today.")
                event_form = {"title": st.session_state["ev_title"].strip(), "description": st.session_state["ev_desc"].strip(),
                              "event_type": st.session_state["ev_type"], "event_date": ev_date,
                              "symbols": mf_runner.parse_list(st.session_state["ev_symbols"]),
                              "sectors": mf_runner.parse_list(st.session_state["ev_sectors"]),
                              "direction": DIRECTION_LABELS.get(st.session_state["ev_direction"]),
                              "tags": list(st.session_state.get("ev_tags") or [])}
                with (details_main if st.session_state["preset"] == CUSTOM else details_adv):
                    event_details_form()
            live_slot = st.container()

        left, right = st.columns([1, 2], vertical_alignment="center")
        clicked = left.button("Run full analysis", type="primary", key="run_go", icon=":material/play_arrow:", width="stretch")
        right.caption("The views below update as soon as you change a choice. Run adds the analyst layer: experts, scenarios and the report.")
        slot = st.container()
    # Filled last: checking for a live key may import the package, and the panel above is already on screen.
    live_ok, live_reason = mf_runner.live_status()
    with live_slot:
        live = st.toggle("Use the AI model", value=live_ok, key="live_toggle", disabled=not live_ok,
                         help="Off: rule-based agents, no network calls. On: the language model writes the expert views, scenarios and "
                              "explanation on top of the same local data. If it is slow or fails, the offline run is shown instead.")
        st.caption(("AI model on: about a minute, under 25 US cents a run. Data stays local and repeatable." if live and live_ok else
                    "Offline demo: rule-based agents, no network calls.") + ("" if live_ok else f" {live_reason}"))
    ctl["req"] = build_request()
    if clicked:
        if event_form is not None and not event_form["title"]:
            slot.error("Give the event a title, or pick a preset.")
        else:
            request = {"as_of": as_of, "offline": True, "ai": bool(live and live_ok), "event": event_form, "slot": slot}
    return request, ctl


def execute(request: dict) -> None:
    """Runs the pipeline inside a status box with per-wave progress, then selects the new run."""
    with request["slot"]:
        status = st.status("Starting the run", expanded=True)
        bar = status.progress(0.0)
        state = {"total": 0}

        def on_wave(i: int, total: int, names: list[str]) -> None:
            state["total"] = total
            bar.progress(min((i - 1) / max(total, 1), 1.0))
            status.update(label=f"Wave {i} of {total}")
            status.write(f"Wave {i} of {total}: {', '.join(names)}")

        try:
            path, note = mf_runner.run_with_fallback(request["as_of"], bool(request.get("ai")), request["event"],
                                                     on_wave=on_wave, on_skip=lambda m: status.write(f"Skipped: {m}"))
            if note:
                status.write(note)
        except Exception as exc:  # the page must stay usable whatever the pipeline raises
            status.update(label="The run failed", state="error")
            st.error(f"The pipeline raised an error: {exc}")
            return
        bar.progress(1.0)
        status.update(label=f"Run complete ({state['total']} waves)", state="complete", expanded=False)
    st.session_state["run_choice"] = str(path)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar(rows: list[dict], bad: int) -> dict | None:
    """Past-run picker and status chips. Returns the artifact being viewed, or None."""
    sb = st.sidebar
    sb.markdown("### MiroFish")
    sb.caption("Event-conditioned market scenarios with honest uncertainty.")
    show_all = sb.toggle("Show incomplete and test runs", key="show_all")
    good = [r for r in rows if r["good"]]
    default = (good or rows)[0] if rows else None
    paths = {r["path"] for r in rows}
    if st.session_state.get("run_choice") not in paths:
        st.session_state["run_choice"] = default["path"] if default else None
    chosen = st.session_state["run_choice"]
    shown = [r for r in rows if show_all or r["good"] or r["path"] == chosen]
    by_path = {r["path"]: r for r in rows}
    if shown:
        sb.selectbox("Past runs", [r["path"] for r in shown], key="run_choice", format_func=lambda p: mf.run_label(by_path.get(p, {})))
        hidden = len(rows) - len(shown)
        sb.caption(f"{len(rows)} saved run(s)" + (f", {hidden} hidden (incomplete or test)." if hidden else "."))
    else:
        sb.caption("No saved runs yet.")
    if bad:
        sb.caption(f"{bad} JSON file(s) in the runs folder are not run artifacts and were ignored.")
    art = mf.load_run(chosen) if chosen else None
    if chosen and art is None:
        sb.error("That run file could not be read.")
    record = mf.run_record_line(art, chosen) if art else None
    if record:
        sb.caption(record)
    return art


def status_chips(art: dict | None) -> None:
    live_ok, _ = mf_runner.live_status()
    with st.sidebar:
        st.markdown("**Status**")
        if art is None:
            st.badge("No run selected", color="gray")
        else:
            decision, consensus, summary = mf.output(art, "decision_intelligence"), mf.output(art, "swarm_consensus"), mf.summary_of(art)
            quality = mf.output(art, "market_data").get("quality") or ""
            st.badge(f"Data: {mf.title(quality) if quality else 'unknown'}", color="orange" if str(quality).upper() == "SYNTHETIC" else "green",
                     icon=":material/database:")
            offline = summary.get("offline")
            used_llm = (summary.get("llm_calls") or 0) > 0
            st.badge("Models: live AI" if (offline is False or (offline and used_llm)) else "Models: offline, rule-based" if offline else "Models: unknown",
                     color="blue", icon=":material/psychology:")
            label, calibrated = mf.confidence_kind(decision, consensus)
            st.badge(f"Confidence: {label}", color="green" if calibrated else "orange", icon=":material/rule:")
        st.badge("Live mode available" if live_ok else "Live mode off (no key)", color="green" if live_ok else "gray")
        st.caption("Research prototype. Not investment advice.")


# ---------------------------------------------------------------------------
# Answer: coverage-scoped views
# ---------------------------------------------------------------------------

def render_answer(ctl: dict, art: dict | None) -> dict:
    """Plain words, Context, Who is affected, Scenario levels and Compare for the chosen coverage.
    Returns the extras the report needs (coverage text, chips, the selected view)."""
    import pandas  # noqa: F401  # waits for the background import to finish: plotly reads pandas from sys.modules without a lock

    scope, req = ctl["scope"], ctl["req"]
    extras: dict = {"scope": scope}
    if scope is None:
        with ctl["cov_slot"]:
            st.caption("Pick a stock to see its view.")
        st.info("Pick a stock above to see how it tended to move after events like this.")
        return extras
    if req is None:
        with ctl["cov_slot"]:
            st.caption("Coverage views need an event. Switch to Test an event under Advanced.")
        st.info("Coverage views are about an event. Switch to Test an event under Advanced to see them.")
        return extras

    with st.spinner("Reading the past-event study (the first time can take a minute)", show_time=False):
        ov = cov.get_overview(scope, req, art)
    ei, source = ov["ei"], ov["source"]
    lines = cov.coverage_lines(scope, ei, ov["coverage"], source)
    with ctl["cov_slot"]:
        for line in lines:
            st.caption(line)
        if ov["note"]:
            st.caption(ov["note"])
    event = {"title": req["title"], "event_type": req["event_type"], "event_date": req["event_date"].isoformat(),
             "direction": req["direction"]}
    st.subheader(f"What the past suggests: {scope.label()}")
    mf_impact_views.render_plain_card(art, ei=ei, event=event, scope=scope, source=source, min_analogues=req["min_analogues"])

    ctx = {"scope": scope, "req": req, "ei": ei, "source": source, "horizon": req["horizon"], "basis": req["basis"],
           "min_analogues": req["min_analogues"]}
    mf_impact_views.render_scope_sections(ctx)

    with st.expander("Market context (for orientation only)", expanded=False):
        info = mf_context_panel.render_panel(scope, req["as_of"])

    view_info = cov.get_view(scope, req, mf_impact_views.current_subject_id(scope))
    extras.update(ei=ei, event=event, min_analogues=req["min_analogues"], coverage_lines=lines, source=source,
                  chips=mf_context_panel.chips_for_report(info.get("bundle")), chips_sample=bool(info.get("sample")),
                  view=view_info["view"], view_source=view_info["source"], basis="relative" if req["basis"] == BASES[0] else "absolute",
                  honesty=cov.honesty_text(view_info["view"]))
    return extras


# ---------------------------------------------------------------------------
# Level 3: analysts
# ---------------------------------------------------------------------------

def render_analysts(art: dict | None, has_runs: bool, extras: dict) -> None:
    if art is None:
        st.info("No run to show yet. Pick a market date or an event above and press Run full analysis." if not has_runs
                else "The selected run could not be shown. Pick another run in the sidebar, or press Run full analysis.")
        tabs = st.tabs(["Scorecard", "How it works"])
        with tabs[0]:
            mf_views.render_scorecard()
        with tabs[1]:
            mf_views.render_how_it_works()
        return

    st.subheader("Expert view")
    mf_views.render_headline(art)
    st.caption("The AI experts' read of the same event, in one line.")
    with st.expander("Details for analysts: scenarios, past events, experts, evidence, report, scorecard", expanded=False):
        _analyst_tabs(art, extras)


def _analyst_tabs(art: dict, extras: dict) -> None:
    replay = None
    if mf.event_of(art):
        import mf_replay
        replay = mf_replay.replay_outcome(art)
    names = ["Scenarios", "Past events"] + (["Replay with outcome"] if replay else []) + [
        "Experts & consensus", "Evidence", "Run details", "Report", "Scorecard", "How it works"]
    tabs = dict(zip(names, st.tabs(names)))
    with tabs["Scenarios"]:
        mf_views.render_scenarios(art)
    with tabs["Past events"]:
        mf_views.render_past_events(art)
    if replay:
        with tabs["Replay with outcome"]:
            mf_views.render_replay(art, replay)
    with tabs["Experts & consensus"]:
        mf_views.render_experts(art)
    with tabs["Evidence"]:
        mf_views.render_evidence(art)
    with tabs["Run details"]:
        mf_views.render_run_details(art)
    with tabs["Report"]:
        mf_impact_views.render_report(art, replay, extras)
    with tabs["Scorecard"]:
        mf_views.render_scorecard()
    with tabs["How it works"]:
        mf_views.render_how_it_works()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_warm()
st.title("MiroFish")
st.caption("Indian equities: ranges around the events that move them.")

_with_pack = fcv.has_pack()
st.session_state.setdefault("main_view", fcv.VIEW_TODAY if _with_pack else fcv.VIEW_ANALYSIS)
if _with_pack and st.session_state["main_view"] not in fcv.views() and st.session_state["main_view"] != fcv.VIEW_REPLAY:
    st.session_state["main_view"] = fcv.VIEW_TODAY      # the workbench is hidden unless enabled; a stale choice falls back to Today
_view = (st.segmented_control("Section", fcv.views(), key="main_view", required=True, label_visibility="collapsed", width="stretch") if _with_pack
         else fcv.VIEW_ANALYSIS)     # without a forecast pack there is only the analysis, and no switch to draw
if _view != fcv.VIEW_ANALYSIS:
    _pack = fcv.get_pack()
    if _pack is None:
        st.info("The forecast data is missing or could not be read. Rebuild it with scripts/build_forecast_pack.py.")
    else:
        fcv.restore_state()           # keep the choices made on this page while the user visits another
        if _view == fcv.VIEW_TODAY:
            fch.render_today(_pack)
        elif _view == fcv.VIEW_FORECAST:
            fcp.render_forecast(_pack)
        elif _view == fcv.VIEW_EVENTS:
            fch.render_events(_pack)
        elif _view == fcv.VIEW_REPLAY:
            fcp.render_replay(_pack)
        elif _view == fcv.VIEW_TESTDATE:
            fct.render_test_date(_pack)
        elif _view == fcv.VIEW_ABOUT:
            fcp.render_about(_pack)
        else:
            fcp.render_accuracy(_pack)
        fcv.remember_state()
    st.stop()

strip = st.empty()
strip.warning(cov.honesty_text(), icon=":material/rule:")  # the workbench's own honesty line, replaced below by the producer's wording
request, ctl = ask_panel()      # first paint: nothing slow has run yet
if request:
    execute(request)
rows, bad = mf.list_runs()
art = sidebar(rows, bad)
status_chips(art)
extras = render_answer(ctl, art)
if extras.get("honesty"):
    strip.warning(extras["honesty"], icon=":material/rule:")
render_analysts(art, bool(rows), extras)
