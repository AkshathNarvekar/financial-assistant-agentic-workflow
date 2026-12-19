"""Headless tests for the MiroFish Streamlit dashboard (app/mirofish_dashboard.py).

They use Streamlit's AppTest against small run artifacts kept under tests/fixtures, with the runs folder
pointed at a temp directory through MIROFISH_RUNS_DIR (nothing is ever written to data/runs).
Skipped when the `ui` extra is missing.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
SCRIPT = str(APP / "mirofish_dashboard.py")
EVENT_FIXTURE = ROOT / "tests" / "fixtures" / "run_event_fixture.json"   # complete, event run, 20 agents
IMPACT_FIXTURE = ROOT / "tests" / "fixtures" / "impact_fixture.json"     # outputs.event_impact, invented numbers (_fixture key)
OLD_FIXTURE = ROOT / "tests" / "fixtures" / "run_offline_fixture.json"   # older schema, 18 agents, carries old wording
GOOD = "run_20260101T000000_aaaaaa.json"
FORBIDDEN = re.compile(r"(?<![\w-])(?:buy|sell|overweight|underweight|exposure|position[- ]siz\w*)(?![\w-])", re.IGNORECASE)
FORBIDDEN_STRICT = re.compile(r"(?<![\w-])(?:buy|sell|targets?|stops?|entry|exit|exposure|overweight|underweight|position[- ]siz\w*)(?![\w-])", re.IGNORECASE)
TAB_NAMES = ["Scenarios", "Past events", "Experts & consensus", "Evidence", "Run details", "Report", "Scorecard", "How it works"]

if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from helpers.wording import scan_text, scan_text_allowing_prohibitions  # noqa: E402


@pytest.fixture
def runs(tmp_path, monkeypatch):
    import streamlit as st

    import mf_context_panel
    import mf_coverage
    import mf_data
    import mf_impact

    shutil.copy(EVENT_FIXTURE, tmp_path / GOOD)
    monkeypatch.setattr(mf_coverage, "engine_functions", lambda: (None, None, None))  # the study engine is tested on its own
    monkeypatch.setattr(mf_context_panel, "builder", lambda: None)                    # sample context, no price panel read
    monkeypatch.setenv("MIROFISH_RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(mf_impact, "VALIDATION_PATH", tmp_path / "docs" / "impact_validation.json")  # absent unless a test writes it
    monkeypatch.setattr(mf_impact, "price_history", lambda symbol: None)
    monkeypatch.setattr(mf_data, "expected_agents", lambda: 20)  # the fixtures hold 20 agents; the live DAG now has 21 (event_impact)
    st.cache_data.clear()
    _no_history(monkeypatch)
    return tmp_path


def _no_history(monkeypatch, history=None):
    import mf_replay

    monkeypatch.setattr(mf_replay, "benchmark_history", lambda: history)


def _history():
    """Weekday closes from 2022-06-01 for 700 sessions, rising by one point a day from 1000."""
    d, dates, closes = date(2022, 6, 1), [], []
    while len(dates) < 700:
        if d.weekday() < 5:
            dates.append(d)
            closes.append(1000.0 + len(dates))
        d += timedelta(days=1)
    return dates, closes, "^NSEI"


def _app() -> AppTest:
    os.environ["MIROFISH_WORKBENCH"] = "1"          # the workbench is hidden from the navigation unless enabled
    at = AppTest.from_file(SCRIPT, default_timeout=90)
    at.session_state["main_view"] = "Analyst workbench"      # these tests are about the analysis view; the Forecast views have their own tests
    return at


def _offline(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from mirofish.core import config as cfg

    monkeypatch.setattr(cfg, "_load_dotenv", lambda root: None)  # never read the project's env file in a test


def _text(at: AppTest) -> str:
    parts = []
    for name in ("markdown", "caption", "warning", "info", "error", "success", "subheader", "header", "title", "badge"):
        parts += [str(e.value) for e in getattr(at, name, [])]
    parts += [f"{m.label} {m.value}" for m in at.metric]
    parts += [str(e.label) for e in at.expander]
    return "\n".join(parts)


def _metrics(at: AppTest) -> dict:
    return {m.label: m.value for m in at.metric}


CONTRACT_CAPTION = " No targets or stops."  # the frozen ScenarioView caption: a disclaimer that names the words to deny them


def _all_text_incl_tables(at: AppTest) -> str:
    return (_text(at) + "\n" + "\n".join(df.value.to_string() for df in at.dataframe)).replace(CONTRACT_CAPTION, "")


def _artifacts(folder: Path) -> list[Path]:
    """Run artifacts in a folder, without the manifest written beside each one."""
    return [p for p in folder.glob("run_*.json") if not p.name.endswith(".manifest.json")]


def _edit(path: Path, fn) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


# ---------------------------------------------------------------------------
# Landing
# ---------------------------------------------------------------------------

def test_default_landing_shows_the_ask_panel_and_the_headline_answer(runs):
    at = _app().run()
    assert not at.exception
    assert at.segmented_control(key="mode").value == "Test an event"
    assert at.button(key="run_go").label == "Run full analysis"
    assert at.selectbox(key="preset").value == "hindenburg_adani_2023"
    assert at.text_input(key="ev_title").value.startswith("Hindenburg")
    assert any("Standing aside" in w.value for w in at.warning)
    metrics = _metrics(at)
    assert metrics["Confidence used"] == "37%" and metrics["Gate"] == "55%"
    text = _text(at)
    assert "RAW, uncalibrated" in text and "SYNTHETIC" in text and "REAL" in text
    assert [t.label for t in at.tabs] == TAB_NAMES  # no replay tab without local history


def test_default_run_is_the_latest_good_one_not_a_newer_broken_or_test_run(runs):
    shutil.copy(OLD_FIXTURE, runs / "run_20270101T000000_cccccc.json")      # newest, but only 18 agents
    shutil.copy(EVENT_FIXTURE, runs / "run_20270102T000000_test_dddddd.json")  # looks like a test artifact
    for p in (runs / "run_20270101T000000_cccccc.json", runs / "run_20270102T000000_test_dddddd.json"):
        os.utime(p, (p.stat().st_atime, p.stat().st_mtime + 1000))
    at = _app().run()
    assert not at.exception
    assert at.selectbox(key="run_choice").value.endswith(GOOD)
    assert len(at.selectbox(key="run_choice").options) == 1
    at.toggle(key="show_all").set_value(True).run()
    assert len(at.selectbox(key="run_choice").options) == 3


def test_every_tab_renders_and_no_instruction_wording_is_ever_shown(runs):
    shutil.copy(OLD_FIXTURE, runs / "run_20270101T000000_cccccc.json")  # still carries exposure and overweight fields
    at = _app().run()
    at.toggle(key="show_all").set_value(True).run()
    for path in sorted(str(p) for p in _artifacts(runs)):
        at.selectbox(key="run_choice").set_value(path).run()
        assert not at.exception
        assert not FORBIDDEN.search(_all_text_incl_tables(at)), path


def test_date_view_run_without_an_event_has_no_event_wording(runs):
    def strip(d):
        d["summary"]["event"] = None
        d["outputs"].pop("event_analogue")
    _edit(runs / GOOD, strip)
    at = _app().run()
    assert not at.exception
    assert "Market view" in _text(at)
    assert [t.label for t in at.tabs][:2] == ["Scenarios", "Past events"]
    assert any("No event was supplied" in e.value or "not available" in e.value for e in at.info)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

def test_scenarios_tab_shows_probabilities_weighted_move_and_a_reference_band(runs):
    at = _app().run()
    metrics = _metrics(at)
    assert metrics["Probability-weighted move"] == "+1.25%" and metrics["Dispersion"] == "3.83 pp"
    text = _text(at)
    assert "Continuation" in text and "34%" in text
    assert "all-days middle half" in text  # LOW_SAMPLE study: the band falls back to all days and says so


def test_past_events_tab_has_matches_bands_and_the_low_sample_warning(runs):
    at = _app().run()
    assert any("LOW_SAMPLE" in w.value for w in at.warning)
    frames = [df.value for df in at.dataframe]
    matched = next(f for f in frames if "Event" in f.columns and "Source" in f.columns)
    assert list(matched["Event"]) == ["Hindenburg report on SEBI chair Madhabi Buch"]
    bands = next(f for f in frames if "All days median (%)" in f.columns)
    assert list(bands["Horizon"]) == ["1 day", "5 days", "21 days", "63 days"]


def test_experts_tab_lists_votes_and_entropy(runs):
    at = _app().run()
    votes = next(df.value for df in at.dataframe if "Voter" in df.value.columns)
    assert len(votes) == 6
    assert _metrics(at)["Disagreement"] == "0.40"
    assert any("contested" in w.value for w in at.warning)


def test_evidence_filter_by_agent(runs):
    at = _app().run()
    total = len(next(df.value for df in at.dataframe if "Claim" in df.value.columns))
    assert total > 10
    at.multiselect(key="evidence_agents").set_value(["market_regime"]).run()
    shown = next(df.value for df in at.dataframe if "Claim" in df.value.columns)
    assert 0 < len(shown) < total and set(shown["Agent"]) == {"market_regime"}


def test_run_details_lists_every_agent(runs):
    at = _app().run()
    table = next(df.value for df in at.dataframe if "LLM calls" in df.value.columns)
    assert len(table) == 20 and {"Status", "Data", "Time (ms)"} <= set(table.columns)


# ---------------------------------------------------------------------------
# Replay with outcome
# ---------------------------------------------------------------------------

def test_replay_tab_appears_for_a_past_event_with_history_and_is_labelled_hindsight(runs, monkeypatch):
    _no_history(monkeypatch, _history())
    at = _app().run()
    assert not at.exception
    assert "Replay with outcome" in [t.label for t in at.tabs]
    metrics = _metrics(at)
    assert metrics["After 1 day"].startswith("+") and metrics["After 63 days"].startswith("+")
    text = _text(at)
    assert "Hindsight, single case" in text and "does not validate" in text


def test_replay_is_absent_without_history_or_for_a_future_event(runs, monkeypatch):
    at = _app().run()
    assert "Replay with outcome" not in [t.label for t in at.tabs]
    _no_history(monkeypatch, _history())
    _edit(runs / GOOD, lambda d: d["summary"]["event"].update(event_date=(date.today() + timedelta(days=30)).isoformat()))
    import streamlit as st

    st.cache_data.clear()
    at = _app().run()
    assert "Replay with outcome" not in [t.label for t in at.tabs]


def test_realised_returns_follow_the_analogue_agent_convention():
    import mf_replay

    dates, closes, _ = _history()
    event = dates[100]
    before = mf_replay.realised_returns(dates, closes, event, after_close=False)
    assert before["t0_date"] == dates[99]                                  # last close before the event
    assert before["returns"][5] == pytest.approx((closes[104] / closes[99] - 1) * 100)
    after = mf_replay.realised_returns(dates, closes, event, after_close=True)
    assert after["t0_date"] == dates[100]                                  # last close on or before it
    assert mf_replay.realised_returns(dates[:50], closes[:50], dates[49], after_close=True) is None  # no session after T0
    short = mf_replay.realised_returns(dates[:105], closes[:105], event)
    assert short["returns"][5] is not None and short["returns"][63] is None


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def test_live_toggle_is_disabled_without_a_gemini_key_and_says_why(runs, monkeypatch):
    _offline(monkeypatch)
    at = _app().run()
    assert at.toggle(key="live_toggle").disabled is True
    assert any("GEMINI_API_KEY" in c.value for c in at.caption)


def test_event_presets_prefill_the_form(runs):
    at = _app().run()
    assert at.date_input(key="ev_date").value == date(2023, 1, 24)
    at.selectbox(key="preset").set_value("budget_2025").run()
    assert not at.exception
    assert at.text_input(key="ev_title").value == "Union Budget 2025-26"
    assert at.selectbox(key="ev_type").value == "BUDGET"
    assert at.date_input(key="ev_date").value == date(2025, 2, 1)


def test_an_event_run_needs_a_title(runs):
    at = _app().run()
    at.selectbox(key="preset").set_value("custom").run()
    at.text_input(key="ev_title").set_value("").run()
    at.button(key="run_go").click().run()
    assert any("title" in e.value for e in at.error)
    assert len(_artifacts(runs)) == 1


def test_offline_event_run_from_a_preset_saves_an_artifact_and_selects_it(runs, monkeypatch):
    _offline(monkeypatch)
    at = _app().run()
    at.button(key="run_go").click().run(timeout=240)
    assert not at.exception
    saved = [p for p in runs.glob("run_*.json") if p.name != GOOD and not p.name.endswith(".manifest.json")]
    assert len(saved) == 1
    assert at.selectbox(key="run_choice").value == str(saved[0])
    summary = json.loads(saved[0].read_text(encoding="utf-8"))["summary"]
    assert summary["event"]["title"].startswith("Hindenburg") and summary["as_of"] == "2023-01-24"
    assert summary["offline"] is True


def test_offline_date_run_saves_an_artifact_and_selects_it(runs, monkeypatch):
    _offline(monkeypatch)
    at = _app().run()
    at.segmented_control(key="mode").set_value("Market view for a date").run()
    assert not at.exception and at.date_input(key="asof")
    at.button(key="run_go").click().run(timeout=240)
    assert not at.exception
    saved = [p for p in runs.glob("run_*.json") if p.name != GOOD and not p.name.endswith(".manifest.json")]
    assert len(saved) == 1
    summary = json.loads(saved[0].read_text(encoding="utf-8"))["summary"]
    assert not summary.get("event") and summary["offline"] is True


# ---------------------------------------------------------------------------
# Missing and odd artifacts
# ---------------------------------------------------------------------------

def test_no_saved_runs_shows_an_empty_state_not_an_error(tmp_path, monkeypatch):
    import streamlit as st

    monkeypatch.setenv("MIROFISH_RUNS_DIR", str(tmp_path / "does_not_exist"))
    st.cache_data.clear()
    at = _app().run()
    assert not at.exception
    assert any("No run to show yet" in i.value for i in at.info)
    assert [t.label for t in at.tabs] == ["Scorecard", "How it works"]


def test_a_run_file_deleted_after_it_was_selected_falls_back_cleanly(runs):
    at = _app().run()
    chosen = at.selectbox(key="run_choice").value
    shutil.copy(EVENT_FIXTURE, runs / "run_20260105T000000_eeeeee.json")
    os.remove(chosen)
    at.run()
    assert not at.exception
    assert at.selectbox(key="run_choice").value.endswith("run_20260105T000000_eeeeee.json")
    os.remove(at.selectbox(key="run_choice").value)
    at.run()
    assert not at.exception
    assert any("No run to show yet" in i.value for i in at.info)


def test_a_non_artifact_json_file_is_ignored_not_fatal(runs):
    (runs / "notes.json").write_text('{"hello": 1}', encoding="utf-8")
    (runs / "broken.json").write_text("{not json", encoding="utf-8")
    at = _app().run()
    assert not at.exception
    assert any("not run artifacts" in c.value for c in at.caption)


def test_an_artifact_without_a_decision_or_stance_still_renders(tmp_path, monkeypatch):
    import streamlit as st

    (tmp_path / "run_20260101T000000_ffffff.json").write_text(
        json.dumps({"summary": {"run_id": "run_20260101T000000_ffffff"}, "outputs": {}}), encoding="utf-8")
    monkeypatch.setenv("MIROFISH_RUNS_DIR", str(tmp_path))
    st.cache_data.clear()
    _no_history(monkeypatch)
    at = _app().run()
    assert not at.exception
    at.toggle(key="show_all").set_value(True).run()
    assert not at.exception
    assert any("not available" in (e.value + " ") for e in list(at.info) + list(at.caption))
    assert len(at.selectbox(key="run_choice").options) == 1


def test_an_older_schema_row_in_the_listing_cannot_crash_the_picker(runs, monkeypatch):
    import mf_data

    old_row = {"path": str(runs / GOOD), "run_id": "old", "stance": "NEUTRAL", "acted": False}  # no event, mode, n_ok ...
    monkeypatch.setattr(mf_data, "_row_cached", lambda *a, **k: old_row)
    at = _app().run()
    assert not at.exception
    assert mf_data.run_label({"run_id": "x", "stance": "NEUTRAL"})  # unknown fields are ignored, missing ones defaulted
    assert mf_data.run_label({}) and mf_data.run_label({"event": "not a dict"})


def test_the_row_cache_is_keyed_on_a_schema_version():
    import inspect

    import mf_data

    assert "schema" in inspect.signature(mf_data._row_cached).parameters and mf_data.ROW_SCHEMA >= 2


def test_listing_reads_only_the_head_of_a_large_file(tmp_path):
    import mf_data

    p = tmp_path / "run_big.json"
    p.write_text('{"summary": {"run_id": "run_big", "as_of": "2024-01-02", "offline": true}, "outputs": {"x": [' + "1," * 100 + "TRUNCATED", encoding="utf-8")
    assert mf_data._read_summary(p)["run_id"] == "run_big"


# ---------------------------------------------------------------------------
# Report, scorecard, how it works
# ---------------------------------------------------------------------------

def test_the_report_is_self_contained_complete_and_free_of_instruction_wording():
    import mf_report

    art = json.loads(EVENT_FIXTURE.read_text(encoding="utf-8"))
    html = mf_report.build_report_html(art, {"returns": {1: -0.5, 5: 1.0, 21: 2.0, 63: None}, "benchmark": "^NSEI",
                                             "event_date": date(2023, 1, 24), "t0_date": date(2023, 1, 23)})
    for needle in ("Question", "Headline read", "Standing aside", "Scenarios", "Past events of the same type", "LOW_SAMPLE",
                   "Hindsight", "single case", "What to watch", "Limits", "not investment advice"):
        assert needle in html, needle
    assert "<script" not in html and "http://" not in html and 'src="http' not in html and "<link" not in html
    visible = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
    assert not FORBIDDEN.search(re.sub(r"<[^>]+>", " ", visible))


def test_report_tab_offers_a_download(runs):
    at = _app().run()
    assert any("Report" == t.label for t in at.tabs)
    assert not at.exception  # download_button has no AppTest handle; the build itself is covered above


def test_scorecard_says_how_to_generate_it_when_missing(runs, monkeypatch):
    import mf_scorecard

    monkeypatch.setattr(mf_scorecard, "PATH", runs / "nope.json")
    at = _app().run()
    assert any("scripts/backtest_scorecard.py" in i.value for i in at.info)


def test_scorecard_shows_verdict_chart_and_plain_words(runs, monkeypatch):
    import mf_scorecard

    card = runs / "card.json"
    card.write_text(json.dumps({
        "generated_on": "2026-10-21", "benchmark": "^NSEI", "period": {"start": "2018-01-01", "end": "2026-01-01"},
        "horizon_days": 21, "n_calls": 187, "n_effective": 37.4,
        "rows": [{"name": "MiroFish", "accuracy": 0.556, "brier": 0.26}, {"name": "12-month momentum", "accuracy": 0.54, "brier": 0.25},
                 {"name": "Always up", "accuracy": 0.679, "brier": 0.22}],
        "vs_momentum": {"diff_pp": 1.6, "ci_low": -9.0, "ci_high": 12.0}, "vs_always_up": {"diff_pp": -12.3, "ci_low": -20.0, "ci_high": -4.0},
        "verdict": "Does not beat 12-month momentum.", "notes": ["Overlapping windows."]}), encoding="utf-8")
    monkeypatch.setattr(mf_scorecard, "PATH", card)
    at = _app().run()
    assert not at.exception
    text = _text(at)
    assert "Does not beat 12-month momentum." in text
    assert "the range includes zero" in text.lower() or "range includes zero" in text
    assert "The whole range is below zero" in text
    assert _metrics(at)["Directional calls"] == "187"


def test_scorecard_reader_survives_a_malformed_file(runs, monkeypatch):
    import mf_scorecard

    bad = runs / "bad_card.json"
    bad.write_text('{"rows": "oops", "vs_momentum": [1], "verdict": 5}', encoding="utf-8")
    monkeypatch.setattr(mf_scorecard, "PATH", bad)
    assert not _app().run().exception


def test_how_it_works_has_the_honest_limits_and_survives_a_missing_diagram(runs, monkeypatch):
    import mf_views

    monkeypatch.setattr(mf_views, "WORKFLOW_IMAGE", runs / "no_diagram.png")
    at = _app().run()
    assert not at.exception
    text = _text(at).lower()
    for phrase in ("uncalibrated", "55.6%", "54.0%", "67.9%", "not forecasts", "rule-based", "not investment advice"):
        assert phrase in text, phrase
    assert any("workflow diagram" in i.value.lower() for i in at.info)


def test_the_workflow_diagram_ships_with_the_repo():
    assert (ROOT / "docs" / "mirofish_workflow.png").is_file()


def test_event_types_match_the_package_vocabulary():
    pytest.importorskip("mirofish")
    import mf_runner
    from mirofish.contracts.shock import ShockType

    assert mf_runner.EVENT_TYPES == [m.value for m in ShockType]


def test_presets_come_from_the_catalogue():
    import mf_runner

    ids = {p["id"] for p in mf_runner.presets()}
    assert {"hindenburg_adani_2023", "budget_2025"} <= ids


# ---------------------------------------------------------------------------
# Layered UI: plain words, who is affected, price path (outputs.event_impact)
# ---------------------------------------------------------------------------

def _impact():
    return json.loads(IMPACT_FIXTURE.read_text(encoding="utf-8"))


def _with_impact(runs: Path, mutate=None, art_mutate=None) -> None:
    """Puts the invented event_impact block into the run artifact (optionally edited, and the artifact too) and clears the caches."""
    import streamlit as st

    def put(art):
        block = _impact()
        if mutate:
            mutate(block)
        art["outputs"]["event_impact"] = block
        if art_mutate:
            art_mutate(art)
    _edit(runs / GOOD, put)
    st.cache_data.clear()


def _rate_event(direction="UP"):
    """Edits the artifact so its event is the 2018 RBI hike the page selects below (same type and date, so the saved run is used)."""
    def edit(art):
        art["summary"]["event"].update(event_type="RATE_DECISION", event_date="2018-06-06", direction=direction, title="RBI raises the repo rate")
    return edit


def _pick_rbi(at: AppTest, direction: str | None = None) -> AppTest:
    at.selectbox(key="preset").set_value("rbi_hike_2018_06").run()
    if direction:
        at.segmented_control(key="ev_direction").set_value(direction).run()
    assert not at.exception
    return at


def _write_validation(runs: Path, verdict="no evidence of skill", notes=None, caveat=None, gap=(-0.065, 0.039), exploratory=False):
    folder = runs / "docs"
    folder.mkdir(exist_ok=True)
    verdict_block = {"label": verdict, "headline": {"scope": "ALL", "horizon": 21, "metric": "stock_spearman", "n_events": 27,
                                                    "model_mean": 0.057, "model_ci": [0.014, 0.1], "stock_momentum_mean": 0.069,
                                                    "model_minus_momentum_ci": list(gap)}}
    if caveat:
        verdict_block["caveat"] = caveat
    (folder / "impact_validation.json").write_text(json.dumps({
        "generated_on": "2026-10-29", "n_events": 27, "n_stocks": 593, "horizons": [5, 21],
        "rows": [{"scope": "ALL", "horizon": 21, "metric": "stock_spearman", "n_events": 27, "series": "model", "value": 0.057,
                  "ci_low": 0.014, "ci_high": 0.1},
                 {"scope": "ALL", "horizon": 21, "metric": "stock_spearman", "n_events": 27, "series": "stock_momentum", "value": 0.069,
                  "ci_low": 0.0, "ci_high": 0.13, "model_minus_baseline": -0.012}],
        "verdict": verdict_block,
        **({"exploratory": {"label": "EXPLORATORY: type plus direction where available", "n_events": 124, "n_events_with_direction": 22,
                            "would_pass_headline_rule": True,
                            "headline": {"horizon": 21, "n_events": 124, "model_mean": 0.0241, "model_ci": [0.0075, 0.0399],
                                         "stock_momentum_mean": 0.0217, "model_minus_momentum_ci": [-0.0227, 0.028]},
                            "rows": [{"scope": "ALL", "horizon": 21, "metric": "stock_spearman", "n_events": 124, "series": "model",
                                      "value": 0.0241, "ci_low": 0.0075, "ci_high": 0.0399}]}} if exploratory else {}),
        "notes": notes or ["Leave-one-event-out with a purge."]}), encoding="utf-8")


def _warning_text(at: AppTest) -> str:
    return "\n".join(str(w.value) for w in at.warning) + "\n" + "\n".join(str(w.proto.title) for w in at.warning)


def _stock_rows(at: AppTest):
    return next(df.value for df in at.dataframe if "Symbol" in df.value.columns)


def test_level_one_card_reads_in_plain_words_for_some_evidence(runs):
    _with_impact(runs)
    at = _app().run()
    assert not at.exception
    text = _text(at)
    assert "IN PLAIN WORDS" in text and "Hindenburg Research report on Adani Group" in text
    assert any("handful of past events" in str(i.proto.title) for i in at.info)
    assert "Over the next month (21 trading days), the Nifty" in text
    assert "Most helped: Technology" in text and "Most hurt: Financial Services" in text
    assert "points worse than the market" in text and "in 6 similar past events" in text
    assert "Evidence: Some" in text and "Not tested yet" in text
    assert "Next day" in text and "Next week" in text and "Next month" in text
    assert "not a forecast" in text


def test_level_one_text_has_no_analyst_jargon():
    import mf_impact

    art = {"summary": {"event": {"title": "Rate decision", "event_type": "RATE_DECISION", "event_date": "2026-10-09"}},
           "outputs": {"event_impact": _impact()}}
    for level, n in (("SOME", 6), ("THIN", 2), ("NONE", 0)):
        art["outputs"]["event_impact"].update(evidence_level=level, n_events_used=n)
        card = mf_impact.plain_card(art, None)
        words = " ".join([card["headline"], card["why"], card["based_on"], card["validation_line"], card["caveat"], *card["bullets"]]).lower()
        for jargon in ("conviction", "entropy", "stand aside", "standing aside", "gate", "calibrat", "p25", "median", "quantile", "shrink"):
            assert jargon not in words, (level, jargon)


def test_thin_evidence_is_said_prominently_and_plainly(runs):
    _with_impact(runs, lambda b: b.update(evidence_level="THIN", n_events_used=2))
    at = _app().run()
    assert not at.exception
    warn = _warning_text(at)
    assert "Not enough evidence to call it." in warn
    assert "only 2 similar past events" in warn and "too few to trust" in warn
    assert "Evidence: Thin" in _text(at)
    assert "Thin evidence" in warn  # the Who is affected banner repeats it


def test_no_evidence_case_says_there_is_no_pattern(runs):
    def none(b):
        b.update(evidence_level="NONE", n_events_used=0, market={}, paths={}, sector_paths={})
        for s in b["sectors"]:
            s["evidence"] = "NONE"
            s["rel"] = {}
        for x in b["stocks"]:
            x["rel"] = {}
            x["n_events_stock"] = 0
    _with_impact(runs, none)
    at = _app().run()
    assert not at.exception
    warn = _warning_text(at)
    assert "Not enough evidence to call it." in warn and "no similar past events" in warn
    assert "Evidence: None" in _text(at)
    assert not any("Most helped" in str(m.value) for m in at.markdown)


def test_a_no_skill_validation_verdict_holds_a_better_looking_level_down(runs):
    import mf_impact

    _with_impact(runs, lambda b: b.update(evidence_level="STRONG"))
    _write_validation(runs, "no evidence of skill")
    at = _app().run()
    assert not at.exception
    warn = _warning_text(at)
    assert "Not enough evidence to call it." in warn and "did not do better than simple rules" in warn
    assert "Evidence: Thin" in _text(at) and "Test: no evidence it works" in _text(at)
    assert mf_impact.effective_level({"evidence_level": "STRONG"}, {"verdict": {"label": "useful"}}) == "STRONG"
    assert mf_impact.effective_level({"evidence_level": "STRONG"}, None) == "SOME"  # STRONG needs a validation that supports it


def test_plain_phrases_match_the_wording_the_team_asked_for():
    import mf_impact

    s = {"median": -2.0, "p25": -3.0, "p75": -1.0, "hit_rate": 0.8, "n": 5, "shrunk_to": None}
    assert mf_impact.rel_phrase(s) == "about 1 to 3 points worse than the market"
    assert "could go either way" in mf_impact.rel_phrase({**s, "median": 0.8, "p25": -1.0, "p75": 2.0})
    assert mf_impact.rel_phrase({**s, "median": 0.1, "p25": -0.5, "p75": 0.4}).startswith("roughly in line")
    assert "-0.0" not in mf_impact.rel_phrase({**s, "median": 1.0, "p25": -0.01, "p75": 2.0})
    assert mf_impact.market_phrase({"median": 0.4, "p25": -1.2, "p75": 2.0}).startswith("rise about 0.4%")


def test_the_sector_map_is_drawn_with_a_horizon_selector(runs):
    _with_impact(runs)
    at = _app().run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 2  # sector map and price path
    assert at.segmented_control(key="horizon").value == 21
    before = _stock_rows(at)["Typical move vs market (pts)"].tolist()
    at.segmented_control(key="horizon").set_value(1).run()
    assert not at.exception
    assert before != _stock_rows(at)["Typical move vs market (pts)"].tolist()


def test_sector_map_figure_encodes_move_size_and_evidence():
    import mf_impact

    rows = mf_impact.sector_rows(_impact(), 21, "SOME")
    assert len(rows) == 11
    tree = mf_impact.treemap_figure(rows, 21, "stocks").data[0]
    assert tree.type == "treemap" and len(tree.ids) == 11
    assert list(tree.values) == [max(r["n_stocks"], 1) for r in rows]
    by_id = dict(zip(tree.ids, tree.marker.pattern.shape))
    assert by_id["Utilities"] == "x" and by_id["Real Estate"] == "/" and by_id["Technology"] == ""  # NONE, THIN, SOME
    assert mf_impact.diverging_color(3.0, 3.0) != mf_impact.diverging_color(-3.0, 3.0)
    assert mf_impact.diverging_color(0.0, 3.0) == "rgb(230,229,225)"
    assert list(mf_impact.treemap_figure(rows, 21, "traded").data[0].values) != list(tree.values)


def test_choosing_a_sector_lists_its_stocks_and_draws_the_price_path(runs, monkeypatch):
    import mf_impact

    dates, closes, _ = _history()
    monkeypatch.setattr(mf_impact, "price_history", lambda symbol: (dates, closes))
    _with_impact(runs)
    at = _app().run()
    assert not at.exception
    at.pills(key="impact_sector").set_value("Technology").run()
    assert not at.exception
    table = _stock_rows(at)
    expected = {x["symbol"] for x in _impact()["stocks"] if x["sector"] == "Technology"}
    assert set(table["Symbol"]) == expected
    assert {"Company", "Beat the market in", "Past events", "Evidence", "Market Cycle phase"} <= set(table.columns)
    at.selectbox(key="lvl_subject").set_value(f"stock:{sorted(expected)[0]}").run()
    assert not at.exception
    text = _text(at)
    assert "Scenario levels" in [s.value for s in at.subheader] and "SAMPLE view" in text


def test_price_path_figure_has_price_event_marker_cone_and_named_past_event_lines():
    import mf_impact

    ei = _impact()
    symbol = next(iter(ei["paths"]))
    stock = next(x for x in ei["stocks"] if x["symbol"] == symbol)
    dates, closes, _ = _history()
    history, note = mf_impact.history_window((dates, closes), dates[300])
    assert history and not note and history[0][-1] == dates[300]  # nothing after the event day is shown as history
    fig = mf_impact.path_figure(symbol, stock["rel"], [1, 5, 21], ei["paths"][symbol], history, dates[300])
    names = [t.name for t in fig.data]
    assert "Typical move" in names and "Middle half of cases" in names and "Price" in names
    assert {p["event"] for p in ei["paths"][symbol]} <= set(names)
    assert next(t for t in fig.data if t.name == "Middle half of cases").fill == "tonexty"
    gone, note = mf_impact.history_window((dates, closes), dates[-1] + timedelta(days=200))
    assert gone is None and "ends on" in note
    assert mf_impact.history_window(None, dates[300])[0] is None


def test_stock_search_liquid_filter_and_sorting(runs):
    _with_impact(runs)
    at = _app().run()
    at.pills(key="impact_sector").set_value("Financial Services").run()
    everything = len(_stock_rows(at))
    at.text_input(key="impact_q").set_value("hdfc").run()
    found = _stock_rows(at)
    assert 0 < len(found) < everything and all("HDFC" in s or "HDFC" in c.upper() for s, c in zip(found["Symbol"], found["Company"]))
    at.text_input(key="impact_q").set_value("").run()
    at.selectbox(key="impact_sort").set_value("Did worst compared with the market").run()
    moves = _stock_rows(at)["Typical move vs market (pts)"].dropna().tolist()
    assert moves == sorted(moves)
    at.checkbox(key="impact_liquid").set_value(True).run()
    assert not at.exception and len(_stock_rows(at)) <= everything


def test_a_run_without_event_impact_shows_the_labelled_sample_not_the_run(runs):
    at = _app().run()
    assert not at.exception
    assert "SAMPLE view" in _text(at)  # the sector and stock numbers are the shipped sample, and the page says so
    assert any(s.value == "Who is affected" for s in at.subheader)
    assert [t.label for t in at.tabs] == TAB_NAMES  # Level 3 is unchanged
    assert any("Standing aside" in w.value for w in at.warning)


def test_a_damaged_event_impact_block_never_crashes_the_page(runs):
    broken_blocks = [
        {"sectors": "oops", "stocks": [None, 3, {"symbol": "X"}], "market": [1], "evidence_level": "THIN"},
        {"evidence_level": "WEIRD", "n_events_used": "many", "sectors": [{"sector": "A", "rel": "bad"}], "paths": {"A": "x"}},
        {"sectors": [{"sector": "Banks", "n_stocks": 3, "rel": {"21": {"median": "high"}}}], "stocks": [{"symbol": "B", "rel": {"21": None}}]},
        {"quality": "MISSING", "warnings": ["no data"]},
    ]
    for broken in broken_blocks:
        _with_impact(runs, lambda b, broken=broken: (b.clear(), b.update(broken)))
        at = _app().run()
        assert not at.exception, broken
    assert "SAMPLE view" in _text(at)  # the last one carries nothing usable: the page falls back to the labelled sample


def test_an_older_schema_row_cannot_crash_the_picker_when_event_impact_is_present(runs, monkeypatch):
    import mf_data

    _with_impact(runs)
    old_row = {"path": str(runs / GOOD), "run_id": "old", "stance": "NEUTRAL"}
    monkeypatch.setattr(mf_data, "_row_cached", lambda *a, **k: old_row)
    at = _app().run()
    assert not at.exception and any("IN PLAIN WORDS" in c.value for c in at.caption)


def test_no_instruction_wording_anywhere_in_the_layered_ui(runs):
    # Notes written by another component may use words like these; they must never reach the screen.
    _write_validation(runs, "no evidence of skill", notes=["Target: relative return over the horizon.", "Stop reading here, exit later."])
    _with_impact(runs, lambda b: b.update(limitations=["Entry and exit prices are not modelled.", "Survivorship."]))
    at = _app().run()
    assert not at.exception
    for sector in ("Technology", "Financial Services", "Utilities"):
        at.pills(key="impact_sector").set_value(sector).run()
        assert not at.exception
        assert not FORBIDDEN_STRICT.search(_all_text_incl_tables(at)), sector
    for h in (1, 5):
        at.segmented_control(key="horizon").set_value(h).run()
        assert not FORBIDDEN_STRICT.search(_all_text_incl_tables(at))
    at.selectbox(key="lvl_subject").set_value("sector:Technology").run()
    assert not FORBIDDEN_STRICT.search(_all_text_incl_tables(at))
    assert "measured outcome" in _text(at) and "Survivorship" in _text(at)


def test_the_report_includes_the_plain_words_text_and_the_sector_table(tmp_path, monkeypatch):
    import mf_impact
    import mf_report

    monkeypatch.setattr(mf_impact, "VALIDATION_PATH", tmp_path / "none.json")

    art = json.loads(EVENT_FIXTURE.read_text(encoding="utf-8"))
    assert "In plain words" not in mf_report.build_report_html(art)  # no event_impact: no empty section
    art["outputs"]["event_impact"] = _impact()
    html = mf_report.build_report_html(art)
    for needle in ("In plain words", "A pattern from a handful of past events.", "Most helped: Technology", "Sectors compared with the Nifty",
                   "Financial Services", "21 sessions", "Evidence: Some", "not a forecast"):
        assert needle in html, needle
    visible = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
    assert not FORBIDDEN_STRICT.search(re.sub(r"<[^>]+>", " ", visible).replace("Standing aside", ""))
    assert "<script" not in html and 'src="http' not in html


def test_scorecard_tab_shows_the_impact_validation_verdict_or_says_not_validated(runs):
    import streamlit as st

    at = _app().run()
    assert any("Not validated yet" in c.value for c in at.caption)
    _write_validation(runs, "no evidence of skill")
    st.cache_data.clear()
    at = _app().run()
    assert not at.exception
    text = _text(at)
    assert "Verdict." in text and "no evidence of skill" in text
    assert "rank correlation of 0.057" in text and "includes zero, so it does not show a real edge" in text
    table = next(df.value for df in at.dataframe if "Ahead of the simple rule" in df.value.columns)
    assert set(table["Method"]) == {"Impact ranking", "12-month momentum (stocks)"}


def test_validation_report_reader_survives_odd_shapes(runs):
    import mf_impact

    assert mf_impact.verdict_kind(None) == "missing"
    assert mf_impact.verdict_kind({"verdict": 5}) == "unclear" and mf_impact.verdict_kind({"verdict": "Ranking is useful"}) == "useful"
    assert mf_impact.validation_rows({"rows": "oops"}) == [] and mf_impact.headline_sentence({"verdict": "x"}) == ""
    (runs / "docs").mkdir(exist_ok=True)
    (runs / "docs" / "impact_validation.json").write_text("{not json", encoding="utf-8")
    assert not _app().run().exception


def test_impact_fixture_follows_the_contract_and_is_marked_a_fixture():
    ei = _impact()
    assert ei["_fixture"] and ei["agent_name"] == "event_impact" and ei["evidence_level"] in ("NONE", "THIN", "SOME", "STRONG")
    assert ei["horizons"] == [1, 5, 21] and len(ei["sectors"]) == 11 and len(ei["stocks"]) >= 50
    assert set(ei["market"]) == {"1", "5", "21"} and {"median", "p25", "p75", "n", "hit_rate"} <= set(ei["market"]["21"])
    stock = ei["stocks"][0]
    assert {"symbol", "name", "sector", "phase", "traded_value", "n_events_stock", "rel"} <= set(stock)
    assert {"median", "p25", "p75", "hit_rate", "n_events", "shrunk_to"} <= set(stock["rel"]["21"])
    path = next(iter(ei["paths"].values()))[0]
    assert {"event", "date", "path"} <= set(path) and len(path["path"]) == 22 and path["path"][0] == 0.0


# ---------------------------------------------------------------------------
# Direction control, direction matching, marginal validation, exploratory result
# ---------------------------------------------------------------------------

MARGINAL_CAVEAT = ("The model mean is only marginally different from stock momentum: the paired interval of the difference includes zero, "
                   "so the two are not statistically distinguishable on these events.")


def _card_text(at: AppTest) -> str:
    return _text(at) + "\n" + _warning_text(at)


def test_ask_panel_shows_a_direction_control_for_rate_decisions_and_prefills_it(runs):
    at = _app().run()
    assert at.segmented_control(key="ev_direction").value == "Not specified"  # the default event has no direction to give
    at.selectbox(key="preset").set_value("rbi_hike_2018_06").run()
    assert not at.exception
    direction = at.segmented_control(key="ev_direction")
    assert direction.value == "Up" and list(direction.options) == ["Not specified", "Up", "Down", "Hold"]
    at.selectbox(key="preset").set_value("rbi_cut_covid_2020").run()
    assert at.segmented_control(key="ev_direction").value == "Down"
    at.selectbox(key="preset").set_value("custom").run()
    at.selectbox(key="ev_type").set_value("RATE_DECISION").run()
    assert at.segmented_control(key="ev_direction").value == "Not specified"
    at.selectbox(key="ev_type").set_value("ELECTION").run()
    assert at.segmented_control(key="ev_direction").value == "Not specified"  # always offered under Advanced


def test_the_direction_reaches_the_event_shock():
    import mf_runner

    support = mf_runner.event_support()
    if support is None:
        pytest.skip("EventShock is not available")
    form = {"title": "RBI raises the repo rate", "description": "", "event_type": "RATE_DECISION", "event_date": date(2024, 1, 1),
            "symbols": [], "sectors": [], "direction": "UP", "tags": ["rbi", "hike"]}
    shock = mf_runner.build_event(support, form)
    assert shock.direction == "UP" and shock.tags == ["rbi", "hike"]
    assert mf_runner.build_event(support, dict(form, direction=None, tags=[])).direction is None
    assert {"rbi_hike_2018_06"} <= {p["id"] for p in mf_runner.presets() if p["direction"] == "UP"}


def test_level_one_says_what_it_was_compared_with_when_direction_matched(runs):
    _with_impact(runs, art_mutate=_rate_event("UP"))
    at = _pick_rbi(_app().run())
    text = _card_text(at)
    assert "Compared with 6 past rate hikes." in text
    assert "direction not matched" not in text and "analogues narrowed" not in text  # said once, in plain words
    _with_impact(runs, lambda b: b.update(n_events_same_direction=1), _rate_event("DOWN"))
    assert "Compared with 1 past rate cut." in _card_text(_pick_rbi(_app().run(), "Down"))
    _with_impact(runs, lambda b: b.update(n_events_same_direction=4), _rate_event("HOLD"))
    assert "Compared with 4 past decisions to hold rates." in _card_text(_pick_rbi(_app().run(), "Hold"))


def test_level_one_says_when_the_direction_could_not_be_matched(runs):
    def unmatched(b):
        b.update(n_events_same_direction=2, warnings=["direction not matched: 2 same-direction events"])
    _with_impact(runs, unmatched, _rate_event("UP"))
    at = _pick_rbi(_app().run())
    text = _card_text(at)
    assert "We could not match the direction (only 2 past events moved the same way)" in text
    assert "so the comparison uses all past central-bank rate decisions." in text
    assert "Compared with" not in text and "direction not matched" not in text
    # the number may be null: it is read from the warning, and a missing number is still handled
    _with_impact(runs, lambda b: b.update(n_events_same_direction=None, warnings=["direction not matched: 0 same-direction events"]),
                 _rate_event("UP"))
    assert "no past event moved the same way" in _card_text(_pick_rbi(_app().run()))
    _with_impact(runs, lambda b: b.update(n_events_same_direction=None, warnings=["direction not matched"]), _rate_event("UP"))
    at = _pick_rbi(_app().run())
    assert not at.exception and "We could not match the direction (too few past events moved the same way)" in _card_text(at)


def test_no_direction_line_without_a_direction(runs):
    _with_impact(runs, lambda b: b.update(n_events_same_direction=None, warnings=[]))
    at = _app().run()
    assert not at.exception
    text = _card_text(at)
    assert "Compared with" not in text and "could not match the direction" not in text
    _with_impact(runs, lambda b: b.update(n_events_same_direction=None, warnings=[]), _rate_event("NONE"))
    assert "could not match the direction" not in _card_text(_pick_rbi(_app().run(), "Not specified"))


def test_a_useful_verdict_with_a_caveat_is_shown_as_marginal_never_at_face_value(runs):
    import mf_impact

    _with_impact(runs, lambda b: b.update(evidence_level="SOME"))
    _write_validation(runs, "useful", caveat=MARGINAL_CAVEAT, gap=(-0.023, 0.027))
    at = _app().run()
    assert not at.exception
    text = _card_text(at)
    assert "Marginal: about as good as simple momentum" in text
    assert "Caveat from our test: " + MARGINAL_CAVEAT in text
    assert "Test: did better than simple rules" not in text and "Evidence: Some" in text
    assert "Not enough evidence to call it." not in _warning_text(at)  # SOME stays SOME: marginal is not no-skill
    assert any("handful of past events" in str(i.proto.title) for i in at.info)
    assert "only about as good as a simple rule" in text
    # on the Scorecard tab
    assert "Verdict." in text and "useful" in text and "Caveat." in text
    # the rule: a caveat, or an interval that reaches zero, makes it marginal; a clean useful verdict stays useful
    base = {"verdict": {"label": "useful", "headline": {"model_minus_momentum_ci": [0.01, 0.05]}}}
    assert mf_impact.verdict_kind(base) == "useful"
    assert mf_impact.verdict_kind({"verdict": {**base["verdict"], "caveat": "x"}}) == "marginal"
    assert mf_impact.verdict_kind({"verdict": {"label": "useful", "headline": {"model_minus_momentum_ci": [0.0, 0.05]}}}) == "marginal"
    assert mf_impact.effective_level({"evidence_level": "STRONG"}, {"verdict": {"label": "useful", "caveat": "x"}}) == "SOME"
    assert mf_impact.effective_level({"evidence_level": "STRONG"}, base) == "STRONG"


def test_a_marginal_verdict_without_a_caveat_but_an_interval_through_zero_is_still_marginal(runs):
    _write_validation(runs, "useful", gap=(-0.01, 0.03))
    _with_impact(runs)
    text = _card_text(_app().run())
    assert "Marginal: about as good as simple momentum" in text and "Caveat from our test" not in text


def test_a_clean_useful_verdict_is_shown_as_useful(runs, monkeypatch):
    import mf_coverage

    monkeypatch.setattr(mf_coverage, "get_view", lambda *a, **k: {"view": None, "source": "none", "note": ""})  # the sample view carries its own label
    _write_validation(runs, "useful", gap=(0.01, 0.05))
    _with_impact(runs, lambda b: b.update(evidence_level="STRONG"))
    at = _app().run()
    assert not at.exception
    text = _card_text(at)
    assert "Test: did better than simple rules" in text and "Marginal" not in text and "Evidence: Strong" in text


def test_the_marginal_wording_and_caveat_are_in_the_report():
    import mf_impact
    import mf_report

    art = json.loads(EVENT_FIXTURE.read_text(encoding="utf-8"))
    art["summary"]["event"].update(event_type="RATE_DECISION", direction="UP")
    art["outputs"]["event_impact"] = _impact()
    report = {"verdict": {"label": "useful", "caveat": MARGINAL_CAVEAT, "headline": {"model_minus_momentum_ci": [-0.02, 0.02]}}}
    card = mf_impact.plain_card(art, report)
    assert card["validation_kind"] == "marginal" and card["validation_caveat"] == MARGINAL_CAVEAT
    assert card["direction_line"] == "Compared with 6 past rate hikes."
    import unittest.mock as mock

    with mock.patch.object(mf_impact, "load_validation", return_value=report):
        html = mf_report.build_report_html(art)
    assert "Compared with 6 past rate hikes." in html and "Caveat from our test" in html and "about as good as a simple rule" in html
    assert not FORBIDDEN_STRICT.search(re.sub(r"<[^>]+>", " ", re.sub(r"<style>.*?</style>", "", html, flags=re.S)).replace("Standing aside", ""))


def test_scorecard_shows_the_exploratory_result_labelled_as_not_pre_registered(runs):
    _write_validation(runs, "useful", caveat=MARGINAL_CAVEAT, exploratory=True)
    at = _app().run()
    assert not at.exception
    text = _all_text_incl_tables(at)
    assert "Exploratory, not part of the pre-registered test" in text and "Exploratory: type plus direction" in text
    assert "22 of them with a direction" in text and "would pass the headline rule" in text
    assert "Exploratory result (124 past events, 21 sessions after each)" in text
    assert not FORBIDDEN_STRICT.search(text)
    _write_validation(runs, "useful", caveat=MARGINAL_CAVEAT, exploratory=False)
    import streamlit as st

    st.cache_data.clear()
    assert "Exploratory, not part of the pre-registered test" not in _all_text_incl_tables(_app().run())


def test_the_real_validation_report_shape_is_read_without_error(runs, monkeypatch):
    """Whatever docs/impact_validation.json holds right now (written by the validation script) must display."""
    import mf_impact

    real = ROOT / "docs" / "impact_validation.json"
    if not real.is_file():
        pytest.skip("no validation report generated")
    monkeypatch.setattr(mf_impact, "VALIDATION_PATH", real)
    _with_impact(runs)
    at = _app().run()
    assert not at.exception
    assert not FORBIDDEN_STRICT.search(_all_text_incl_tables(at))


# ---------------------------------------------------------------------------
# Coverage, honesty strip, context chips, scenario levels, compare, run record
# ---------------------------------------------------------------------------

HONESTY = "Tested: no better than 12-month momentum. Scenario context only, not a forecast."
CONTEXT_FIXTURE = ROOT / "tests" / "fixtures" / "context_bundle_sample.json"
SECTOR_FIXTURE = ROOT / "tests" / "fixtures" / "scenario_view_sector.json"


def _strip(at: AppTest) -> bool:
    return any(str(w.value) == HONESTY for w in at.warning)


def _cov(at: AppTest, kind: str, sector: str | None = None, stock: str | None = None) -> AppTest:
    at.segmented_control(key="cov_kind").set_value(kind).run()
    if sector:
        at.selectbox(key="cov_sector").set_value(sector).run()
    if stock:
        at.selectbox(key="cov_stock").set_value(stock).run()
    assert not at.exception
    return at


def _badges(at: AppTest) -> list[str]:
    """Badge texts: st.badge reaches AppTest as markdown of the form ':color-badge[:icon: text]'."""
    out = []
    for m in at.markdown:
        hit = re.fullmatch(r":[a-z]+-badge\[(?::material/\w+: )?(.*)\]", str(m.value))
        if hit:
            out.append(hit.group(1))
    return out


def test_the_honesty_strip_is_on_top_in_every_state(runs, monkeypatch):
    import streamlit as st

    import mf_coverage

    at = _app().run()
    assert _strip(at) and str(at.warning[0].value) == HONESTY  # first thing on the page
    for kind, picks in (("Nifty 50", {}), ("A sector", {"sector": "Energy"}), ("One stock", {"stock": "TCS"}), ("Whole universe", {})):
        assert _strip(_cov(at, kind, **picks)), kind
    at.segmented_control(key="mode").set_value("Market view for a date").run()      # no event: coverage views are off
    assert not at.exception and _strip(at)
    assert mf_coverage.honesty_text() == HONESTY                                    # the contract default is the source of the text
    monkeypatch.setenv("MIROFISH_RUNS_DIR", str(runs / "does_not_exist"))            # and with no saved run at all
    st.cache_data.clear()
    at = _app().run()
    assert not at.exception and _strip(at)


def test_each_coverage_kind_renders_with_its_honest_coverage_line(runs):
    at = _app().run()
    assert not at.exception and at.segmented_control(key="cov_kind").value == "Whole universe"
    assert list(at.segmented_control(key="cov_kind").options) == ["Nifty 50", "Whole universe", "A sector", "One stock"]
    text = _text(_cov(at, "Whole universe"))
    assert "Whole universe = the ~740 stocks with price history, not all 2,225 classified." in text
    assert "Nifty 50: " not in text and any(s.value == "Who is affected" for s in at.subheader)
    text = _text(_cov(at, "Nifty 50"))
    assert "Nifty 50: " in text and " of 50 " in text and "not the members of that day" in text
    text = _text(_cov(at, "A sector", sector="Technology"))
    assert "Technology: " in text and "171 classified" in text and "TECHNOLOGY SECTOR" in text
    text = _text(_cov(at, "One stock", stock="TCS"))
    assert "TCS: in the study" in text and "TCS (ONE STOCK)" in text
    assert "SAMPLE view" in text  # the numbers are the shipped sample here, and the page says so


def test_the_sector_picker_lists_the_eleven_sectors_and_scopes_the_page(runs):
    at = _cov(_app().run(), "A sector")
    options = list(at.selectbox(key="cov_sector").options)
    assert len(options) == 11 and "Financial Services" in options and "Real Estate" in options
    at.selectbox(key="cov_sector").set_value("Financial Services").run()
    assert not at.exception
    expected = {x["symbol"] for x in _impact()["stocks"] if x["sector"] == "Financial Services"}
    assert set(_stock_rows(at)["Symbol"]) == expected
    assert at.get("plotly_chart")  # a sector draws a stock map and the scenario levels
    assert not any(c.key == "impact_sector" for c in at.pills)  # the sector is already chosen


def test_the_stock_picker_matches_symbols_and_company_names_and_skips_the_map(runs):
    at = _cov(_app().run(), "One stock")
    labels = list(at.selectbox(key="cov_stock").options)
    assert any(lbl.startswith("HDFCBANK") and "HDFC Bank" in lbl for lbl in labels)  # label has symbol and name, so typing either finds it
    assert any(lbl.startswith("TCS") for lbl in labels)
    at.selectbox(key="cov_stock").set_value("TCS").run()
    assert not at.exception
    assert "One stock: there is no map to draw" in _text(at)
    assert list(_stock_rows(at)["Symbol"]) == ["TCS"]
    assert not any(c.key == "impact_size" for c in at.segmented_control)  # no tile-size choice without a map
    assert not any(c.key == "impact_sector" for c in at.pills)


def test_a_coverage_switch_never_reruns_the_pipeline(runs):
    before = _artifacts(runs)
    at = _app().run()
    for kind in ("Nifty 50", "A sector", "One stock", "Whole universe"):
        _cov(at, kind)
    assert _artifacts(runs) == before and not at.exception


def test_the_study_engine_is_called_once_per_scope_and_event_and_cached(runs, monkeypatch):
    import types

    import streamlit as st

    import mf_coverage
    from mirofish.contracts.scenario_view import ScenarioView

    calls = {"overview": [], "view": 0}
    base = _impact()
    base.pop("_fixture", None)
    sector_view = json.loads(SECTOR_FIXTURE.read_text(encoding="utf-8"))
    sector_view.pop("_fixture", None)

    def build_scope_overview(scope, event_type, as_of, event_date=None, direction=None, tags=(), horizon=21):
        calls["overview"].append(scope.key())
        return dict(json.loads(json.dumps(base)), coverage={"n_priced": 743, "n_classified": 2225})

    def build_scenario_view(scope, event_type, as_of, event_date=None, direction=None, tags=(), horizon=21, subject_id=None):
        calls["view"] += 1
        return ScenarioView.model_validate(dict(sector_view, honesty_strip=HONESTY + " (engine)"))

    monkeypatch.setattr(mf_coverage, "engine_functions", lambda: (build_scenario_view, build_scope_overview, types.SimpleNamespace()))
    st.cache_data.clear()
    at = _app().run()
    assert not at.exception
    text = _text(at)
    assert "SAMPLE view" not in text and "Whole universe = the 743 stocks with price history, not all 2,225 classified." in text
    assert calls["overview"] == ["universe"] and calls["view"] == 1
    assert any(str(w.value) == HONESTY + " (engine)" for w in at.warning)  # the producer's own strip wording wins over the default
    at.segmented_control(key="basis").set_value("Price levels").run()
    assert calls["overview"] == ["universe"]                                # a view setting: the study is not asked again
    _cov(at, "Nifty 50")
    assert calls["overview"] == ["universe", "nifty50"]
    _cov(at, "Whole universe")
    assert calls["overview"] == ["universe", "nifty50"]                      # back to a scope already read: served from the cache
    assert len(_artifacts(runs)) == 1


def test_an_engine_that_raises_falls_back_to_the_sample_with_a_note(runs, monkeypatch):
    import types

    import mf_coverage

    def boom(*a, **k):
        raise RuntimeError("no price panel")

    monkeypatch.setattr(mf_coverage, "engine_functions", lambda: (boom, boom, types.SimpleNamespace()))
    at = _app().run()
    assert not at.exception
    text = _text(at)
    assert "could not answer" in text and "SAMPLE view" in text and _strip(at)


def test_the_chart_modules_missing_show_a_plain_table_not_a_crash(runs, monkeypatch):
    monkeypatch.setitem(sys.modules, "mf_scenario_chart", None)   # an import of it now raises ImportError
    monkeypatch.setitem(sys.modules, "mf_compare", None)
    at = _app().run()
    assert not at.exception
    assert any("Chart not available" in c.value for c in at.caption)
    assert any("Median (p50)" in df.to_string() for df in (t.value for t in at.table))
    at.button(key="pin_a_btn").click().run()
    at.button(key="pin_b_btn").click().run()
    assert not at.exception and "A: " in _text(at) and "B: " in _text(at)  # the compare fallback is a pair of tables


def test_scenario_levels_and_the_compare_control(runs):
    at = _app().run()
    assert any(s.value == "Scenario levels" for s in at.subheader) and any(s.value == "Compare" for s in at.subheader)
    assert "Pin one subject as A" in _text(at)
    at.button(key="pin_a_btn").click().run()
    assert not at.exception and "A: " in _text(at)
    at.selectbox(key="lvl_subject").set_value("sector:Technology").run()
    at.button(key="pin_b_btn").click().run()
    assert not at.exception
    assert "B: " in _text(at) and "Pin a second subject" not in _text(at)
    at.button(key="unpin_a").click().run()
    assert not at.exception and "A: not pinned" in _text(at)


def test_context_chips_show_five_slices_with_status_and_source_on_click(runs):
    at = _app().run()
    assert not at.exception
    text = _text(at)
    for name in ("Macro", "Breadth", "Cycle", "Price band", "Forensics"):
        assert f"**{name}**" in text, name
    assert "SAMPLE context" in text and "0 of 5 connected" in text
    assert _badges(at).count("Sample") == 5
    assert "Context is shown for orientation only" in text
    assert [e.label for e in at.expander].count("Source and date") == 5


def test_a_missing_context_slice_is_a_not_connected_chip_not_a_default(runs, monkeypatch):
    import streamlit as st

    import mf_context_panel

    bundle = json.loads(CONTEXT_FIXTURE.read_text(encoding="utf-8"))
    bundle["forensics"] = None
    bundle["macro"] = None
    path = runs / "bundle.json"
    path.write_text(json.dumps(bundle), encoding="utf-8")
    monkeypatch.setattr(mf_context_panel, "FIXTURE", path)
    at = _app().run()
    assert not at.exception and _strip(at)
    assert _badges(at).count("Not connected") == 2 and _badges(at).count("Sample") == 3
    monkeypatch.setattr(mf_context_panel, "FIXTURE", runs / "absent.json")           # no bundle at all: five empty chips
    st.cache_data.clear()
    at = _app().run()
    assert not at.exception and _badges(at).count("Not connected") == 5


def test_context_that_is_still_loading_shows_loading_chips(runs, monkeypatch):
    from concurrent.futures import Future

    import mf_context_panel

    monkeypatch.setattr(mf_context_panel, "builder", lambda: (lambda scope, as_of: None))
    monkeypatch.setattr(mf_context_panel, "_job", lambda *a, **k: Future())   # never finishes
    at = _app().run()
    assert not at.exception
    assert "Loading context" in _text(at) and _badges(at).count("Loading") == 5


def test_a_context_builder_that_fails_falls_back_to_sample_chips_with_a_note(runs, monkeypatch):
    from concurrent.futures import Future

    import mf_context_panel

    done = Future()
    done.set_result({"ok": False, "error": "RuntimeError: panel unreadable"})
    monkeypatch.setattr(mf_context_panel, "builder", lambda: (lambda scope, as_of: None))
    monkeypatch.setattr(mf_context_panel, "_job", lambda *a, **k: done)
    at = _app().run()
    assert not at.exception and "could not answer" in _text(at) and "SAMPLE context" in _text(at)


def test_the_context_never_changes_the_numbers(runs, monkeypatch):
    import streamlit as st

    import mf_context_panel

    with_sample = _stock_rows(_app().run())["Typical move vs market (pts)"].tolist()
    monkeypatch.setattr(mf_context_panel, "FIXTURE", runs / "absent.json")
    st.cache_data.clear()
    assert _stock_rows(_app().run())["Typical move vs market (pts)"].tolist() == with_sample


def test_no_advice_wording_in_any_coverage_view(runs):
    at = _app().run()
    for kind, picks in (("Whole universe", {}), ("Nifty 50", {}), ("A sector", {"sector": "Financial Services"}), ("One stock", {"stock": "HDFCBANK"})):
        _cov(at, kind, **picks)
        for basis in ("Versus the Nifty", "Price levels"):
            at.segmented_control(key="basis").set_value(basis).run()
            assert not at.exception
            assert scan_text(_all_text_incl_tables(at)) == [], (kind, basis)


def test_the_view_horizon_and_advanced_controls_are_wired(runs):
    at = _app().run()
    assert list(at.segmented_control(key="horizon").options) == ["Next day", "Next week", "Next month"]
    assert list(at.segmented_control(key="basis").options) == ["Versus the Nifty", "Price levels"]
    at.segmented_control(key="basis").set_value("Price levels").run()
    assert not at.exception
    at.number_input(key="adv_min").set_value(12).run()                              # more past events than the study has: thin evidence
    assert not at.exception and "fewer than the 12 you asked for" in _card_text(at)
    at.checkbox(key="impact_liquid").set_value(True).run()
    assert not at.exception
    at.date_input(key="adv_asof").set_value(date(2022, 1, 1)).run()                  # before the event: ignored with a note
    assert not at.exception and "is before the event, so it is ignored" in _text(at)
    for card in ("budget_2025", "covid_who_pandemic_2020", "rbi_hike_2026_10", "hindenburg_adani_2023"):
        at.button(key=f"card_{card}").click().run()
        assert not at.exception and at.selectbox(key="preset").value == card
    at.button(key="card_custom").click().run()
    assert at.selectbox(key="preset").value == "custom" and at.text_input(key="ev_title")


def test_the_run_listing_ignores_manifests_and_shows_a_short_run_record(runs):
    import streamlit as st

    import mf_data

    manifest = runs / GOOD.replace(".json", ".manifest.json")
    manifest.write_text(json.dumps({"manifest_version": "1", "manifest_hash": "0123456789abcdef0123456789abcdef"}), encoding="utf-8")
    rows, bad = mf_data.list_runs()
    assert len(rows) == 1 and bad == 0 and not mf_data.is_manifest(rows[0]["path"]) and mf_data.is_manifest(manifest)
    at = _app().run()
    assert not at.exception and len(at.selectbox(key="run_choice").options) == 1
    assert not any("not run artifacts" in c.value for c in at.caption)
    assert any(c.value == "Run record: 0123456789ab" for c in at.caption)
    manifest.unlink()
    st.cache_data.clear()
    assert not any("Run record" in c.value for c in _app().run().caption)             # no manifest: no line
    _edit(runs / GOOD, lambda d: d["summary"].update(manifest={"file": "x.manifest.json", "manifest_hash": "feedfacefeedface"}))
    st.cache_data.clear()
    assert any(c.value == "Run record: feedfacefeed" for c in _app().run().caption)   # the summary's own entry is enough


def test_the_report_carries_the_strip_coverage_context_and_scenario_levels(runs):
    import mf_context_panel
    import mf_coverage
    import mf_report
    from mirofish.contracts.scenario_view import ScenarioView
    from mirofish.contracts.scope import Scope, ScopeKind

    art = json.loads(EVENT_FIXTURE.read_text(encoding="utf-8"))
    raw = json.loads(SECTOR_FIXTURE.read_text(encoding="utf-8"))
    raw.pop("_fixture", None)
    view = ScenarioView.model_validate(raw)
    scope = Scope(kind=ScopeKind.SECTOR, sector="Financial Services")
    info = mf_context_panel.load_bundle(scope, date(2026, 10, 9))
    extras = {"ei": mf_coverage.filter_scope(_impact(), scope), "scope": scope, "coverage_lines": ["Financial Services: 238 classified stocks."],
              "source": "sample", "chips": mf_context_panel.chips_for_report(info["bundle"]), "chips_sample": True, "view": view,
              "view_source": "sample", "basis": "absolute", "honesty": HONESTY}
    html = mf_report.build_report_html(art, None, extras)
    for needle in (HONESTY, "Coverage", "Financial Services sector", "Context (sample context, invented values)", "Macro", "Forensics",
                   "Scenario levels: Financial Services", "Lower (p25)", "Median (p50)", "Upper (p75)", "Next month", "Sample view: invented numbers.",
                   "Financial Services compared with the Nifty", "Stock that did best"):
        assert needle in html, needle
    text = re.sub(r"<[^>]+>", " ", re.sub(r"<style>.*?</style>", "", html, flags=re.S))
    assert scan_text_allowing_prohibitions(text) == [] and "<script" not in html and 'src="http' not in html
    relative = mf_report.build_report_html(art, None, dict(extras, basis="relative"))
    assert "percent versus the Nifty" in relative
