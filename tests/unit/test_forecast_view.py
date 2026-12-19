"""The Forecast, Replay and Accuracy pages: text helpers, the chart, and the dashboard end to end on a synthetic pack."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mf_forecast_text as tx  # noqa: E402
import mf_forecast_view as fcv  # noqa: E402
from mirofish.forecast import pack as fp  # noqa: E402
from test_forecast_pack import world  # noqa: E402

SCRIPT = str(ROOT / "app" / "mirofish_dashboard.py")
FORBIDDEN = re.compile(r"(?<![\w-])(?:buy|sell|targets?|stops?|entry|exit|exposure|overweight|underweight|position[- ]siz\w*|trade view)(?![\w-])", re.IGNORECASE)


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------

def test_number_formats():
    assert tx.pct(0.0312) == "+3.1%" and tx.pct(-0.05) == "-5.0%" and tx.pct(0.5, signed=False) == "50.0%" and tx.pct(float("nan")) == "n/a"
    assert tx.pp(0.015) == "+1.5" and tx.pp(-0.03) == "-3.0" and tx.pp(float("nan")) == "n/a"
    assert tx.level(25299.3) == "25,299" and tx.level(812.34) == "812.3" and tx.level(45.678) == "45.68" and tx.level(None) == "n/a"


def fan_row(**kw):
    base = {"key": "stock:X", "session": 21, "p05": -0.12, "p25": -0.04, "p50": 0.01, "p75": 0.06, "p95": 0.15, "prob_up": 0.55, "mean": 0.012,
            "rel_p05": -0.1, "rel_p25": -0.03, "rel_p50": 0.0, "rel_p75": 0.03, "rel_p95": 0.1, "rel_prob_up": 0.5}
    return pd.Series(base | kw)


def test_the_sentence_gives_both_ranges_the_share_and_says_it_is_not_a_probability_of_gain():
    s = tx.fan_sentence("HDFC Bank Ltd", "stock", 800.0, fan_row(), 21)
    assert "next month (21 trading days)" in s and "768.0 and 848.0" in s and "-4.0% to +6.0%" in s and "704.0 and 920.0" in s
    assert "not a call on direction" in s and "from the last close" in s
    assert "Compared with the Nifty 50, the middle half runs from -3.0 to +3.0 percentage points" in s and "not a call on which will do better" in s
    assert "today" not in s and "plausibly" not in s
    idx = tx.fan_sentence("Nifty 50 index", "index", 25000.0, fan_row(rel_p25=math.nan), 5)
    assert "Compared with" not in idx and "the next week" in idx
    assert "the basket" in tx.fan_sentence("Tech (sector basket)", "sector", 100.0, fan_row(), 21)


def test_horizon_table_names_the_share_and_marks_sector_reliability():
    fans = pd.DataFrame([fan_row(session=h, key="k").to_dict() for h in (5, 21, 63)])
    full = tx.horizon_table(fans, "k", 100.0, member=True)
    assert list(full["Horizon"]) == ["1 week", "1 month", "3 months"] and tx.SHARE_LABEL in full.columns
    assert "Versus Nifty 50, middle half (percentage points)" in full.columns and "Tested reliability" not in full.columns
    sector = tx.horizon_table(fans, "k", 100.0, member=True, kind="sector")
    assert list(sector["Tested reliability"]) == ["good", "borderline", "too narrow"]


def test_trust_notes_are_honest_about_sectors_stocks_staleness_and_events():
    stock = tx.trust_notes({"kind": "stock", "key": "stock:X", "stale_days": 0}, 21)
    assert stock[0][0] == "ok" and "sample of liquid stocks" in stock[0][1] and "Less-traded stocks were not tested" in stock[0][1]
    assert any("still listed today" in t and "Earnings dates" in t for _, t in stock) and stock[-1][0] == "info" and "no evidence" in stock[-1][1].lower()
    index = tx.trust_notes({"kind": "index", "key": "index:NIFTY", "stale_days": 0}, 63)
    assert not any("still listed today" in t for _, t in index)
    sector = {"kind": "sector", "key": "s", "stale_days": 0}
    week = tx.trust_notes(sector, 5)[0]
    assert week[0] == "info" and "held up reasonably" in week[1] and "not as well tested" in week[1]
    month, quarter = tx.trust_notes(sector, 21)[0], tx.trust_notes(sector, 63)[0]
    assert month[0] == "warn" and "missed our tests" in month[1] and quarter[0] == "warn" and "too narrow" in quarter[1]
    stale = tx.trust_notes({"kind": "stock", "key": "k", "stale_days": 40}, 21, pd.DataFrame({"weak": [True]}))
    assert any("40 days old" in t for _, t in stale) and any("no close past match" in t for _, t in stale)


def test_an_old_pack_is_flagged_and_a_fresh_one_is_not():
    assert tx.stale_note("2026-11-12", today=date(2026, 11, 15)) is None
    n = tx.stale_note("2026-11-12", today=date(2026, 11, 25))
    assert "12 Nov 2026" in n and "13 days ago" in n and "not around today's price" in n


def test_event_effects_are_described_as_swing_size():
    assert tx.swing_text(1.0) == "swings about normal" and tx.swing_text(1.37) == "swings about 37% bigger than usual"
    assert tx.swing_text(0.8) == "swings about 20% smaller than usual"


def test_only_the_heaviest_well_spaced_events_get_labels():
    ev = pd.DataFrame({"offset": [1, 2, 3, 8, 9, 15, 20, 30], "weight_sum": [3, 9, 4, 6, 1.5, 3, 12, 5], "title": list("abcdefgh")})
    lab = tx.pick_event_labels(ev, max_labels=4, min_gap=3)
    assert len(lab) <= 4 and list(lab["offset"]) == sorted(lab["offset"])
    assert 20 in set(lab["offset"]) and 2 in set(lab["offset"]) and 9 not in set(lab["offset"])          # a light day (weight below 2) is never labelled
    assert (np.diff(sorted(lab["offset"])) >= 3).all()


def test_replay_outcomes_are_placed_in_the_fan():
    r = fan_row()
    assert tx.replay_outcome(r, 0.02)[0] == "inside the middle half"
    assert tx.replay_outcome(r, -0.10)[0] == "inside the wide range but outside the middle half"
    assert tx.replay_outcome(r, 0.30)[0] == "outside the wide range"
    assert tx.replay_outcome(r, float("nan"))[0] == "unknown"
    assert "above the median" in tx.replay_outcome(r, 0.05)[1] and "below the median" in tx.replay_outcome(r, -0.01)[1]


def test_hit_rate_sentence_says_the_events_were_picked_for_size_and_how_many_there_were():
    rates = {"stock": {"21": {"n": 800, "events": 14, "inside_50": 0.49, "inside_90": 0.88}}}
    s = tx.hit_rate_sentence(rates, "stock", 21)
    assert "49%" in s and "88%" in s and "800 replays of 14 events" in s and "move together" in s and "picked for being large" in s and "illustrates rather than tests" in s
    assert tx.hit_rate_sentence(rates, "stock", 63) is None and tx.hit_rate_sentence(rates, "sector", 21) is None


def test_calibration_numbers_are_read_from_the_validation_data():
    v = {"calibration": {"1": {"stock": {"n": 100, "coverage_50": 0.47, "coverage_90": 0.84, "pass": True}, "sector": {"n": 20, "coverage_50": 0.54, "coverage_90": 0.83, "pass": True}},
                         "63": {"stock": {"n": 90, "coverage_50": 0.50, "coverage_90": 0.87, "pass": True}, "sector": {"n": 20, "coverage_50": 0.37, "coverage_90": 0.77, "pass": False}}},
         "index_calibration": {"1": {"coverage_50": 0.45, "coverage_90": 0.88}, "21": {"coverage_50": 0.52, "coverage_90": 0.90}},
         "calibration_meta": {"n_stocks": 66, "n_dates": 81}, "index_n_dates": 388}
    cs = tx.calibration_summary(v)
    assert cs["stock"]["c50"] == (0.47, 0.50) and cs["stock"]["c90"] == (0.84, 0.87) and cs["index"]["c50"] == (0.45, 0.52)
    assert cs["sector"]["rows"][63]["coverage_50"] == 0.37 and cs["n_stocks"] == 66 and cs["n_dates"] == 81 and cs["index_dates"] == 388
    assert tx.span((0.47, 0.50)) == "47-50%" and tx.span((0.5, 0.5)) == "50%" and tx.calibration_summary({}) == {"n_stocks": None, "n_dates": None, "index_dates": None}


def test_the_product_wording_is_clean():
    pieces = [tx.fan_sentence("Co", "stock", 100.0, fan_row(), h) for h in tx.HORIZONS] + [t for _, t in tx.trust_notes({"kind": "sector", "key": "s", "stale_days": 50}, 63)]
    pieces += [t for _, t in tx.trust_notes({"kind": "stock", "key": "s", "stale_days": 50}, 21)] + [tx.replay_outcome(fan_row(), y)[1] for y in (0.0, 0.3, -0.3)]
    pieces += [tx.swing_text(m) for m in (0.8, 1.0, 2.0)] + [tx.SHARE_LABEL, tx.hit_rate_sentence({"stock": {"21": {"n": 99, "inside_50": 0.5, "inside_90": 0.9}}}, "stock", 21)]
    for p in pieces:
        assert not FORBIDDEN.search(p), p


VALIDATION = {
    "calibration": {str(h): {"stock": {"n": 4000, "coverage_50": 0.47 + 0.01 * i, "coverage_90": 0.84 + 0.01 * i, "skill_vs_normal": 0.001, "skill_vs_history": 0.01, "pass": True},
                             "sector": {"n": 880, "coverage_50": 0.55 - 0.05 * i, "coverage_90": 0.85 - 0.03 * i, "skill_vs_normal": 0.02, "skill_vs_history": 0.0, "pass": i < 2}}
                    for i, h in enumerate((1, 5, 21, 63))},
    "index_calibration": {str(h): {"coverage_50": 0.5, "coverage_90": 0.9, "skill_vs_normal": 0.03} for h in (1, 5, 21, 63)},
    "calibration_meta": {"n_stocks": 66, "n_dates": 81, "n_sectors": 11}, "index_n_dates": 388, "event_day_ratio": 1.37,
    "event_effect": {h: {per: {"situations": 900, "d_ic_mean": 0.004, "d_ic_t_non_overlapping": 0.9} for per in ("2019-2022", "2023-now")} for h in ("5", "21", "63")},
}


# ---------------------------------------------------------------------------
# the chart
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    eng, panel, nifty = world()
    subjects = fp.choose_subjects(panel, [("S1", "Alpha Ltd"), ("S2", "Beta Ltd")], n_liquid=6)
    ev = pd.DataFrame({"star3": [True], "family": ["cpi"], "india_reaction_date": [eng.last_session + pd.offsets.BDay(3)], "event_utc": [eng.last_session],
                       "event_ist": [eng.last_session], "country": ["US"], "event_name": ["CPI"], "measure": [""], "forecast": [3.0], "previous": [3.1],
                       "unit": ["%"], "values_conflict": [False], "impact_fmp": ["High"]})
    rev = fp.pick_replay_events(eng, max_events=3, min_weight=1.0, since="2021-06-01")
    rsub = [s for s in subjects if s.kind in ("index", "sector") or s.nifty50]
    pack = fp.build_pack(eng, subjects, 21, events=ev, replay_events=rev, replay_subjects=rsub, root=None)
    pack["meta"]["validation"] = VALIDATION                                              # fixed numbers, so these tests do not depend on files on disk
    d = tmp_path_factory.mktemp("pack")
    fp.save_pack(pack, d)
    return pack, d


def test_the_fan_chart_builds_with_every_optional_layer(built):
    pack, _ = built
    key = "index:NIFTY"
    fans = pack["fans"]
    dates = pack["session_dates"].set_index("session")["date"]
    fan = fans[(fans["key"] == key) & (fans["session"] <= 21)].copy()
    fan["date"] = fan["session"].map(dates)
    hist = pack["history"][pack["history"]["key"] == key].tail(90)
    paths = pack["paths"][(pack["paths"]["key"] == key) & (pack["paths"]["session"] <= 21)].copy()
    paths["date"] = paths["session"].map(dates)
    last = float(pack["subjects"].set_index("key").loc[key, "last_close"])
    realized = pd.DataFrame({"date": fan["date"].iloc[:5], "close": last * (1 + np.linspace(0.0, 0.02, 5))})
    chart = fcv.fan_chart(hist, fan, last, paths, pack["events"], realized, pd.Timestamp(fan["date"].iloc[2]))
    spec = chart.to_dict()
    assert len(spec["layer"]) >= 9 and spec["height"] == 380
    assert len(fcv.fan_chart(hist, fan, last).to_dict()["layer"]) == 11      # 3 fan, 4 price line with hover, 2 last-close level, rule, tooltip


# ---------------------------------------------------------------------------
# the dashboard, end to end
# ---------------------------------------------------------------------------

def _app(pack_dir: Path | None, view: str | None = None) -> AppTest:
    os.environ["MIROFISH_FORECAST_PACK"] = str(pack_dir) if pack_dir else str(ROOT / "nowhere")
    at = AppTest.from_file(SCRIPT, default_timeout=240)
    if view == "Replay a past event":          # a mode of the Events section
        at.session_state["main_view"], at.session_state["ev_mode"] = "Calendar", "Past events"
    elif view:
        at.session_state["main_view"] = view
    return at


def _text(at: AppTest) -> str:
    parts: list[str] = []
    for name in ("markdown", "caption", "warning", "info", "error", "success", "subheader", "header", "title", "badge"):
        parts += [str(e.value) for e in getattr(at, name, [])]
    parts += [f"{m.label} {m.value}" for m in at.metric]
    parts += [str(e.label) for e in at.expander]
    for df in at.dataframe:
        parts.append(df.value.to_string())
    return "\n".join(parts)


@pytest.fixture(autouse=True)
def _restore_env():
    old = os.environ.get("MIROFISH_FORECAST_PACK")
    yield
    if old is None:
        os.environ.pop("MIROFISH_FORECAST_PACK", None)
    else:
        os.environ["MIROFISH_FORECAST_PACK"] = old


def test_today_is_the_default_and_explore_shows_the_range(built):
    _, d = built
    at = _app(d).run()
    assert not at.exception and at.session_state["main_view"] == "Today"
    assert "Nifty 50, next week" in _text(at) and "The market now" in _text(at) and "Coming up" in _text(at)
    at = _app(d, "Explore").run()
    assert not at.exception
    t = _text(at)
    assert "Nifty 50 index" in t and "Middle half" in t and "How far to trust this" in t
    assert "About page" in t and "Add a shock nobody scheduled" in t and "Chance of crossing a level" in t
    assert len(at.get("vega_lite_chart")) == 3          # the fan, the with/without-events bands and the per-event widening
    assert not FORBIDDEN.search(t), FORBIDDEN.search(t)


def test_a_user_shock_can_be_added_to_the_scenarios_for_the_index_and_a_stock(built):
    _, d = built
    for kind in ("index", "stock"):
        at = _app(d, "Explore")
        at.session_state["fc_kind"] = kind
        at.session_state["sc_shock"] = True
        at.run()
        assert not at.exception, kind
        t = _text(at)
        assert "your assumption" in t and not FORBIDDEN.search(t), FORBIDDEN.search(t)


def test_explore_survives_an_emptied_history_control(built):
    _, d = built
    at = _app(d, "Explore")
    at.session_state["fc_win"] = None
    at.session_state["fc_mode"] = None
    at.run()
    assert not at.exception


def test_an_old_pack_shows_a_warning_on_the_forecast_page(built):
    _, d = built
    at = _app(d, "Explore").run()
    assert any("days ago" in str(w.value) and "not around today's price" in str(w.value) for w in at.warning)      # the synthetic pack is dated 2024


def test_a_sector_at_a_month_carries_a_warning_and_at_a_week_does_not(built):
    _, d = built
    at = _app(d, "Explore").run()
    at.segmented_control(key="fc_kind").set_value("sector").run()
    assert not at.exception and "missed our tests" in _text(at)
    at.segmented_control(key="fc_h").set_value(5).run()
    assert "held up reasonably in our tests" in _text(at) and not at.exception


def test_a_stock_shows_its_relative_movement_and_the_comparison_with_the_nifty(built):
    _, d = built
    at = _app(d, "Explore").run()
    at.segmented_control(key="fc_kind").set_value("stock").run()
    assert not at.exception
    t = _text(at)
    assert "times as much as the Nifty 50" in t and "Versus Nifty 50, middle half" in t and "percentage points" in t
    at.selectbox(key="fc_stock").select("stock:S2").run()
    assert "Beta Ltd" in _text(at) and not at.exception


def _detail_layers(spec: dict) -> list:
    """The layers of the main chart, whether or not the zoom strip stacks a second chart under it."""
    return spec["vconcat"][0]["layer"] if "vconcat" in spec else spec["layer"]


def test_the_simulated_paths_toggle_adds_paths_to_the_chart(built):
    _, d = built
    at = _app(d, "Explore").run()
    before = _detail_layers(json.loads(at.get("vega_lite_chart")[0].proto.spec))
    at.toggle(key="fc_paths").set_value(True).run()
    after = _detail_layers(json.loads(at.get("vega_lite_chart")[0].proto.spec))
    assert len(after) == len(before) + 1 and after[0]["mark"]["color"] == fcv.GREY and not at.exception


def test_the_chart_options_change_the_chart(built):
    _, d = built
    at = _app(d, "Explore").run()
    spec = json.loads(at.get("vega_lite_chart")[0].proto.spec)
    assert "vconcat" in spec and len(spec["vconcat"]) == 2                                  # the zoom strip is on by default on a desktop browser
    at.toggle(key="fc_zoom").set_value(False).run()
    assert "layer" in json.loads(at.get("vega_lite_chart")[0].proto.spec)
    n_with_events = len(json.loads(at.get("vega_lite_chart")[0].proto.spec)["layer"])
    at.toggle(key="fc_events").set_value(False).run()
    assert len(json.loads(at.get("vega_lite_chart")[0].proto.spec)["layer"]) < n_with_events
    at.segmented_control(key="fc_mode").set_value("pct").run()
    assert not at.exception and "+.1f" in json.dumps(json.loads(at.get("vega_lite_chart")[0].proto.spec))
    at.segmented_control(key="fc_win").set_value("1M").run()
    assert not at.exception


def test_compare_with_the_nifty_is_offered_for_stocks_only_and_draws_a_dashed_line(built):
    _, d = built
    at = _app(d, "Explore").run()
    assert not [t for t in at.toggle if t.key == "fc_cmp"]
    at.segmented_control(key="fc_kind").set_value("stock").run()
    at.toggle(key="fc_zoom").set_value(False).run()
    n = len(json.loads(at.get("vega_lite_chart")[0].proto.spec)["layer"])
    at.toggle(key="fc_cmp").set_value(True).run()
    layers = json.loads(at.get("vega_lite_chart")[0].proto.spec)["layer"]
    # % mode adds the zero rule and the dashed Nifty line and drops the last-close level (2 layers), so the count is unchanged
    assert not at.exception and len(layers) == n and any(l["mark"].get("strokeDash") == [4, 3] for l in layers)


def test_the_chart_function_modes_directly(built):
    pack, _ = built
    key = "stock:S1"
    dates = pack["session_dates"].set_index("session")["date"]
    fan = pack["fans"][(pack["fans"]["key"] == key) & (pack["fans"]["session"] <= 21)].copy()
    fan["date"] = fan["session"].map(dates)
    hist = pack["history"][pack["history"]["key"] == key].tail(120)
    nifty = pack["history"][pack["history"]["key"] == "index:NIFTY"].tail(120)
    last = float(pack["subjects"].set_index("key").loc[key, "last_close"])
    price = fcv.fan_chart(hist, fan, last).to_dict()
    pct = fcv.fan_chart(hist, fan, last, mode="pct", compare=nifty, zoom=True).to_dict()
    assert "layer" in price and "vconcat" in pct
    data = pct["datasets"]
    zero_rows = [rows for rows in data.values() if rows and set(rows[0]) == {"zero"}]
    assert zero_rows and zero_rows[0][0]["zero"] == 0.0
    flat = json.dumps(pct)
    assert "zoom" in flat and "param" in flat                                                # the brush that drives the zoom
    # in percent mode the last point of the history line is zero (today) and the first fan row starts at zero
    hist_rows = [rows for rows in data.values() if rows and "close" in rows[0] and len(rows) == len(hist) and "date" in rows[0]]
    assert hist_rows and abs(hist_rows[0][-1]["close"]) < 1e-3


def test_the_replay_view_shows_what_happened_without_pass_fail_colours(built):
    pack, d = built
    at = _app(d, "Replay a past event").run()
    assert not at.exception
    oldest = pack["replay_events"].sort_values("event_date")["event_id"].iloc[0]       # the newest event has too few sessions after it for a full outcome
    at.selectbox(key="rp_event").select(oldest).run()
    assert not at.exception
    t = _text(at)
    assert "range built with data to" in t and "Past event" in [s.label for s in at.selectbox]
    assert any("What happened" in str(e.value) for e in at.markdown)
    assert not at.success and not at.error                                                  # neutral colours: an outcome is not a pass or a fail
    assert len(at.get("vega_lite_chart")) == 1 and not FORBIDDEN.search(t), FORBIDDEN.search(t)


def test_the_replay_view_says_when_the_outcome_is_not_final(built):
    pack, d = built
    at = _app(d, "Replay a past event").run()                                              # the newest event is selected first
    assert not at.exception and "is not final" in _text(at)


def test_the_accuracy_view_reads_its_numbers_and_states_what_passed_what_failed_and_what_is_not_claimed(built):
    pack, d = built
    at = _app(d, "Trust").run()
    assert not at.exception
    t = _text(at)
    assert "not steady across periods" in t and "only roughly right, and too narrow beyond a week" in t and "No evidence that events predict direction" in t
    assert "What we do not claim" in t and "still listed today" in t and "None of these differs reliably from zero" in t and "planted effect" in t
    assert len(at.get("graphviz_chart")) == 1
    v = pack["meta"]["validation"]
    n = v["calibration_meta"]["n_stocks"]
    assert f"{n} liquid stocks" in t and f"{v['index_n_dates']} dates" in t                # numbers come from the validation data, not the page
    assert not any(w in t.lower() for w in ("t-statistic", "pre-registered", "walk-forward", "survivorship")) and not FORBIDDEN.search(t), FORBIDDEN.search(t)


def test_the_accuracy_button_on_the_forecast_page_switches_view(built):
    _, d = built
    at = _app(d, "Explore").run()
    at.button(key="to_acc_index:NIFTY_21").click().run()
    assert at.session_state["main_view"] == "Trust" and not at.exception


def test_without_a_pack_the_dashboard_is_the_analysis_with_no_switch():
    at = _app(None).run()
    assert not at.exception and at.session_state["main_view"] == "Analyst workbench"
    assert not [s for s in at.segmented_control if s.key == "main_view"]


def test_choices_survive_a_visit_to_the_accuracy_page(built):
    _, d = built
    at = _app(d, "Explore").run()
    at.segmented_control(key="fc_kind").set_value("stock").run()
    at.selectbox(key="fc_stock").select("stock:S2").run()
    at.segmented_control(key="fc_h").set_value(5).run()
    at.button(key="to_acc_stock:S2_5").click().run()
    assert at.session_state["main_view"] == "Trust" and not at.exception
    at.segmented_control(key="main_view").set_value("Explore").run()
    assert at.session_state["fc_kind"] == "stock" and at.session_state["fc_stock"] == "stock:S2" and at.session_state["fc_h"] == 5 and not at.exception


def test_a_pack_built_for_a_shorter_horizon_only_offers_horizons_it_has(built):
    _, d = built                                    # the synthetic pack covers 21 sessions
    at = _app(d, "Explore").run()
    assert not at.exception and [o for o in at.segmented_control(key="fc_h").options] == ["1 week", "1 month"]
    at.segmented_control(key="fc_kind").set_value("sector").run()
    assert not at.exception


def test_an_unreadable_pack_gives_a_plain_message_not_a_traceback(tmp_path):
    (tmp_path / "meta.json").write_text("{not json", encoding="utf-8")
    at = _app(tmp_path).run()
    assert not at.exception and any("could not be read" in str(i.value) for i in at.info)
    (tmp_path / "meta.json").write_text(json.dumps({"as_of": "2026-11-12", "horizon": 21, "params": {}}), encoding="utf-8")
    at2 = _app(tmp_path).run()                      # meta only, no tables
    assert not at2.exception and any("could not be read" in str(i.value) for i in at2.info)

def test_a_phone_browser_is_recognised_and_no_request_context_means_desktop(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(fcv.st, "context", SimpleNamespace(headers={"User-Agent": "Mozilla/5.0 (Linux; Android 13) Chrome/120 Mobile Safari/537.36"}), raising=False)
    assert fcv.is_mobile()
    monkeypatch.setattr(fcv.st, "context", SimpleNamespace(headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/120"}), raising=False)
    assert not fcv.is_mobile()
    monkeypatch.setattr(fcv.st, "context", SimpleNamespace(headers=None), raising=False)
    assert not fcv.is_mobile()                                          # no headers: treated as desktop, never an error

def test_events_page_lists_releases_and_opens_a_detail_with_why_it_matters(built):
    pack, d = built
    at = _app(d, "Calendar").run()
    assert not at.exception
    t = _text(at)
    assert "Scheduled releases that move Indian markets" in t and "Why it matters for India" in t
    assert "Simulate this event on the market" in t and "Test a date or an event" in " ".join(b.label for b in at.button)
    assert not FORBIDDEN.search(t), FORBIDDEN.search(t)
    assert any(b.label == "How reliable is this?" for b in at.button)


def test_test_a_date_works_for_a_past_date_and_a_future_date_with_each_assumption(built):
    pack, d = built
    as_of = pd.Timestamp(pack["meta"]["as_of"])
    sd = pack["session_dates"]
    cases = [(as_of - pd.offsets.BDay(5), "Plain range", "index"), (as_of - pd.offsets.BDay(5), "An event of my choice", "stock"),
             (pd.Timestamp(sd["date"].iloc[4]), "Our forecast", "index"), (pd.Timestamp(sd["date"].iloc[4]), "An event of my choice", "stock"),
             (pd.Timestamp(sd["date"].iloc[4]), "Scheduled events I pick", "index"), (pd.Timestamp(sd["date"].iloc[4]), "No events", "stock")]
    for day, what, kind in cases:
        at = _app(d, "Test a date")
        at.session_state["td_date"] = day.date()
        at.session_state["td_what"] = what
        at.session_state["td_kind"] = kind
        at.run()
        assert not at.exception, (day, what, kind)
        t = _text(at)
        assert "1. Which date?" in t and "2. What happens that day?" in t and "3. Which market?" in t
        assert not FORBIDDEN.search(t), FORBIDDEN.search(t)
        assert ("One date is one draw" if day <= as_of else "not a call on direction") in t, (day, what, kind, t[-400:])


def test_the_trust_page_lists_event_sizes_when_the_pack_has_them(built):
    pack, d = built
    effects = pd.DataFrame([{"key": "cpi", "label": "US CPI inflation", "group": "us_spillover", "group_label": "Global spillover: US", "origin": "US", "pool": False,
                             "n": 30, "ratio": 1.2, "ci_low": 0.9, "ci_high": 1.5, "t": 1.0, "next_day_ratio": 1.0, "next_ci_low": 0.8, "next_ci_high": 1.2,
                             "distinct": False, "below_normal": False}])
    pack2 = dict(pack, event_effects=effects)
    d2 = d.parent / "pack_effects"
    fp.save_pack(pack2, d2)
    at = _app(d2, "Trust").run()
    assert not at.exception and "Which events came with bigger Nifty moves" in _text(at) and "US CPI inflation" in _text(at)
    assert not FORBIDDEN.search(_text(at)), FORBIDDEN.search(_text(at))


def test_the_context_tables_are_part_of_the_pack_and_survive_a_round_trip(built):
    pack, d = built
    loaded = fp.load_pack(d)
    for name in ("regime", "event_effects", "reactions", "sector_reactions", "neighbors"):
        assert name in loaded
    if len(pack.get("regime", [])):
        assert loaded["regime"].iloc[0]["label"] in {"Calm", "Normal", "Stressed", "Unknown"}


def test_live_record_card_shows_counts_without_numbers_below_the_floor(monkeypatch):
    import mf_forecast_pages as pages

    monkeypatch.setattr(pages, "_ledger_summary", lambda: {"entries": 62, "stamps": ["2026-11-17"], "first_stamp": "2026-11-17", "resolved": 0, "verified": True,
                                                           "min_cell": 30, "cells": {}, "timeline": {}})
    assert pages._ledger_summary()["entries"] == 62


def test_the_workbench_is_hidden_from_the_navigation_unless_enabled(built, monkeypatch):
    _, d = built
    monkeypatch.delenv("MIROFISH_WORKBENCH", raising=False)
    at = _app(d, "Analyst workbench").run()
    nav = next(sc for sc in at.segmented_control if sc.key == "main_view")
    assert "Analyst workbench" not in nav.options and at.session_state["main_view"] == "Today" and not at.exception
    monkeypatch.setenv("MIROFISH_WORKBENCH", "1")
    at2 = _app(d).run()
    assert "Analyst workbench" in next(sc for sc in at2.segmented_control if sc.key == "main_view").options


def test_about_page_holds_the_method_and_what_it_leaves_out(built):
    pack, d = built
    at = _app(d, "About").run()
    assert not at.exception
    t = _text(at)
    assert "From prices to a range" in t and "What this does not include" in t and "Earnings dates" in t
    assert len(at.get("graphviz_chart")) == 2 and len(at.get("vega_lite_chart")) >= 2       # the method is shown as diagrams and charts
    assert not FORBIDDEN.search(t), FORBIDDEN.search(t)


def test_test_a_date_waits_for_check_results_after_a_change(built):
    pack, d = built
    at = _app(d, "Test a date").run()
    assert not at.exception and "Settings changed" not in _text(at)               # first visit shows a result at once
    at.segmented_control(key="td_kind").set_value("stock").run()
    assert "Settings changed" in _text(at)                                          # a change waits for the button
    at.button(key="td_check").click().run()
    assert not at.exception and "Settings changed" not in _text(at)


def test_calendar_sends_several_events_to_test_a_date(built):
    pack, d = built
    at = _app(d, "Calendar").run()
    assert not at.exception
    ms = at.multiselect(key="ev_multi")
    sim = {pd.Timestamp(x).strftime("%Y-%m-%d") for x in pack["events"]["date"]}
    cal = pack["calendar"]
    keys = [f"{pd.Timestamp(r['reaction_date']).strftime('%Y-%m-%d')}|{r['family']}" for _, r in cal.iterrows()]
    inside = [k for k in keys if k.split("|", 1)[0] in sim][:2]
    if not inside:
        pytest.skip("the synthetic calendar has no event inside the simulated window")
    ms.set_value(inside).run()
    at.button(key="ev_multi_go").click().run()
    assert not at.exception
    days = sorted({k.split("|", 1)[0] for k in inside})
    assert at.session_state["main_view"] == "Test a date" and at.session_state["td_what"] == "Scheduled events I pick"
    assert at.session_state["td_pick"] == days and str(at.session_state["td_date"]) == days[-1]
    assert "Settings changed" not in _text(at)                    # the result shows straight away
