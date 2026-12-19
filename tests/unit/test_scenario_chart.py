"""Headless tests for the Scenario levels chart and the compare view (app/mf_scenario_chart.py, app/mf_compare.py).

The widgets run in Streamlit's AppTest through small wrapper scripts written to a temp folder; the figures are also
checked directly. The three frozen fixtures carry a `_fixture` key that is popped before validating.
"""

from __future__ import annotations

import copy
import json
import random
import re
import sys
import textwrap
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from google.protobuf.json_format import MessageToJson  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402
from streamlit.testing.v1.element_tree import Block  # noqa: E402

from mirofish.contracts import ScenarioView  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
FIXTURES = ROOT / "tests" / "fixtures"
NAMES = ["nifty50", "sector", "stock"]
BANNED = re.compile(
    r"(?<![\w-])(?:buy\w*|sell\w*|targets?|stops?|stop[- ]loss|signals?|trade[- ]views?|exposure|position[- ]siz\w*|predicts?)(?![\w-])",
    re.IGNORECASE)

if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import mf_compare as cmp  # noqa: E402
import mf_scenario_chart as sc  # noqa: E402

SINGLE = textwrap.dedent('''
    import json, os, sys
    sys.path.insert(0, os.environ["MF_APP"])
    import streamlit as st
    from mirofish.contracts import ScenarioView
    from mf_scenario_chart import render_scenario_levels

    def load(path):
        d = json.load(open(path, encoding="utf-8"))
        d.pop("_fixture", None)
        return ScenarioView.model_validate(d)

    render_scenario_levels(load(os.environ["MF_VIEW"]), basis=os.environ.get("MF_BASIS", "absolute"),
                           chart=os.environ.get("MF_CHART", "candles"), key="t")
''')
COMPARE = textwrap.dedent('''
    import json, os, sys
    sys.path.insert(0, os.environ["MF_APP"])
    import streamlit as st
    from mirofish.contracts import ScenarioView
    from mf_compare import render_compare

    def load(path):
        d = json.load(open(path, encoding="utf-8"))
        d.pop("_fixture", None)
        return ScenarioView.model_validate(d)

    render_compare(load(os.environ["MF_VIEW"]), load(os.environ["MF_VIEW_B"]), key="c")
''')


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def raw(name: str) -> dict:
    return json.loads((FIXTURES / f"scenario_view_{name}.json").read_text(encoding="utf-8"))


def view(name: str) -> ScenarioView:
    d = raw(name)
    d.pop("_fixture", None)
    return ScenarioView.model_validate(d)


def write(tmp_path: Path, doc: dict, fname: str) -> str:
    p = tmp_path / fname
    p.write_text(json.dumps(doc), encoding="utf-8")
    return str(p)


def run_single(tmp_path, monkeypatch, doc: dict | str, basis="absolute", chart="candles") -> AppTest:
    path = write(tmp_path, raw(doc) if isinstance(doc, str) else doc, "view.json")
    monkeypatch.setenv("MF_APP", str(APP))
    monkeypatch.setenv("MF_VIEW", path)
    monkeypatch.setenv("MF_BASIS", basis)
    monkeypatch.setenv("MF_CHART", chart)
    at = AppTest.from_string(SINGLE, default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def run_compare(tmp_path, monkeypatch, a: dict | str, b: dict | str) -> AppTest:
    monkeypatch.setenv("MF_APP", str(APP))
    monkeypatch.setenv("MF_VIEW", write(tmp_path, raw(a) if isinstance(a, str) else a, "a.json"))
    monkeypatch.setenv("MF_VIEW_B", write(tmp_path, raw(b) if isinstance(b, str) else b, "b.json"))
    at = AppTest.from_string(COMPARE, default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _elements(node):
    for child in node.children.values():
        if isinstance(child, Block):
            yield from _elements(child)
        else:
            yield child


def rendered_text(at: AppTest) -> str:
    """Everything the page shows: every element's proto (which holds titles, annotations, hover text of a figure)."""
    parts = []
    for el in _elements(at.main):
        try:
            parts.append(MessageToJson(el.proto))
        except Exception:
            pass
        if getattr(el, "type", "") == "table":
            parts.append(str(el.value.to_dict()))
    return "\n".join(parts)


def badge_texts(at: AppTest) -> list[str]:
    return [m.value for m in at.markdown if "-badge[" in m.value]


def scan(text: str, view_: ScenarioView | None = None) -> list[str]:
    """Banned words found in `text`. The frozen caption's own disclaimer is the one string allowed to name them."""
    if view_ is not None:
        text = text.replace(view_.caption, "")
    return BANNED.findall(text)


def figure_text(fig) -> str:
    return fig.to_json()


def cone_pair(fig):
    """(upper, lower) cone traces: the lower is the filled one named 'Middle half of past analogues'."""
    for i, t in enumerate(fig.data):
        if t.fill == "tonexty" and str(t.name).startswith("Middle half"):
            return fig.data[i - 1], t
    raise AssertionError("no cone in figure")


# ---------------------------------------------------------------------------
# Rendering the three fixtures, both bases, both chart types
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("basis", ["absolute", "relative"])
@pytest.mark.parametrize("chart", ["candles", "line"])
def test_fixtures_render_everywhere(tmp_path, monkeypatch, name, basis, chart):
    v = view(name)
    at = run_single(tmp_path, monkeypatch, name, basis, chart)
    assert len(at.get("plotly_chart")) == 1
    assert len(at.table) == 1 and len(at.table[0].value) == 3        # three levels at the chosen horizon
    text = rendered_text(at)
    assert v.honesty_strip in text and v.caption in text            # always shown
    badges = " ".join(badge_texts(at))
    assert f"Evidence: {sc.EVIDENCE_WORD[v.evidence_level]}" in badges
    assert f"{v.n_events} past events" in badges
    for label in v.level_labels().values():
        assert label.split(", ", 1)[1] in text                      # right-axis labels are in the figure
    assert scan(text, v) == []
    assert at.segmented_control[0].value == 21                      # horizon selector defaults to the longest


def test_index_has_no_relative_basis_so_it_falls_back_with_a_note(tmp_path, monkeypatch):
    at = run_single(tmp_path, monkeypatch, "nifty50", "relative")
    assert any(c.value == "There is no comparison with the Nifty for this selection, so price levels are shown instead."
               for c in at.caption)


def test_relative_basis_uses_levels_rel_and_hides_baseline_band():
    v = view("sector")
    fig = sc.build_figure(v, "relative", "candles", 21)
    assert "Normal-day range" not in fig.to_json()
    assert fig.layout.yaxis.title.text == "Move versus the Nifty (%)"
    cone_hi, cone_lo = cone_pair(fig)
    assert cone_hi.y[-1] == pytest.approx(v.levels_rel[-1].p75)
    assert cone_lo.y[-1] == pytest.approx(v.levels_rel[-1].p25)
    assert not any(t.type == "candlestick" for t in fig.data)        # no relative history to draw


def test_absolute_cone_starts_at_last_close_and_median_matches():
    v = view("stock")
    fig = sc.build_figure(v, "absolute", "candles", 5)
    hi, lo = cone_pair(fig)
    assert hi.y[0] == lo.y[0] == v.last_close
    med = next(t for t in fig.data if t.name == "Median of past analogues")
    assert list(med.y) == [p.median for p in v.levels_abs]
    assert any(t.type == "candlestick" for t in fig.data)
    assert any("Normal-day range" in str(t.name) for t in fig.data)


def test_line_toggle_and_missing_ohlc_fall_back_to_line_or_note(tmp_path, monkeypatch):
    v = view("stock")
    line = sc.build_figure(v, "absolute", "line", 21)
    assert not any(t.type == "candlestick" for t in line.data)
    assert any(t.name == "Recent history (close)" for t in line.data)
    d = raw("stock")
    d["history"] = []
    at = run_single(tmp_path, monkeypatch, d)
    assert any("not drawn" in c.value for c in at.caption)
    fig = sc.build_figure(ScenarioView.model_validate({k: v_ for k, v_ in d.items() if k != "_fixture"}), "absolute", "candles", 21)
    assert fig is not None and not any(t.type == "candlestick" for t in fig.data)


def test_event_marker_and_as_of_line():
    d = raw("stock"); d.pop("_fixture")
    d["event_date"] = (date.fromisoformat(d["as_of"]) - timedelta(days=10)).isoformat()
    replay = ScenarioView.model_validate(d)
    fig = sc.build_figure(replay, "absolute", "candles", 21)
    texts = [a.text for a in fig.layout.annotations]
    assert "As of" in texts and "Event" in texts
    same = sc.build_figure(view("stock"), "absolute", "candles", 21)
    assert "Event day, as of" in [a.text for a in same.layout.annotations]


def test_analogues_limited_and_named_on_hover():
    d = raw("stock"); d.pop("_fixture")
    base = d["analogues"][0]
    d["analogues"] = [dict(base, event=f"Past event number {i}", date=f"20{10 + i}-03-01") for i in range(12)]
    d["n_events"] = 12
    v = ScenarioView.model_validate(d)
    fig = sc.build_figure(v, "absolute", "line", 21)
    named = [t for t in fig.data if str(t.name).startswith("Past event number")]
    assert len(named) == sc.MAX_ANALOGUES
    assert all("%{fullData.name}" in t.hovertemplate for t in named)
    assert any("Past events, thin lines" in str(t.name) for t in fig.data)


def test_right_axis_labels_do_not_collide():
    for name in NAMES:
        v = view(name)
        for basis in ("absolute", "relative"):
            use, _ = sc._resolve_basis(v, basis)
            fig = sc.build_figure(v, use, "candles", 1)               # shortest horizon: the tightest cone
            labels = [a for a in fig.layout.annotations if a.text and a.xref == "paper" and a.xanchor == "left" and "<br><b>" in a.text]
            assert len(labels) == 3
            y0, y1 = fig.layout.yaxis.range
            plot_h = sc.CHART_HEIGHT - 30 - 90
            px = sorted((a.y - y0) / (y1 - y0) * plot_h + (a.yshift or 0) for a in labels)
            assert min(b - a for a, b in zip(px, px[1:])) >= sc.LABEL_GAP_PX - 1e-6


def test_basket_titles():
    d = raw("sector"); d.pop("_fixture")
    d["subject"] = {"kind": "BASKET", "id": "UNIVERSE", "name": "All liquid stocks", "n_members": 900, "basket_note": "Equal weight."}
    d["scope"] = {"kind": "UNIVERSE", "sector": None, "symbol": None}
    v = ScenarioView.model_validate(d)
    assert sc.build_figure(v, "absolute", "candles", 21).layout.yaxis.title.text == "Equal-weight basket, rebased to 100"
    assert sc.build_figure(v, "relative", "candles", 21).layout.yaxis.title.text == "Move versus the Nifty (%)"
    assert "this basket of stocks" in sc.scenario_levels_summary(v)


# ---------------------------------------------------------------------------
# Footer: evidence, shrunk note, warnings, thin evidence, empty levels
# ---------------------------------------------------------------------------

def test_thin_evidence_and_shrunk_note(tmp_path, monkeypatch):
    v = view("stock")
    assert v.evidence_level == "THIN" and v.shrunk_to == "sector"
    at = run_single(tmp_path, monkeypatch, "stock")
    text = rendered_text(at)
    assert "Evidence: Thin" in text
    assert "Cone taken from sector estimate" in " ".join(c.value for c in at.caption)
    assert "2 with this stock" in text and "6 past events" in text
    assert "Few past events: read as an illustration." in sc.scenario_levels_summary(v)
    assert len(at.expander) == 1 and "Warnings and limits" in at.expander[0].label
    assert any("shrunk toward its sector" in x for x in rendered_text(at).split("\\n"))


def test_empty_levels_gives_a_graceful_message(tmp_path, monkeypatch):
    d = raw("stock")
    d.update(levels_abs=[], levels_rel=[], baseline_band=[], analogues=[], last_close=None, evidence_level="NONE",
             n_events=0, n_events_subject=0, shrunk_to=None, history=[])
    at = run_single(tmp_path, monkeypatch, d)
    assert len(at.get("plotly_chart")) == 0
    assert any("No scenario levels are available" in i.value for i in at.info)
    text = rendered_text(at)
    assert d["honesty_strip"] in text and "Evidence: None" in text
    v = ScenarioView.model_validate({k: x for k, x in d.items() if k != "_fixture"})
    assert sc.build_figure(v, "absolute", "candles", 21) is None
    assert "No scenario levels" in sc.scenario_levels_summary(v)


def test_horizon_selector_changes_the_table(tmp_path, monkeypatch):
    at = run_single(tmp_path, monkeypatch, "stock")
    before = at.table[0].value["Value"].tolist()
    at.segmented_control[0].set_value(1).run()
    assert not at.exception
    assert at.table[0].value["Value"].tolist() != before


def test_summary_sentence_is_plain_and_complete():
    s = sc.scenario_levels_summary(view("stock"))
    assert s.startswith("In 6 similar past events this stock ended")  # fewer than 5 own events: no "typically"
    assert "21 trading days" in s and "middle" in s and "normal-day range of" in s
    assert scan(s) == []
    rel = sc.scenario_levels_summary(view("sector"), basis="relative", horizon=5)
    assert "compared with the Nifty" in rel and "%" in rel
    assert "normal-day" not in rel


# ---------------------------------------------------------------------------
# Compare
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("a,b", [("stock", "sector"), ("stock", "nifty50"), ("sector", "nifty50"), ("nifty50", "stock")])
def test_compare_renders(tmp_path, monkeypatch, a, b):
    at = run_compare(tmp_path, monkeypatch, a, b)
    assert len(at.get("plotly_chart")) == 1
    df = at.table[0].value
    assert {"Horizon", "A median", "A p25", "A p75", "B median", "B p25", "B p75", "Median gap (B minus A)"} <= set(df.columns)
    assert len(df) == 3
    text = rendered_text(at)
    assert "rebased to 100" in text and "Evidence" in text
    assert scan(text, view(a)) == []
    badges = badge_texts(at)
    assert len(badges) == 2 and all("past events" in x for x in badges)


def test_compare_figure_is_rebased_to_100_and_has_both_bands():
    a, b = view("stock"), view("sector")
    fig = cmp.compare_figure(a, b)
    medians = [t for t in fig.data if str(t.name).endswith("median")]
    assert len(medians) == 2
    assert all(t.y[0] == pytest.approx(100.0) for t in medians)
    assert fig.layout.yaxis.title.text == "Level rebased to 100 at the last close"
    assert sum(1 for t in fig.data if t.fill == "tonexty") == 2
    assert medians[0].y[-1] == pytest.approx(a.levels_abs[-1].median / a.last_close * 100)


def test_compare_different_events_labels_include_the_event():
    a = view("stock")
    d = raw("stock"); d.pop("_fixture")
    d.update(event_type="MACRO_DATA", event_title="CPI print above forecast (illustrative event)")
    b = ScenarioView.model_validate(d)
    fig = cmp.compare_figure(a, b)
    names = [str(t.name) for t in fig.data]
    assert any("CPI print above forecast" in n for n in names)
    assert "different" not in cmp.compare_sentence(a, b)             # sentence still renders
    assert "overlap" in cmp.compare_sentence(a, a)


def test_compare_with_one_side_empty_is_graceful(tmp_path, monkeypatch):
    d = raw("stock")
    d.update(levels_abs=[], levels_rel=[], baseline_band=[], analogues=[], last_close=None, history=[], evidence_level="NONE",
             n_events=0, n_events_subject=0, shrunk_to=None)
    at = run_compare(tmp_path, monkeypatch, "sector", d)
    assert len(at.get("plotly_chart")) == 0
    assert any("cannot be compared" in i.value for i in at.info)


def test_compare_without_price_on_one_side_warns(tmp_path, monkeypatch):
    d = raw("sector"); d["levels_abs"] = []; d["baseline_band"] = []; d["last_close"] = None
    for a in d["analogues"]:
        a["path_abs"] = None
    at = run_compare(tmp_path, monkeypatch, "stock", d)
    assert any("not directly comparable" in w.value for w in at.warning)


# ---------------------------------------------------------------------------
# Banned wording
# ---------------------------------------------------------------------------

def test_wording_scan_over_figures_and_text_from_dirty_upstream():
    dirty = raw("stock"); dirty.pop("_fixture")
    dirty["event_title"] = "Analysts say buy the dip, sell the rally: new target and stop (illustrative)"
    dirty["warnings"] = ["Do not read this as a trade view or a signal; it predicts nothing about exposure."]
    dirty["analogues"][0]["event"] = "Brokers raised the target after the stop-loss hit"
    dirty["validation_caveat"] = "Not a position size guide."
    v = ScenarioView.model_validate(dirty)
    for basis in ("absolute", "relative"):
        for chart in ("candles", "line"):
            assert scan(figure_text(sc.build_figure(v, basis, chart, 5))) == []
    assert scan(sc.scenario_levels_summary(v), None) == []
    assert scan(sc.clean(dirty["event_title"])) == []
    assert "measured outcome" in sc.clean("price target")


def test_wording_scan_on_fixture_figures_and_compare():
    for name in NAMES:
        v = view(name)
        for basis in ("absolute", "relative"):
            use, _ = sc._resolve_basis(v, basis)
            for chart in ("candles", "line"):
                fig = sc.build_figure(v, use, chart, 21)
                assert scan(figure_text(fig)) == []
                assert scan(sc.scenario_levels_summary(v, basis=basis)) == []
    for a in NAMES:
        for b in NAMES:
            fig = cmp.compare_figure(view(a), view(b))
            assert scan(figure_text(fig)) == [] and scan(cmp.compare_sentence(view(a), view(b))) == []


# ---------------------------------------------------------------------------
# Property: a valid contract never gives a zero-width cone
# ---------------------------------------------------------------------------

def random_view(seed: int) -> ScenarioView:
    rnd = random.Random(seed)
    d = raw("stock"); d.pop("_fixture")
    lc = rnd.choice([55.0, 480.0, 1720.0, 24850.0])
    top = rnd.choice([1, 5, 21, 21])
    drift, width = rnd.uniform(-0.02, 0.02), rnd.choice([0.0, 0.0, 1e-7, 0.001, 0.02, 0.1])
    levels_abs, levels_rel = [], []
    for s in range(top + 1):
        m = lc * (1 + drift * s / max(top, 1))
        w = lc * width * (s / max(top, 1))
        levels_abs.append({"session": s, "p25": m - w, "median": m, "p75": m + w})
        pm = (m / lc - 1) * 100
        pw = width * 100 * (s / max(top, 1))
        levels_rel.append({"session": s, "p25": pm - pw, "median": pm, "p75": pm + pw})
    d.update(last_close=lc, levels_abs=levels_abs, levels_rel=levels_rel, horizons=[h for h in (1, 5, 21) if h <= top],
             baseline_band=[{"session": s, "low": lc * (1 - 0.01 * s ** 0.5), "high": lc * (1 + 0.01 * s ** 0.5)} for s in range(top + 1)],
             analogues=[], history=d["history"][-rnd.choice([0, 3, 60]):] if rnd.random() < 0.8 else [])
    return ScenarioView.model_validate(d)


@pytest.mark.parametrize("seed", range(40))
def test_cone_is_never_zero_width(seed):
    v = random_view(seed)
    for basis in ("absolute", "relative"):
        fig = sc.build_figure(v, basis, "candles", v.horizons[-1] if v.horizons else None)
        hi, lo = cone_pair(fig)
        assert len(hi.y) == len(lo.y) == len(v.levels_abs) >= 2
        assert all(h > l for h, l in zip(hi.y[1:], lo.y[1:])), (seed, basis)
        assert hi.y[0] >= lo.y[0]                                    # session 0 is the last close
        med = next(t for t in fig.data if t.name == "Median of past analogues")
        assert all(l <= m <= h for l, m, h in zip(lo.y, med.y, hi.y))


@pytest.mark.parametrize("name", NAMES)
def test_fixture_cones_are_open_and_ordered(name):
    v = view(name)
    for basis in ("absolute", "relative"):
        use, _ = sc._resolve_basis(v, basis)
        hi, lo = cone_pair(sc.build_figure(v, use, "line", 21))
        assert all(h > l for h, l in zip(hi.y[1:], lo.y[1:]))
