"""Validation integrity: the tightened pass rule and the forward-chained headline."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mirofish.impact import loader, validation

ROOT = Path(__file__).resolve().parents[2]


# -- the pass rule ---------------------------------------------------------------
def _head(model_ci=(0.008, 0.039), model=0.024, mom=0.022, paired=(-0.023, 0.027)):
    return {"model_ci": list(model_ci), "model_mean": model, "stock_momentum_mean": mom,
            "model_minus_momentum_ci": None if paired is None else list(paired)}


def test_the_original_letter_pass_no_longer_passes_when_the_paired_interval_includes_zero():
    h = _head()                                           # the 0.002 pass that prompted the change
    assert validation.legacy_headline_passed(h) is True
    assert validation.headline_passed(h) is False


def test_a_pass_needs_the_paired_interval_lower_bound_above_zero():
    assert validation.headline_passed(_head(paired=(0.001, 0.05))) is True
    assert validation.headline_passed(_head(paired=(0.0, 0.05))) is False      # touching zero is not excluding it
    assert validation.headline_passed(_head(paired=None)) is False             # no paired interval: no pass
    assert validation.headline_passed(_head(paired=(None, 0.05))) is False


def test_the_new_rule_is_never_looser_than_the_original():
    rng = np.random.default_rng(3)
    for _ in range(500):
        lo = rng.normal(0, 0.03)
        h = _head(model_ci=(lo, lo + abs(rng.normal(0.03, 0.01))), model=rng.normal(0.02, 0.02),
                  mom=rng.normal(0.02, 0.02), paired=(rng.normal(0, 0.03), 0.05))
        if validation.headline_passed(h):
            assert validation.legacy_headline_passed(h)


def test_every_other_original_condition_still_applies():
    assert validation.headline_passed(_head(model_ci=(-0.01, 0.03), paired=(0.01, 0.05))) is False
    assert validation.headline_passed(_head(model=0.01, mom=0.02, paired=(0.01, 0.05))) is False
    assert validation.headline_passed({}) is False


# -- forward-chained training ------------------------------------------------------
def test_forward_training_uses_only_earlier_events_beyond_the_purge():
    t0 = [0, 21, 22, 100, 150, 200]
    tr, tier = validation.training_set(5, t0, ["A"] * 6, [True] * 6, scheme="forward")
    assert tr == [0, 1, 2, 3, 4] and tier == "same_type"
    tr, _ = validation.training_set(3, t0, ["A"] * 6, [True] * 6, scheme="forward")
    assert tr == [0, 1, 2]
    assert 4 not in tr and 5 not in tr                         # later events never train


def test_forward_purge_boundary_is_exact():
    t0 = [0, 1, 2, 100, 179, 180, 201]
    # held-out at 201: 22 sessions after 179 (kept), 21 after 180 (purged)
    tr, _ = validation.training_set(6, t0, ["A"] * 7, [True] * 7, scheme="forward")
    assert 4 in tr and 5 not in tr and tr == [0, 1, 2, 3, 4]


def test_first_events_have_no_training_set_in_forward_mode():
    t0 = [0, 100, 200, 300]
    for e in (0, 1, 2):
        tr, tier = validation.training_set(e, t0, ["A"] * 4, [True] * 4, scheme="forward")
        assert tr == [] and tier == "market"                   # fewer than min_train earlier events
    tr, tier = validation.training_set(3, t0, ["A"] * 4, [True] * 4, scheme="forward")
    assert tr == [0, 1, 2] and tier == "same_type"


def test_loeo_still_trains_on_later_events_and_unknown_schemes_are_refused():
    tr, _ = validation.training_set(0, [0, 100, 200, 300], ["A"] * 4, [True] * 4)
    assert tr == [1, 2, 3]
    with pytest.raises(ValueError):
        validation.training_set(0, [0], ["A"], [True], scheme="shuffle")


# -- end to end on a synthetic world -------------------------------------------------
def _weekdays(n, start=date(2019, 1, 1)):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _series(dates, closes):
    return pd.Series(np.asarray(closes, float), index=pd.DatetimeIndex(pd.to_datetime(dates)))


def _world(n_stocks=40, n=900):
    dates = _weekdays(n)
    rng = np.random.default_rng(11)
    bench = _series(dates, 1000 * np.cumprod(1 + rng.normal(0.0003, 0.008, n)))
    stocks = {f"V{i}": _series(dates, 100 * np.cumprod(1 + rng.normal(0.0003, 0.015, n)))
              for i in range(n_stocks)}
    meta = {s: loader.SymbolMeta(s, sector=f"Sec{i % 6}") for i, s in enumerate(stocks)}
    panel = loader.build_panel(stocks, bench, meta)
    cat = [{"id": f"e{k}", "title": f"E{k}", "event_type": "RATE_DECISION" if k % 2 else "BUDGET",
            "event_date": dates[idx]} for k, idx in enumerate((300, 380, 460, 540, 620, 700))]
    return panel, cat


def test_report_has_the_new_blocks_and_a_consistent_verdict():
    panel, cat = _world()
    r = validation.build_report(panel, cat, generated_on=date(2026, 1, 1), n_perm=30, n_boot=100)
    v = r["verdict"]
    for key in ("label", "headline", "caveat", "headline_passed", "legacy_rule_passed", "legacy_rule_note", "rule"):
        assert key in v
    assert v["label"] == ("useful" if v["headline_passed"] else "no evidence of skill")
    assert v["legacy_rule_passed"] in (True, False)
    assert "tightened" in v["legacy_rule_note"] and "stricter" in v["legacy_rule_note"]
    assert r["scheme"] == "forward_chained" and v["scheme"] == "forward_chained"
    assert "exploratory" in r and "rows" in r["exploratory_loeo"]
    assert r["exploratory_loeo"]["label"].startswith("EXPLORATORY")
    assert r["protocol_amendments"]
    json.dumps(r)


def test_headline_evaluation_never_trains_on_a_later_or_purged_event(monkeypatch):
    panel, cat = _world()
    prep, _ = validation.prepare(panel, cat)
    trained: dict[int, list[int]] = {}
    real = validation.predict

    def spy(p, train, hi):
        trained[len(trained)] = list(train)
        return real(p, train, hi)

    monkeypatch.setattr(validation, "predict", spy)
    evals, _ = validation.evaluate_setup(prep, scheme="forward")
    assert evals and trained
    t0 = prep.t0
    for (e, _hi) in evals:
        train, _tier = validation.training_set(e, t0, prep.types, [True] * len(t0), scheme="forward")
        assert train and all(t0[e] - t0[j] > validation.PURGE for j in train)
    for train in trained.values():       # every training set the evaluation really used
        assert train == sorted(train)
    # the synthetic world has 6 events; the first three have no earlier history to train on
    assert len({e for e, _ in evals}) == 3 and min(e for e, _ in evals) == 3


# -- the committed report -----------------------------------------------------------
REPORT = ROOT / "docs" / "impact_validation.json"


@pytest.mark.skipif(not REPORT.exists(), reason="validation report not generated")
def test_committed_report_obeys_the_tightened_rule_and_keeps_ui_keys():
    d = json.loads(REPORT.read_text(encoding="utf-8"))
    v = d["verdict"]
    for key in ("label", "headline", "caveat", "headline_passed", "legacy_rule_passed"):
        assert key in v
    for key in ("rows", "notes", "exploratory", "exploratory_loeo", "generated_on", "horizons"):
        assert key in d
    ci = v["headline"]["model_minus_momentum_ci"]
    assert v["headline_passed"] == validation.headline_passed(v["headline"])
    if v["headline_passed"]:
        assert ci[0] is not None and ci[0] > 0
    assert v["label"] == ("useful" if v["headline_passed"] else "no evidence of skill")
    assert not (v["headline_passed"] and not v["legacy_rule_passed"])   # never looser than the original
