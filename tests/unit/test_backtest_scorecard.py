"""Backtest scorecard: schema, determinism, honesty of the verdict, no side effects."""

from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from mirofish.backtest.scorecard import build_scorecard
from mirofish.contracts.market import OHLCVBar, SymbolSeries

EXPECTED_KEYS = {
    "generated_on", "benchmark", "period", "horizon_days", "n_calls", "n_effective",
    "rows", "vs_momentum", "vs_always_up", "verdict", "notes",
}


def _synthetic(n: int = 1400, seed: int = 7, drift: float = 0.0004) -> SymbolSeries:
    rng = random.Random(seed)
    d = date(2012, 1, 2)
    price = 100.0
    bars = []
    while len(bars) < n:
        if d.weekday() < 5:
            price *= math.exp(drift + rng.gauss(0, 0.01))
            bars.append(OHLCVBar(symbol="SYN", d=d, open=price, high=price * 1.002,
                                 low=price * 0.998, close=price))
        d += timedelta(days=1)
    return SymbolSeries(symbol="SYN", bars=bars)


@pytest.fixture(scope="module")
def card():
    return build_scorecard(
        _synthetic(), date(2014, 1, 1), date(2099, 1, 1),
        n_boot=300, generated_on=date(2026, 1, 1),
    )


def test_schema(card):
    assert set(card) == EXPECTED_KEYS
    assert [r["name"] for r in card["rows"]] == [
        "MiroFish rule path", "12-month momentum", "Always up"
    ]
    for r in card["rows"]:
        assert set(r) == {"name", "accuracy", "brier"}
        assert 0.0 <= r["accuracy"] <= 1.0
        assert 0.0 <= r["brier"] <= 1.0
    for key in ("vs_momentum", "vs_always_up"):
        assert set(card[key]) == {"diff_pp", "ci_low", "ci_high"}
        assert card[key]["ci_low"] <= card[key]["ci_high"]
    assert set(card["period"]) == {"start", "end"}
    assert card["horizon_days"] == 21
    assert card["generated_on"] == "2026-01-01"
    assert isinstance(card["verdict"], str) and card["verdict"]
    assert len(card["notes"]) >= 5
    json.dumps(card)


def test_effective_n_is_below_nominal(card):
    assert card["n_calls"] > 0
    assert card["n_effective"] == pytest.approx(card["n_calls"] / 5, abs=0.1)


def test_diff_matches_rows(card):
    mf, mom, up = (r["accuracy"] for r in card["rows"])
    assert card["vs_momentum"]["diff_pp"] == pytest.approx((mf - mom) * 100, abs=0.05)
    assert card["vs_always_up"]["diff_pp"] == pytest.approx((mf - up) * 100, abs=0.05)


def test_deterministic():
    s = _synthetic()
    a = build_scorecard(s, date(2014, 1, 1), date(2099, 1, 1), n_boot=200,
                        generated_on=date(2026, 1, 1))
    b = build_scorecard(s, date(2014, 1, 1), date(2099, 1, 1), n_boot=200,
                        generated_on=date(2026, 1, 1))
    assert a == b


def test_verdict_mentions_both_baselines(card):
    v = card["verdict"].lower()
    assert "momentum" in v and "always-up" in v
    assert "beats 12-month momentum" not in v or card["vs_momentum"]["ci_low"] > 0
    assert "beats the always-up" not in v or card["vs_always_up"]["ci_low"] > 0


def test_no_calibrator_written(tmp_path, monkeypatch):
    """Building a scorecard must not fit or save a calibration model."""
    import mirofish.backtest.calibration as cal

    def boom(*a, **k):
        raise AssertionError("scorecard must not touch the calibrator")

    monkeypatch.setattr(cal, "save_calibrator", boom)
    monkeypatch.setattr(cal, "fit_best", boom)
    build_scorecard(_synthetic(), date(2014, 1, 1), date(2099, 1, 1), n_boot=100)


def test_too_short_series_raises():
    with pytest.raises(ValueError):
        build_scorecard(_synthetic(n=200), date(2012, 1, 1), date(2099, 1, 1), n_boot=50)


def test_committed_json_matches_schema():
    path = Path(__file__).resolve().parents[2] / "docs" / "backtest_scorecard.json"
    if not path.exists():
        pytest.skip("docs/backtest_scorecard.json not generated")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == EXPECTED_KEYS


def test_real_archive_reproduces_committed_json():
    from mirofish.core.config import get_config
    from mirofish.providers.local_history import LocalHistoryProvider

    path = Path(__file__).resolve().parents[2] / "docs" / "backtest_scorecard.json"
    cfg = get_config()
    provider = LocalHistoryProvider(cfg)
    if not provider.available or not path.exists():
        pytest.skip("local history archive or committed scorecard absent")
    series = provider.fetch_ohlcv(cfg.benchmark)
    if series is None:
        pytest.skip("benchmark not in archive")
    committed = json.loads(path.read_text(encoding="utf-8"))
    fresh = build_scorecard(
        series, date.fromisoformat("2018-01-01"), date(2099, 12, 31),
        benchmark=cfg.benchmark,
    )
    for key in ("rows", "vs_momentum", "vs_always_up", "n_calls", "n_effective", "period"):
        assert fresh[key] == committed[key]
