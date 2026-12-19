"""Data contracts - the validation that stops bad LLM output reaching agents."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from mirofish.contracts.base import Direction, Evidence, Opinion
from mirofish.contracts.market import OHLCVBar, SymbolSeries
from mirofish.contracts.scenario import Scenario, ScenarioSet


class TestDirection:
    def test_scores_are_ordered(self):
        assert (
            Direction.STRONG_BEARISH.score
            < Direction.BEARISH.score
            < Direction.NEUTRAL.score
            < Direction.BULLISH.score
            < Direction.STRONG_BULLISH.score
        )

    def test_round_trips_through_score(self):
        for d in Direction:
            assert Direction.from_score(d.score) == d

    def test_clamps_out_of_range(self):
        assert Direction.from_score(5.0) == Direction.STRONG_BULLISH
        assert Direction.from_score(-5.0) == Direction.STRONG_BEARISH


class TestOHLCV:
    def test_valid_bar(self):
        bar = OHLCVBar(symbol="X", d=date(2024, 1, 1), open=10, high=12, low=9, close=11)
        assert bar.close == 11

    def test_high_below_low_is_rejected(self):
        with pytest.raises(ValidationError):
            OHLCVBar(symbol="X", d=date(2024, 1, 1), open=10, high=5, low=9, close=7)

    def test_unknown_field_is_rejected(self):
        # extra="forbid" is what makes schema drift fail loudly.
        with pytest.raises(ValidationError):
            OHLCVBar(
                symbol="X", d=date(2024, 1, 1), open=1, high=1, low=1, close=1,
                unexpected_field=True,
            )


class TestSymbolSeries:
    def test_pct_change(self):
        bars = [
            OHLCVBar(symbol="X", d=date(2024, 1, i + 1), open=100, high=100, low=100, close=100 + i)
            for i in range(5)
        ]
        series = SymbolSeries(symbol="X", bars=bars)
        assert series.last_close == 104
        assert series.pct_change(4) == pytest.approx(4.0)

    def test_pct_change_insufficient_data(self):
        assert SymbolSeries(symbol="X", bars=[]).pct_change(1) is None


class TestOpinion:
    def test_signed_score_combines_direction_and_conviction(self):
        o = Opinion(
            author="t", direction=Direction.BULLISH, conviction=0.5,
            horizon_days=21, rationale="x",
        )
        assert o.signed_score == pytest.approx(0.25)

    def test_conviction_bounds_enforced(self):
        with pytest.raises(ValidationError):
            Opinion(
                author="t", direction=Direction.BULLISH, conviction=1.5,
                horizon_days=21, rationale="x",
            )

    def test_horizon_must_be_positive(self):
        with pytest.raises(ValidationError):
            Opinion(
                author="t", direction=Direction.NEUTRAL, conviction=0.5,
                horizon_days=0, rationale="x",
            )


def _scenario(name: str, p: float, move: float = 1.0) -> Scenario:
    return Scenario(
        name=name, probability=p, narrative="n",
        market_direction=Direction.NEUTRAL, expected_move_pct=move, horizon_days=21,
    )


class TestScenarioSet:
    def test_accepts_probabilities_summing_to_one(self):
        s = ScenarioSet(
            scenarios=[_scenario("A", 0.5), _scenario("B", 0.5)],
            base_case="A", key_uncertainty="u",
        )
        assert len(s.scenarios) == 2

    def test_rejects_probabilities_that_do_not_sum_to_one(self):
        # This is the guard against an LLM returning a non-distribution.
        with pytest.raises(ValidationError, match="probabilities sum"):
            ScenarioSet(
                scenarios=[_scenario("A", 0.9), _scenario("B", 0.9)],
                base_case="A", key_uncertainty="u",
            )

    def test_rejects_base_case_not_in_scenarios(self):
        with pytest.raises(ValidationError, match="base_case"):
            ScenarioSet(
                scenarios=[_scenario("A", 0.5), _scenario("B", 0.5)],
                base_case="C", key_uncertainty="u",
            )

    def test_requires_at_least_two_scenarios(self):
        with pytest.raises(ValidationError):
            ScenarioSet(scenarios=[_scenario("A", 1.0)], base_case="A", key_uncertainty="u")


class TestEvidence:
    def test_minimal_evidence(self):
        e = Evidence(source_agent="a", claim="c")
        assert e.provenance.value == "LIVE"
