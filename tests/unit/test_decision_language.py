"""Decision layer language and the momentum baseline.

The decision layer must describe, not instruct, and any directional claim must be
held to a naive baseline. These tests pin both properties.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import date

import pytest

from mirofish.agents.layer5_decision.decision_intelligence_agent import (
    DecisionIntelligenceAgent,
)
from mirofish.agents.layer5_decision.explanation_agent import ExplanationAgent
from mirofish.backtest.metrics import (
    compare_to_baselines,
    momentum_sign,
    paired_block_bootstrap_ci,
    wilson_interval,
)
from mirofish.contracts.base import DataQuality, Direction, Lean
from mirofish.contracts.consensus import DisagreementReport, SwarmConsensusOutput
from mirofish.contracts.decision import (
    DECISION_DISCLAIMER,
    DecisionOutput,
    SectorView,
    find_forbidden_language,
)
from mirofish.contracts.market import SectorRotationOutput, SectorStrength
from mirofish.contracts.risk import RiskAssessmentOutput

REMOVED_FIELDS = {
    "exposure_recommendation", "suggested_exposure_pct", "position_sizing_multiplier",
    "key_actions", "overweight", "underweight", "neutral",
}
EXPECTED_FIELDS = {
    "as_of", "market_stance", "conviction", "confidence_used", "confidence_source",
    "acted", "stand_aside_reason", "time_horizon_days", "what_would_change_my_mind",
    "risk_overlay_applied", "risk_overlay_note", "sector_views", "watch_items",
}
FORBIDDEN_WORDS = re.compile(
    r"overweight|underweight|position[- ]siz|exposure|\bbuy\b|\bsell\b|key_actions",
    re.IGNORECASE,
)


def _consensus(confidence: float, direction=Direction.BULLISH, calibrated=False):
    return SwarmConsensusOutput(
        agent_name="swarm_consensus", agent_id=12, as_of=date(2024, 6, 28),
        direction=direction, raw_confidence=confidence,
        calibrated_confidence=confidence if calibrated else None,
        is_calibrated=calibrated, numeric_score=0.4,
        disagreement=DisagreementReport(entropy=0.4, max_pairwise_gap=0.5),
        quality=DataQuality.LOCAL_HISTORY,
    )


def _rotation():
    sectors = {
        "Banking": SectorStrength(sector="Banking", composite_rs=3.1, rank=1, momentum_state="LEADING"),
        "IT": SectorStrength(sector="IT", composite_rs=-2.4, rank=9, momentum_state="LAGGING"),
    }
    return SectorRotationOutput(
        agent_name="sector_rotation", agent_id=7, as_of=date(2024, 6, 28),
        sectors=sectors, leaders=["Banking"], laggards=["IT"],
    )


def _risk(level="HIGH", multiplier=0.6):
    return RiskAssessmentOutput(
        agent_name="risk_assessment", agent_id=10, as_of=date(2024, 6, 28),
        risk_level=level, position_sizing_multiplier=multiplier,
        top_risks=["Elevated volatility", "Reduce exposure to anything"],
    )


@pytest.fixture
def agent(config):
    return DecisionIntelligenceAgent(config)


@pytest.fixture
def acted_output(agent, run_context):
    return agent._from_rules(run_context, _consensus(0.7), _risk(), _rotation(), 0.7)


@pytest.fixture
def stand_aside_output(agent, run_context):
    return agent._stand_aside(run_context, _consensus(0.4), _risk(), 0.4, 0.55)


class TestContract:
    def test_exact_field_set(self):
        fields = set(DecisionOutput.model_fields)
        assert EXPECTED_FIELDS <= fields
        assert not (REMOVED_FIELDS & fields)

    def test_sector_view_uses_relative_lean(self):
        assert {m.value for m in Lean} == {"STRONGER", "NEUTRAL", "WEAKER"}
        view = SectorView(sector="Banking", lean=Lean.STRONGER, conviction=0.5, rationale="x")
        assert view.supporting_agents == []

    def test_unknown_legacy_field_is_rejected(self, run_context):
        with pytest.raises(Exception):
            DecisionOutput(
                agent_name="d", agent_id=17, as_of=date(2024, 6, 28),
                market_stance=Direction.NEUTRAL, conviction=0.1, confidence_used=0.1,
                suggested_exposure_pct=80.0,
            )


class TestNoPrescriptiveLanguage:
    def test_acted_output_is_clean(self, acted_output):
        assert not (REMOVED_FIELDS & set(acted_output.model_dump()))
        assert not FORBIDDEN_WORDS.search(json.dumps(acted_output.model_dump(mode="json")))

    def test_stand_aside_output_is_clean(self, stand_aside_output):
        assert not FORBIDDEN_WORDS.search(json.dumps(stand_aside_output.model_dump(mode="json")))

    def test_rule_based_sector_views(self, acted_output):
        leans = {v.sector: v.lean for v in acted_output.sector_views}
        assert leans == {"Banking": Lean.STRONGER, "IT": Lean.WEAKER}
        assert acted_output.watch_items

    def test_risk_agent_wording_does_not_leak_into_watch_items(self, acted_output):
        assert not any("exposure" in w.lower() for w in acted_output.watch_items)

    def test_find_forbidden_language(self):
        assert "overweight" in find_forbidden_language("Overweight banks")
        assert "exposure" in find_forbidden_language("reduce exposure here")
        assert find_forbidden_language("position sizing") == ["position sizing"]
        assert find_forbidden_language("a sell-off in IT and buyback news") == []

    def test_llm_prescriptive_text_is_removed(self, agent, acted_output):
        acted_output.watch_items = ["Watch India VIX", "Buy banks on dips"]
        acted_output.sector_views = [
            SectorView(sector="Banking", lean=Lean.STRONGER, conviction=0.5,
                       rationale="Overweight Banking"),
        ]
        agent._scrub_language(acted_output)
        assert acted_output.watch_items == ["Watch India VIX"]
        assert "prescriptive" in acted_output.sector_views[0].rationale
        assert any("prescriptive" in w for w in acted_output.warnings)


class TestConfidenceGuardrails:
    def test_stand_aside_below_gate(self, stand_aside_output):
        assert stand_aside_output.acted is False
        assert stand_aside_output.stand_aside_reason
        assert stand_aside_output.market_stance == Direction.NEUTRAL
        assert stand_aside_output.sector_views == []

    def test_gate_is_55_percent(self, agent, run_context):
        run_context.put("swarm_consensus", _consensus(0.54))
        out = asyncio.run(agent.run(run_context))
        assert out.acted is False
        run_context.put("swarm_consensus", _consensus(0.56))
        out = asyncio.run(agent.run(run_context))
        assert out.acted is True

    def test_contested_swarm_at_the_cap_still_stands_aside(self, agent, run_context):
        # A contested swarm is capped at exactly 0.55; the gate must not let that through.
        contested = _consensus(0.55).model_copy(update={
            "disagreement": DisagreementReport(
                entropy=0.9, max_pairwise_gap=2.0, is_contested=True,
                dissent_summary="quant_trader dissents",
            ),
        })
        run_context.put("swarm_consensus", contested)
        out = asyncio.run(agent.run(run_context))
        assert out.acted is False
        assert "contested" in out.stand_aside_reason.lower()

    def test_risk_overlay_only_lowers_conviction(self, agent, run_context):
        low = agent._from_rules(run_context, _consensus(0.7), _risk("HIGH", 0.6), _rotation(), 0.7)
        calm = agent._from_rules(run_context, _consensus(0.7), _risk("LOW", 1.25), _rotation(), 0.7)
        assert low.conviction == pytest.approx(0.6 * 0.6)
        assert calm.conviction == pytest.approx(0.6)
        assert low.risk_overlay_applied

    def test_uncalibrated_caveat_in_note(self, acted_output):
        assert "uncalibrated" in acted_output.risk_overlay_note.lower()
        assert any(e.claim == "Confidence basis" for e in acted_output.evidence)


class TestExplanationDisclaimer:
    def test_disclaimer_and_caveat_appended_in_code(self, config, run_context, acted_output):
        run_context.put("decision_intelligence", acted_output)
        run_context.put("swarm_consensus", _consensus(0.7))
        out = asyncio.run(ExplanationAgent(config).run(run_context))
        assert DECISION_DISCLAIMER in out.disclaimer
        assert out.caveats[-1] == DECISION_DISCLAIMER
        assert "momentum" in out.disclaimer
        assert not FORBIDDEN_WORDS.search(out.headline + out.executive_summary)

    def test_missing_decision_still_carries_disclaimer(self, config, run_context):
        out = ExplanationAgent(config).offline_fallback(run_context)
        assert DECISION_DISCLAIMER in out.disclaimer


class TestMomentumBaseline:
    def test_momentum_sign(self):
        assert momentum_sign(12.0) == 1
        assert momentum_sign(-0.1) == -1
        assert momentum_sign(0.0) == -1
        assert momentum_sign(None) is None

    def test_fixed_data_exact_numbers(self):
        # 6 calls scored. realised: up,up,down,up,down,down
        # MiroFish calls: up,down,down,up,up,down  -> hits 1,0,1,1,0,1 = 4/6
        # momentum:       up,up,up,down,down,down  -> hits 1,1,0,0,1,1 = 4/6
        scores = [0.8, -0.8, -0.4, 0.8, 0.4, -0.8]
        conf = [0.6] * 6
        mom = [5.0, 3.0, 1.0, -2.0, -4.0, -9.0]
        realised = [2.0, 1.0, -1.0, 3.0, -2.0, -3.0]
        res = compare_to_baselines(scores, conf, mom, realised, lag=1, n_boot=200)
        assert res["n_calls"] == 6
        assert res["accuracy"]["mirofish"] == pytest.approx(4 / 6, abs=1e-3)
        assert res["accuracy"]["momentum_12m"] == pytest.approx(4 / 6, abs=1e-3)
        assert res["accuracy"]["always_up"] == pytest.approx(3 / 6, abs=1e-3)
        assert res["up_base_rate"] == 0.5
        assert res["accuracy_diff_vs_momentum"]["diff"] == 0.0
        assert "Too few" in res["verdict"]

    def test_neutral_calls_are_excluded(self):
        res = compare_to_baselines([0.0, 0.8], [0.5, 0.6], [1.0, 1.0], [1.0, 1.0], lag=1, n_boot=50)
        assert res["n_total"] == 2 and res["n_calls"] == 1

    def test_momentum_that_matches_outcomes_is_not_beaten(self):
        import random

        rng = random.Random(3)
        n = 300
        realised = [rng.choice([-2.0, 2.0]) for _ in range(n)]
        mom = list(realised)                              # oracle-like baseline
        scores = [rng.choice([-0.8, 0.8]) for _ in range(n)]  # coin-flip forecaster
        res = compare_to_baselines(scores, [0.6] * n, mom, realised, lag=4, n_boot=300)
        assert res["accuracy"]["momentum_12m"] == 1.0
        assert res["verdict"].startswith("Does not beat 12-month momentum")

    def test_overlap_is_flagged_and_block_ci_is_wider(self):
        import random

        rng = random.Random(11)
        # Strongly autocorrelated 0/1 differences: runs of 20.
        a, b = [], []
        for _ in range(30):
            v = rng.choice([0.0, 1.0])
            a += [v] * 20
            b += [0.5] * 20
        wide = paired_block_bootstrap_ci(a, b, block_len=20, n_boot=500, seed=1)
        narrow = paired_block_bootstrap_ci(a, b, block_len=1, n_boot=500, seed=1)
        assert (wide["ci_high"] - wide["ci_low"]) > (narrow["ci_high"] - narrow["ci_low"])
        res = compare_to_baselines(
            [0.8] * 60, [0.6] * 60, [1.0] * 60, [1.0, -1.0] * 30, lag=4, n_boot=100,
        )
        assert res["overlap"]["effective_n_approx"] == 15.0
        assert "positively dependent" in res["overlap"]["note"]

    def test_wilson_interval(self):
        lo, hi = wilson_interval(50, 100)
        assert lo < 0.5 < hi
        assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
