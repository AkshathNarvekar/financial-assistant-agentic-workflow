"""End-to-end: all 20 agents in offline mode.

This is the test that proves the system runs. It uses synthetic data and
rule-based fallbacks, so it needs no credentials and no network, and it asserts
the properties that must hold on every run - not just that nothing crashed.
"""

from __future__ import annotations

import pytest

from mirofish.contracts.consensus import SwarmConsensusOutput
from mirofish.contracts.decision import DecisionOutput, ExplanationOutput
from mirofish.contracts.features import FeatureEngineeringOutput
from mirofish.contracts.market import MarketDataOutput
from mirofish.contracts.regime import MarketRegimeOutput
from mirofish.contracts.risk import RiskAssessmentOutput
from mirofish.contracts.scenario import ScenarioOutput
from mirofish.core.orchestrator import Orchestrator


@pytest.fixture(scope="module")
def result(request):
    from datetime import date

    from mirofish.core.config import get_config

    config = get_config()
    orchestrator = Orchestrator(config)
    return orchestrator.run_sync(as_of=date(2024, 6, 28), offline=True)


class TestPipelineCompletes:
    def test_all_twenty_one_agents_produced_output(self, result):
        assert len(result.succeeded) == 21, (
            f"failed={result.failed}; skipped={result.skipped}"
        )

    def test_nothing_failed(self, result):
        assert not result.failed, f"failed agents: {result.failed}"

    def test_nothing_skipped(self, result):
        assert not result.skipped, f"skipped agents: {result.skipped}"

    def test_telemetry_recorded_for_every_agent(self, result):
        assert len(result.telemetry) == 21

    def test_no_llm_calls_in_offline_mode(self, result):
        assert result.llm_calls == 0
        assert result.llm_cost_usd == 0.0


class TestDataFlow:
    def test_market_data_has_series(self, result):
        market = result.require("market_data", MarketDataOutput)
        assert market.series
        assert market.quality.value == "SYNTHETIC"

    def test_features_are_populated(self, result):
        features = result.require("feature_engineering", FeatureEngineeringOutput)
        assert features.feature_coverage > 0.3
        assert features.narrative_summary

    def test_narrative_warns_about_synthetic_data(self, result):
        features = result.require("feature_engineering", FeatureEngineeringOutput)
        assert "SYNTHETIC" in features.narrative_summary

    def test_regime_is_classified(self, result):
        regime = result.require("market_regime", MarketRegimeOutput)
        assert regime.regime is not None
        assert 0.0 <= regime.confidence <= 1.0
        assert regime.rule_based_regime is not None

    def test_risk_produces_var(self, result):
        risk = result.require("risk_assessment", RiskAssessmentOutput)
        assert risk.var
        assert risk.risk_level in {"LOW", "MODERATE", "HIGH", "SEVERE"}
        assert 0 < risk.position_sizing_multiplier <= 2.0


class TestSwarm:
    def test_all_four_experts_contributed(self, result):
        from mirofish.agents.layer4_experts import EXPERT_NAMES

        for name in EXPERT_NAMES:
            assert result.has(name), f"expert {name} produced no opinion"

    def test_scenario_probabilities_sum_to_one(self, result):
        scenario = result.require("mirofish_scenario", ScenarioOutput)
        assert scenario.scenarios
        total = sum(s.probability for s in scenario.scenarios)
        assert total == pytest.approx(1.0, abs=1e-6)

    def test_scenario_dispersion_computed(self, result):
        scenario = result.require("mirofish_scenario", ScenarioOutput)
        assert scenario.scenario_dispersion is not None
        assert scenario.scenario_dispersion >= 0

    def test_consensus_has_votes(self, result):
        consensus = result.require("swarm_consensus", SwarmConsensusOutput)
        assert len(consensus.votes) >= 3
        assert -1.0 <= consensus.numeric_score <= 1.0

    def test_consensus_reports_disagreement(self, result):
        consensus = result.require("swarm_consensus", SwarmConsensusOutput)
        assert consensus.disagreement is not None
        assert 0.0 <= consensus.disagreement.entropy <= 1.0


class TestConfidenceDiscipline:
    """The guarantees that stop the system overstating what it knows."""

    def test_confidence_is_flagged_uncalibrated(self, result):
        consensus = result.require("swarm_consensus", SwarmConsensusOutput)
        assert consensus.is_calibrated is False
        assert consensus.calibrated_confidence is None

    def test_actionable_confidence_falls_back_to_raw(self, result):
        consensus = result.require("swarm_consensus", SwarmConsensusOutput)
        assert consensus.actionable_confidence == consensus.raw_confidence

    def test_synthetic_data_caps_confidence(self, result):
        consensus = result.require("swarm_consensus", SwarmConsensusOutput)
        assert consensus.raw_confidence <= 0.65

    def test_decision_confidence_never_exceeds_consensus(self, result):
        consensus = result.require("swarm_consensus", SwarmConsensusOutput)
        decision = result.require("decision_intelligence", DecisionOutput)
        assert decision.conviction <= consensus.actionable_confidence + 1e-9


class TestExplainability:
    def test_explanation_produced(self, result):
        explanation = result.require("explanation", ExplanationOutput)
        assert explanation.headline
        assert explanation.executive_summary

    def test_evidence_chain_is_populated(self, result):
        explanation = result.require("explanation", ExplanationOutput)
        assert len(explanation.full_evidence_chain) >= 10

    def test_evidence_traces_to_real_agents(self, result):
        explanation = result.require("explanation", ExplanationOutput)
        known = set(result.succeeded)
        for e in explanation.full_evidence_chain:
            assert e.source_agent in known, f"orphan evidence from {e.source_agent}"

    def test_offline_caveat_is_mandatory(self, result):
        explanation = result.require("explanation", ExplanationOutput)
        joined = " ".join(explanation.caveats).upper()
        assert "OFFLINE" in joined or "SYNTHETIC" in joined

    def test_uncalibrated_caveat_is_mandatory(self, result):
        explanation = result.require("explanation", ExplanationOutput)
        joined = " ".join(explanation.caveats).lower()
        assert "uncalibrated" in joined

    def test_disclaimer_present(self, result):
        explanation = result.require("explanation", ExplanationOutput)
        assert explanation.disclaimer


class TestReporting:
    def test_html_report_renders(self, result):
        from mirofish.reporting import render_html

        html = render_html(result)
        assert "<!DOCTYPE html>" in html
        assert "MiroFish" in html
        assert "SYNTHETIC" in html.upper()

    def test_text_summary_renders(self, result):
        from mirofish.reporting import render_text_summary

        text = render_text_summary(result)
        assert "MiroFish" in text

    def test_run_artifact_serialises(self, result):
        import json

        payload = json.dumps(result.to_dict(), default=str)
        assert len(payload) > 1000


class TestPartialRun:
    def test_single_agent_pulls_its_dependencies(self):
        from datetime import date

        from mirofish.core.config import get_config

        ctx = Orchestrator(get_config()).run_sync(
            as_of=date(2024, 6, 28), offline=True, only=["technical_analysis"]
        )
        assert ctx.has("technical_analysis")
        assert ctx.has("market_data")          # dependency pulled in automatically
        assert not ctx.has("swarm_consensus")  # downstream not run


class TestDecisionIsDescriptive:
    def test_no_prescriptive_fields_or_wording(self, result):
        import re

        decision = result.require("decision_intelligence", DecisionOutput)
        dumped = decision.model_dump(mode="json")
        for gone in ("exposure_recommendation", "suggested_exposure_pct", "key_actions",
                     "position_sizing_multiplier", "overweight", "underweight"):
            assert gone not in dumped
        assert "sector_views" in dumped and "watch_items" in dumped
        text = str(dumped).lower()
        assert not re.search(r"overweight|underweight|position[- ]siz|exposure", text)

    def test_explanation_carries_descriptive_disclaimer(self, result):
        explanation = result.require("explanation", ExplanationOutput)
        assert "not investment advice" in explanation.disclaimer.lower()
        assert "momentum" in explanation.disclaimer.lower()
