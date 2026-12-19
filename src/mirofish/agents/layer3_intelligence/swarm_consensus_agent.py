"""[12] Swarm Consensus Agent - aggregates the swarm into one calibrated view.

The most scrutinised agent in the system, so its design is deliberately
defensive:

1. **The numeric vote is computed first, deterministically.** Every participant's
   Opinion becomes a WeightedVote (direction x conviction x configured weight).
   The weighted sum exists before any LLM is called and is reported alongside
   the LLM's synthesis. If the two disagree materially, that is visible.

2. **Disagreement is measured, not smoothed.** Shannon entropy over the
   direction votes plus the maximum pairwise gap. High entropy -> `is_contested`
   -> confidence is capped. A swarm that cannot agree should not report high
   confidence just because the aggregation produced a number.

3. **Raw confidence is never treated as a probability.** `raw_confidence` is
   what the swarm asserts. `calibrated_confidence` is that value mapped through
   a model fitted on realised outcomes (backtest/calibration.py). Until such a
   model exists, `is_calibrated` is False and Layer 5 is told to discount
   accordingly. See docs/validation.md.
"""

from __future__ import annotations

import math
from typing import ClassVar

from mirofish.contracts.base import DataQuality, Direction, Evidence, Opinion
from mirofish.contracts.consensus import (
    ConsensusJudgement,
    DisagreementReport,
    SwarmConsensusOutput,
    WeightedVote,
)
from mirofish.contracts.regime import MarketRegimeOutput
from mirofish.contracts.risk import RiskAssessmentOutput
from mirofish.contracts.scenario import ExpertOpinionOutput, ScenarioOutput
from mirofish.core.context import RunContext
from mirofish.core.reasoning_agent import ReasoningAgent
from mirofish.core.registry import register
from mirofish.agents.layer4_experts import EXPERT_NAMES


@register
class SwarmConsensusAgent(ReasoningAgent):
    name: ClassVar[str] = "swarm_consensus"
    agent_id: ClassVar[int] = 12
    layer: ClassVar[int] = 3
    description: ClassVar[str] = "Combines specialist opinions into a confidence-scored view"
    output_model: ClassVar[type] = SwarmConsensusOutput
    prompt_template: ClassVar[str] = "swarm_consensus"
    response_schema: ClassVar[type] = ConsensusJudgement

    async def run(self, ctx: RunContext) -> SwarmConsensusOutput:
        opinions = self._collect_opinions(ctx)
        min_experts = int(self.params.get("min_experts_required", 3))

        if len(opinions) < min_experts:
            out = self._empty(ctx)
            out.add_warning(
                f"only {len(opinions)} of {min_experts} required participants produced "
                f"an opinion; consensus is not meaningful"
            )
            out.quality = DataQuality.MISSING
            return out

        votes = self._votes(opinions)
        numeric_score = self._numeric_score(votes)
        disagreement = self._disagreement(opinions)

        regime = ctx.optional("market_regime", MarketRegimeOutput)
        scenario = ctx.optional("mirofish_scenario", ScenarioOutput)
        risk = ctx.optional("risk_assessment", RiskAssessmentOutput)

        if not self.use_llm(ctx):
            out = self._from_votes(ctx, votes, numeric_score, disagreement, opinions)
            reason = "offline mode" if ctx.offline else (
                "LLM budget exhausted" if ctx.budget_exhausted else "no API key"
            )
            return self._mark_synthetic(out, reason)

        judgement = await self.think(
            ctx,
            schema=ConsensusJudgement,
            prompt_vars={
                "as_of": ctx.as_of.isoformat(),
                "numeric_score": round(numeric_score, 4),
                "numeric_direction": Direction.from_score(numeric_score).value,
                "entropy": round(disagreement.entropy, 3),
                "is_contested": disagreement.is_contested,
                "dissenting": disagreement.dissenting_experts,
                "sectors": sorted(self.config.sectors),
                "regime": regime.regime.value if regime else "UNKNOWN",
                "risk_level": risk.risk_level if risk else "UNKNOWN",
                "scenario_dispersion": (
                    f"{scenario.scenario_dispersion:.2f}pp"
                    if scenario and scenario.scenario_dispersion is not None else "n/a"
                ),
                "expected_move": (
                    f"{scenario.expected_value_move_pct:+.2f}%"
                    if scenario and scenario.expected_value_move_pct is not None else "n/a"
                ),
                "opinions": [
                    {
                        "author": o.author,
                        "direction": o.direction.value,
                        "conviction": f"{o.conviction:.0%}",
                        "horizon_days": o.horizon_days,
                        "rationale": o.rationale[:900],
                        "key_drivers": o.key_drivers,
                        "risks": o.risks_to_view,
                        "sector_views": {k: v.value for k, v in o.sector_views.items()},
                    }
                    for o in opinions
                ],
            },
        )

        out = SwarmConsensusOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            direction=judgement.direction,
            raw_confidence=judgement.confidence,
            numeric_score=round(max(-1.0, min(1.0, numeric_score)), 4),
            votes=votes,
            disagreement=disagreement,
            synthesis=judgement.synthesis,
            agreements=judgement.agreements,
            disagreements=judgement.disagreements,
            sector_consensus=judgement.sector_consensus,
            confidence_rationale=judgement.confidence_rationale,
            participants=[o.author for o in opinions],
            quality=DataQuality.LIVE,
        )

        self._apply_confidence_caps(out, scenario, risk)
        self._apply_calibration(out)
        self._evidence(out)
        return out

    def offline_fallback(self, ctx: RunContext) -> SwarmConsensusOutput:
        opinions = self._collect_opinions(ctx)
        if not opinions:
            return self._empty(ctx)
        votes = self._votes(opinions)
        return self._from_votes(
            ctx, votes, self._numeric_score(votes), self._disagreement(opinions), opinions
        )

    def degraded_output(self, ctx: RunContext, reason: str) -> SwarmConsensusOutput:
        out = self.offline_fallback(ctx)
        return self._mark_synthetic(out, reason)

    # -- aggregation ---------------------------------------------------------
    def _collect_opinions(self, ctx: RunContext) -> list[Opinion]:
        """Experts plus the regime and scenario agents, cast as Opinions."""
        opinions: list[Opinion] = []

        for name in EXPERT_NAMES:
            out = ctx.optional(name, ExpertOpinionOutput)
            if out is not None:
                opinions.append(out.opinion)

        regime = ctx.optional("market_regime", MarketRegimeOutput)
        if regime is not None:
            opinions.append(
                Opinion(
                    author="market_regime",
                    direction=_regime_direction(regime.regime.value),
                    conviction=regime.confidence,
                    horizon_days=regime.expected_persistence_days,
                    rationale=regime.reasoning[:1800] or "Regime classification",
                    key_drivers=regime.supporting_signals[:6],
                    risks_to_view=regime.contradicting_signals[:5],
                )
            )

        scenario = ctx.optional("mirofish_scenario", ScenarioOutput)
        if scenario is not None and scenario.expected_value_move_pct is not None:
            move = scenario.expected_value_move_pct
            dispersion = scenario.scenario_dispersion or 1.0
            # Conviction falls as the scenario spread widens.
            conviction = max(0.1, min(0.9, abs(move) / max(dispersion, 0.1) * 0.5))
            opinions.append(
                Opinion(
                    author="mirofish_scenario",
                    direction=Direction.from_score(max(-1.0, min(1.0, move / 5.0))),
                    conviction=round(conviction, 3),
                    horizon_days=21,
                    rationale=(
                        f"Probability-weighted expected move {move:+.2f}% with "
                        f"dispersion {dispersion:.2f}pp. Base case: {scenario.base_case}."
                    ),
                    key_drivers=[s.name for s in scenario.scenarios[:4]],
                    risks_to_view=[scenario.key_uncertainty[:200]] if scenario.key_uncertainty else [],
                )
            )
        return opinions

    def _votes(self, opinions: list[Opinion]) -> list[WeightedVote]:
        weights = dict(self.params.get("expert_weights", {}))
        votes: list[WeightedVote] = []
        for o in opinions:
            weight = float(weights.get(o.author, 1.0))
            votes.append(
                WeightedVote(
                    author=o.author,
                    direction=o.direction,
                    conviction=o.conviction,
                    weight=weight,
                    contribution=round(o.direction.score * o.conviction * weight, 4),
                )
            )
        return votes

    @staticmethod
    def _numeric_score(votes: list[WeightedVote]) -> float:
        total_weight = sum(v.weight for v in votes)
        if total_weight == 0:
            return 0.0
        return sum(v.contribution for v in votes) / total_weight

    @staticmethod
    def _disagreement(opinions: list[Opinion]) -> DisagreementReport:
        """Shannon entropy over direction votes, normalised to [0, 1]."""
        counts: dict[str, int] = {}
        for o in opinions:
            counts[o.direction.value] = counts.get(o.direction.value, 0) + 1

        n = len(opinions)
        entropy = -sum((c / n) * math.log(c / n, 2) for c in counts.values() if c)
        max_entropy = math.log(min(len(Direction), n), 2) if n > 1 else 1.0
        normalised = entropy / max_entropy if max_entropy else 0.0

        scores = [o.direction.score for o in opinions]
        max_gap = (max(scores) - min(scores)) if scores else 0.0

        mean_score = sum(scores) / len(scores) if scores else 0.0
        dissenters = [
            o.author for o in opinions
            if (o.direction.score - mean_score) * (mean_score if mean_score else 1) < 0
            and abs(o.direction.score - mean_score) > 0.5
        ]

        contested = normalised > 0.75 or max_gap >= 1.5
        summary = ""
        if dissenters:
            summary = (
                f"{', '.join(dissenters)} dissent from the majority view "
                f"(max pairwise gap {max_gap:.2f})."
            )
        elif contested:
            summary = f"Views are widely dispersed (normalised entropy {normalised:.2f})."

        return DisagreementReport(
            entropy=round(normalised, 4),
            max_pairwise_gap=round(max_gap, 3),
            dissenting_experts=dissenters,
            dissent_summary=summary,
            is_contested=contested,
        )

    # -- confidence handling -------------------------------------------------
    def _apply_confidence_caps(
        self,
        out: SwarmConsensusOutput,
        scenario: ScenarioOutput | None,
        risk: RiskAssessmentOutput | None,
    ) -> None:
        """Hard caps that no LLM output is allowed to bypass."""
        capped = out.raw_confidence
        reasons: list[str] = []

        if out.disagreement and out.disagreement.is_contested:
            capped = min(capped, 0.55)
            reasons.append("swarm is contested (high entropy)")

        if scenario and scenario.scenario_dispersion is not None and scenario.scenario_dispersion > 4.0:
            capped = min(capped, 0.6)
            reasons.append(f"wide scenario dispersion ({scenario.scenario_dispersion:.1f}pp)")

        if risk and risk.risk_level in {"HIGH", "SEVERE"}:
            capped = min(capped, 0.65)
            reasons.append(f"{risk.risk_level} risk regime")

        if out.quality == DataQuality.SYNTHETIC:
            capped = min(capped, 0.4)
            reasons.append("synthetic or fallback data")

        # Numeric vote and LLM judgement pointing opposite ways is a red flag.
        if out.numeric_score * out.direction.score < -0.1:
            capped = min(capped, 0.45)
            reasons.append(
                f"LLM synthesis ({out.direction.value}) contradicts the deterministic "
                f"weighted vote ({out.numeric_score:+.2f})"
            )

        if capped < out.raw_confidence:
            out.add_warning(
                f"confidence capped {out.raw_confidence:.2f} -> {capped:.2f}: "
                + "; ".join(reasons)
            )
            out.raw_confidence = round(capped, 4)

    def _apply_calibration(self, out: SwarmConsensusOutput) -> None:
        """Map raw confidence through a fitted calibration model, if one exists."""
        try:
            from mirofish.backtest.calibration import load_calibrator

            calibrator = load_calibrator(self.config)
        except Exception:  # noqa: BLE001
            calibrator = None

        if calibrator is None:
            out.is_calibrated = False
            out.calibrated_confidence = None
            out.add_warning(
                "No calibration model fitted yet - confidence is the swarm's raw "
                "self-assessment, not a validated probability. Run "
                "`mirofish backtest` to fit one."
            )
            return

        out.calibrated_confidence = round(calibrator.transform(out.raw_confidence), 4)
        out.calibration_model = calibrator.name
        out.is_calibrated = True

    # -- outputs -------------------------------------------------------------
    def _from_votes(
        self,
        ctx: RunContext,
        votes: list[WeightedVote],
        numeric_score: float,
        disagreement: DisagreementReport,
        opinions: list[Opinion],
    ) -> SwarmConsensusOutput:
        direction = Direction.from_score(numeric_score)
        agreeing = [v for v in votes if v.direction.score * numeric_score > 0]
        agreement_ratio = len(agreeing) / len(votes) if votes else 0.0
        confidence = min(0.65, 0.3 + agreement_ratio * 0.35 * (1.0 - disagreement.entropy))

        out = SwarmConsensusOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            direction=direction,
            raw_confidence=round(confidence, 4),
            numeric_score=round(max(-1.0, min(1.0, numeric_score)), 4),
            votes=votes,
            disagreement=disagreement,
            synthesis=(
                f"[deterministic aggregation] Weighted vote across {len(votes)} "
                f"participants gives {numeric_score:+.3f} -> {direction.value}. "
                f"{agreement_ratio:.0%} of participants align with this direction. "
                + (disagreement.dissent_summary or "")
            ),
            agreements=[f"{v.author}: {v.direction.value}" for v in agreeing[:6]],
            disagreements=[
                f"{v.author}: {v.direction.value}" for v in votes if v not in agreeing
            ][:6],
            sector_consensus=self._sector_consensus(opinions),
            confidence_rationale=(
                "Rule-based: agreement ratio scaled by (1 - normalised entropy), "
                "capped at 0.65 because no qualitative synthesis was performed."
            ),
            participants=[v.author for v in votes],
            quality=DataQuality.SYNTHETIC,
        )
        self._apply_calibration(out)
        self._evidence(out)
        return out

    @staticmethod
    def _sector_consensus(opinions: list[Opinion]) -> dict[str, Direction]:
        buckets: dict[str, list[float]] = {}
        for o in opinions:
            for sector, direction in o.sector_views.items():
                buckets.setdefault(sector.upper(), []).append(direction.score * o.conviction)
        return {
            sector: Direction.from_score(sum(v) / len(v))
            for sector, v in sorted(buckets.items())
            if v
        }

    def _empty(self, ctx: RunContext) -> SwarmConsensusOutput:
        return SwarmConsensusOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            direction=Direction.NEUTRAL, raw_confidence=0.0,
            numeric_score=0.0, quality=DataQuality.MISSING,
            synthesis="No participant opinions were available.",
        )

    def _evidence(self, out: SwarmConsensusOutput) -> None:
        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim=f"Swarm consensus across {len(out.participants)} participants",
                value=f"{out.direction.value} @ {out.actionable_confidence:.0%} "
                      f"({'calibrated' if out.is_calibrated else 'RAW, uncalibrated'})",
                as_of=out.as_of, provenance=out.quality,
            )
        )
        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim="Deterministic weighted vote (computed before any LLM call)",
                value=f"{out.numeric_score:+.3f}",
                as_of=out.as_of, provenance=out.quality,
            )
        )
        if out.disagreement:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim="Swarm disagreement (normalised entropy)",
                    value=f"{out.disagreement.entropy:.2f}"
                          + (" - CONTESTED" if out.disagreement.is_contested else ""),
                    as_of=out.as_of, provenance=out.quality,
                )
            )
        for vote in sorted(out.votes, key=lambda v: abs(v.contribution), reverse=True)[:4]:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"{vote.author} vote (weight {vote.weight:.1f})",
                    value=f"{vote.direction.value} @ {vote.conviction:.0%} "
                          f"-> {vote.contribution:+.3f}",
                    as_of=out.as_of, provenance=out.quality,
                )
            )


def _regime_direction(regime: str) -> Direction:
    return {
        "BULL_TRENDING": Direction.STRONG_BULLISH,
        "RECOVERY": Direction.BULLISH,
        "SIDEWAYS": Direction.NEUTRAL,
        "HIGH_VOLATILITY": Direction.NEUTRAL,
        "DISTRIBUTION": Direction.BEARISH,
        "BEAR_TRENDING": Direction.STRONG_BEARISH,
    }.get(regime, Direction.NEUTRAL)
