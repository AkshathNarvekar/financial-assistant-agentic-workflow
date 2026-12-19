"""[17] Decision Intelligence Agent - a descriptive market read.

Example output: "consensus leans BULLISH; Banking and Capital Goods show
stronger relative strength than the market, IT weaker". It describes the
evidence. It does not tell anyone what to buy, sell, hold or how much.

Three guardrails sit between the swarm and the output, and none of them can be
talked around by the LLM:

  * **Stand-aside rule.** If actionable confidence is below
    `min_confidence_to_act`, the agent states no directional view and says why.
    `acted=False` with a stated reason is a valid, and often correct, output.
  * **Risk overlay.** Agent [10]'s multiplier scales conviction downward after
    the LLM has produced its view, so a bullish read in a severe-risk regime is
    still stated with lower conviction. It never scales conviction up.
  * **Uncalibrated caveat.** If no calibration model has been fitted, the output
    says conviction is a self-assessment, not a probability.

Language guard: any LLM-written text containing prescriptive wording (buy, sell,
overweight, exposure, ...) is stripped in code and a warning is attached.

Honest status: the stance is a description of the swarm's evidence. The
walk-forward backtest compares the deterministic path against a naive 12-month
momentum baseline; see `mirofish backtest`.
"""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import DataQuality, Direction, Evidence, Lean
from mirofish.contracts.consensus import SwarmConsensusOutput
from mirofish.contracts.decision import (
    DecisionGuidance,
    DecisionOutput,
    SectorView,
    find_forbidden_language,
)
from mirofish.contracts.market import SectorRotationOutput
from mirofish.contracts.regime import MarketRegimeOutput
from mirofish.contracts.risk import RiskAssessmentOutput
from mirofish.contracts.scenario import ScenarioOutput
from mirofish.core.context import RunContext
from mirofish.core.reasoning_agent import ReasoningAgent
from mirofish.core.registry import register

_REDACTED = "(text omitted: contained prescriptive wording)"


@register
class DecisionIntelligenceAgent(ReasoningAgent):
    name: ClassVar[str] = "decision_intelligence"
    agent_id: ClassVar[int] = 17
    layer: ClassVar[int] = 5
    description: ClassVar[str] = "States a descriptive market read with sector leans"
    output_model: ClassVar[type] = DecisionOutput
    prompt_template: ClassVar[str] = "decision"
    response_schema: ClassVar[type] = DecisionGuidance

    # -- config helpers ------------------------------------------------------
    def _max_stronger(self) -> int:
        return int(self.params.get(
            "max_stronger_sectors", self.params.get("max_overweight_sectors", 3)))

    def _max_weaker(self) -> int:
        return int(self.params.get(
            "max_weaker_sectors", self.params.get("max_underweight_sectors", 3)))

    async def run(self, ctx: RunContext) -> DecisionOutput:
        consensus = ctx.require("swarm_consensus", SwarmConsensusOutput, self.name)
        risk = ctx.optional("risk_assessment", RiskAssessmentOutput)
        regime = ctx.optional("market_regime", MarketRegimeOutput)
        scenario = ctx.optional("mirofish_scenario", ScenarioOutput)
        rotation = ctx.optional("sector_rotation", SectorRotationOutput)

        confidence = consensus.actionable_confidence
        threshold = float(self.params.get("min_confidence_to_act", 0.55))

        # --- guardrail 1: stand aside --------------------------------------
        # A contested swarm is capped at exactly the threshold (0.55), which `<` alone would
        # let through; a contested swarm always stands aside.
        contested = bool(consensus.disagreement and consensus.disagreement.is_contested)
        if confidence < threshold or contested:
            return self._stand_aside(ctx, consensus, risk, confidence, threshold)

        if not self.use_llm(ctx):
            out = self._from_rules(ctx, consensus, risk, rotation, confidence)
            reason = "offline mode" if ctx.offline else (
                "LLM budget exhausted" if ctx.budget_exhausted else "no API key"
            )
            return self._mark_synthetic(out, reason)

        guidance = await self.think(
            ctx,
            schema=DecisionGuidance,
            prompt_vars={
                "as_of": ctx.as_of.isoformat(),
                "consensus_direction": consensus.direction.value,
                "confidence": f"{confidence:.0%}",
                "confidence_kind": "calibrated" if consensus.is_calibrated else "RAW (uncalibrated)",
                "numeric_score": f"{consensus.numeric_score:+.3f}",
                "synthesis": consensus.synthesis,
                "agreements": consensus.agreements,
                "disagreements": consensus.disagreements,
                "is_contested": consensus.disagreement.is_contested if consensus.disagreement else False,
                "sector_consensus": {k: v.value for k, v in consensus.sector_consensus.items()},
                "regime": regime.regime.value if regime else "UNKNOWN",
                "risk_level": risk.risk_level if risk else "UNKNOWN",
                "top_risks": risk.top_risks if risk else [],
                "sector_leaders": rotation.leaders if rotation else [],
                "sector_laggards": rotation.laggards if rotation else [],
                "scenarios": [
                    {
                        "name": s.name,
                        "probability": f"{s.probability:.0%}",
                        "direction": s.market_direction.value,
                        "move": f"{s.expected_move_pct:+.1f}%",
                        "winners": s.winning_sectors,
                        "losers": s.losing_sectors,
                    }
                    for s in (scenario.scenarios if scenario else [])
                ],
                "sectors": sorted(self.config.sectors),
                "max_stronger": self._max_stronger(),
                "max_weaker": self._max_weaker(),
            },
        )

        out = DecisionOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            market_stance=guidance.market_stance,
            conviction=min(guidance.conviction, confidence),
            confidence_used=confidence,
            confidence_source="calibrated" if consensus.is_calibrated else "raw",
            acted=True,
            watch_items=guidance.watch_items,
            what_would_change_my_mind=guidance.what_would_change_my_mind,
            time_horizon_days=guidance.time_horizon_days,
            quality=consensus.quality,
        )
        self._set_sector_views(out, guidance.sector_views)
        self._scrub_language(out)
        self._apply_risk_overlay(out, risk, consensus)
        self._evidence(out, consensus)
        return out

    def offline_fallback(self, ctx: RunContext) -> DecisionOutput:
        consensus = ctx.optional("swarm_consensus", SwarmConsensusOutput)
        if consensus is None:
            return DecisionOutput(
                agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
                market_stance=Direction.NEUTRAL, conviction=0.0,
                confidence_used=0.0, acted=False,
                stand_aside_reason="No consensus available.",
                quality=DataQuality.MISSING,
            )
        return self._from_rules(
            ctx, consensus,
            ctx.optional("risk_assessment", RiskAssessmentOutput),
            ctx.optional("sector_rotation", SectorRotationOutput),
            consensus.actionable_confidence,
        )

    def degraded_output(self, ctx: RunContext, reason: str) -> DecisionOutput:
        out = self.offline_fallback(ctx)
        return self._mark_synthetic(out, reason)

    # -- guardrails ----------------------------------------------------------
    def _stand_aside(
        self,
        ctx: RunContext,
        consensus: SwarmConsensusOutput,
        risk: RiskAssessmentOutput | None,
        confidence: float,
        threshold: float,
    ) -> DecisionOutput:
        if confidence < threshold:
            reason = (
                f"Actionable confidence {confidence:.0%} is below the {threshold:.0%} "
                f"threshold required to state a directional view."
            )
        else:
            reason = (
                f"Confidence is {confidence:.0%}, but a contested swarm never states a "
                f"directional view (its confidence is capped at the {threshold:.0%} threshold)."
            )
        if consensus.disagreement and consensus.disagreement.is_contested:
            reason += f" The swarm is contested: {consensus.disagreement.dissent_summary}"
        if not consensus.is_calibrated:
            reason += (
                " Confidence is also uncalibrated, so it should be read as a "
                "self-assessment rather than a probability."
            )

        out = DecisionOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            market_stance=Direction.NEUTRAL,
            conviction=round(confidence, 4),
            confidence_used=round(confidence, 4),
            confidence_source="calibrated" if consensus.is_calibrated else "raw",
            acted=False,
            stand_aside_reason=reason,
            watch_items=self._watch_items(consensus, risk, ctx.optional("market_regime", MarketRegimeOutput)),
            what_would_change_my_mind=[
                "Swarm entropy falling below 0.5 (participants converging)",
                "A calibration model being fitted so confidence becomes interpretable",
            ],
            quality=consensus.quality,
        )
        out.evidence.append(
            Evidence(
                source_agent=self.name, claim="Decision: NO VIEW STATED (stand aside)",
                value=reason[:200], as_of=ctx.as_of, provenance=out.quality,
            )
        )
        return out

    def _apply_risk_overlay(
        self,
        out: DecisionOutput,
        risk: RiskAssessmentOutput | None,
        consensus: SwarmConsensusOutput,
    ) -> None:
        """Confidence haircut, applied in code after the LLM has spoken."""
        notes: list[str] = []
        multiplier = min(1.0, risk.position_sizing_multiplier) if risk else 1.0
        if risk is not None and multiplier < 1.0:
            before = out.conviction
            out.conviction = round(before * multiplier, 4)
            notes.append(
                f"Conviction reduced from {before:.0%} to {out.conviction:.0%} "
                f"because the risk level is {risk.risk_level}."
            )
        elif risk is not None:
            notes.append(f"Risk level is {risk.risk_level}; no conviction haircut applied.")
        else:
            notes.append("No risk assessment was available; no risk haircut applied.")

        if not consensus.is_calibrated:
            notes.append(
                "Confidence is uncalibrated: read conviction as a rough ordering "
                "of the swarm's own certainty, not as a probability."
            )
        out.risk_overlay_note = " ".join(notes)
        out.risk_overlay_applied = risk is not None

    def _set_sector_views(self, out: DecisionOutput, views: list[SectorView]) -> None:
        max_s, max_w = self._max_stronger(), self._max_weaker()
        stronger = sorted((v for v in views if v.lean == Lean.STRONGER),
                          key=lambda v: v.conviction, reverse=True)
        weaker = sorted((v for v in views if v.lean == Lean.WEAKER),
                        key=lambda v: v.conviction, reverse=True)
        neutral = [v for v in views if v.lean == Lean.NEUTRAL]

        out.sector_views = stronger[:max_s] + weaker[:max_w] + neutral

        trimmed = max(0, len(stronger) - max_s) + max(0, len(weaker) - max_w)
        if trimmed > 0:
            out.add_warning(
                f"{trimmed} sector view(s) trimmed to respect the configured "
                f"display limits"
            )

    def _scrub_language(self, out: DecisionOutput) -> None:
        """Remove prescriptive wording the LLM was told not to use, but might."""
        removed = 0

        def clean(items: list[str]) -> list[str]:
            nonlocal removed
            kept = []
            for item in items:
                if find_forbidden_language(item):
                    removed += 1
                else:
                    kept.append(item)
            return kept

        out.watch_items = clean(out.watch_items)
        out.what_would_change_my_mind = clean(out.what_would_change_my_mind)
        for v in out.sector_views:
            if find_forbidden_language(v.rationale):
                v.rationale = _REDACTED
                removed += 1
        if removed:
            out.add_warning(
                f"{removed} text item(s) removed because they contained "
                f"prescriptive wording (buy/sell/exposure style language)"
            )

    # -- watch items ---------------------------------------------------------
    def _watch_items(
        self,
        consensus: SwarmConsensusOutput,
        risk: RiskAssessmentOutput | None,
        regime: MarketRegimeOutput | None,
    ) -> list[str]:
        items: list[str] = []
        if risk is not None:
            items.append(f"Risk level, currently {risk.risk_level}")
            items.extend(
                f"Risk flagged by the risk agent: {r}"
                for r in risk.top_risks[:2]
                if not find_forbidden_language(r)
            )
        if consensus.disagreement is not None:
            items.append(
                f"Swarm agreement (entropy {consensus.disagreement.entropy:.2f}"
                + ("; contested)" if consensus.disagreement.is_contested else ")")
            )
        if regime is not None:
            items.append(f"Market regime, currently {regime.regime.value}")
        if not consensus.is_calibrated:
            items.append("Calibration status: confidence remains a self-assessment")
        return items[:6]

    # -- rule-based path -----------------------------------------------------
    def _from_rules(
        self,
        ctx: RunContext,
        consensus: SwarmConsensusOutput,
        risk: RiskAssessmentOutput | None,
        rotation: SectorRotationOutput | None,
        confidence: float,
    ) -> DecisionOutput:
        stance = consensus.direction
        conviction = round(min(confidence, 0.6), 4)
        out = DecisionOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            market_stance=stance,
            conviction=conviction,
            confidence_used=round(confidence, 4),
            confidence_source="calibrated" if consensus.is_calibrated else "raw",
            acted=True,
            watch_items=self._watch_items(consensus, risk, ctx.optional("market_regime", MarketRegimeOutput)),
            what_would_change_my_mind=[
                "A shift in the deterministic weighted vote across zero",
                "Risk level moving to HIGH or SEVERE",
            ],
            time_horizon_days=21,
            quality=DataQuality.SYNTHETIC,
        )

        views: list[SectorView] = []
        if rotation:
            for sector in rotation.leaders[: self._max_stronger()]:
                views.append(self._rotation_view(
                    rotation, sector, Lean.STRONGER, conviction,
                    "Among the strongest sectors on relative strength"))
            for sector in rotation.laggards[: self._max_weaker()]:
                views.append(self._rotation_view(
                    rotation, sector, Lean.WEAKER, conviction,
                    "Among the weakest sectors on relative strength"))

        # Consensus sector views add to rotation where the swarm expressed one.
        for sector, direction in consensus.sector_consensus.items():
            if direction.score > 0.3 and not any(v.sector == sector for v in views):
                views.append(SectorView(
                    sector=sector, lean=Lean.STRONGER,
                    conviction=round(min(confidence, 0.55), 3),
                    rationale=f"Swarm sector consensus: {direction.value}",
                    supporting_agents=["swarm_consensus"],
                ))

        self._set_sector_views(out, views)
        self._apply_risk_overlay(out, risk, consensus)
        self._evidence(out, consensus)
        return out

    @staticmethod
    def _rotation_view(
        rotation: SectorRotationOutput, sector: str, lean: Lean,
        conviction: float, fallback: str,
    ) -> SectorView:
        strength = rotation.sectors.get(sector)
        rationale = (
            f"Ranked #{strength.rank} on composite relative strength "
            f"({strength.composite_rs:+.2f}pp vs market, {strength.momentum_state})"
            if strength and strength.composite_rs is not None
            else fallback
        )
        return SectorView(
            sector=sector, lean=lean, conviction=conviction, rationale=rationale,
            supporting_agents=["sector_rotation", "swarm_consensus"]
            if lean == Lean.STRONGER else ["sector_rotation"],
        )

    def _evidence(self, out: DecisionOutput, consensus: SwarmConsensusOutput) -> None:
        out.evidence.append(
            Evidence(
                source_agent=self.name, claim="Market stance (descriptive)",
                value=f"{out.market_stance.value} @ {out.conviction:.0%} conviction",
                as_of=out.as_of, provenance=out.quality,
            )
        )
        for v in out.sector_views:
            if v.lean == Lean.NEUTRAL:
                continue
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"Sector lean {v.lean.value} vs market: {v.sector}",
                    value=f"{v.conviction:.0%} conviction - {v.rationale[:120]}",
                    as_of=out.as_of, provenance=out.quality,
                )
            )
        if out.risk_overlay_note:
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim="Risk overlay",
                    value=out.risk_overlay_note[:200],
                    as_of=out.as_of, provenance=out.quality,
                )
            )
        if not consensus.is_calibrated:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim="Confidence basis",
                    value="UNCALIBRATED - raw swarm self-assessment, not a validated probability",
                    as_of=out.as_of, provenance=out.quality,
                )
            )
