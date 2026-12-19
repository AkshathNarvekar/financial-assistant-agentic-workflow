"""[18] Explanation Agent - the audit trail.

Explains every recommendation with supporting evidence and confidence.

The critical design choice: this agent does not invent evidence. It reads the
`Evidence` objects that the other seventeen agents attached to their outputs and
assembles them into a chain. Its LLM call is given that chain and asked to
*narrate* it, not to add facts. If the narration cites something not in the
chain, that is a bug worth catching - which is exactly why the chain is
serialised into the run artifact alongside the prose.

A claim nobody can audit is not analysis, it's an assertion. The output is
descriptive: a code-appended disclaimer states that it is not advice and that its
directional reads have not been shown to beat a naive momentum baseline.
"""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import DataQuality, Evidence, Lean
from mirofish.contracts.consensus import SwarmConsensusOutput
from mirofish.contracts.decision import (
    DECISION_DISCLAIMER,
    DecisionOutput,
    ExplanationDraft,
    ExplanationOutput,
    ExplanationSection,
    find_forbidden_language,
)
from mirofish.contracts.regime import MarketRegimeOutput
from mirofish.contracts.risk import RiskAssessmentOutput
from mirofish.contracts.scenario import ScenarioOutput
from mirofish.core.context import RunContext
from mirofish.core.reasoning_agent import ReasoningAgent
from mirofish.core.registry import register


@register
class ExplanationAgent(ReasoningAgent):
    name: ClassVar[str] = "explanation"
    agent_id: ClassVar[int] = 18
    layer: ClassVar[int] = 5
    description: ClassVar[str] = "Explains recommendations with evidence and confidence"
    output_model: ClassVar[type] = ExplanationOutput
    prompt_template: ClassVar[str] = "explanation"
    response_schema: ClassVar[type] = ExplanationDraft

    async def run(self, ctx: RunContext) -> ExplanationOutput:
        decision = ctx.require("decision_intelligence", DecisionOutput, self.name)
        consensus = ctx.optional("swarm_consensus", SwarmConsensusOutput)
        scenario = ctx.optional("mirofish_scenario", ScenarioOutput)
        regime = ctx.optional("market_regime", MarketRegimeOutput)
        risk = ctx.optional("risk_assessment", RiskAssessmentOutput)

        chain = self._evidence_chain(ctx)

        if not self.use_llm(ctx):
            out = self._structured(ctx, decision, consensus, scenario, regime, risk, chain)
            reason = "offline mode" if ctx.offline else (
                "LLM budget exhausted" if ctx.budget_exhausted else "no API key"
            )
            return self._mark_synthetic(out, reason)

        max_items = int(self.params.get("max_evidence_items", 12))
        draft = await self.think(
            ctx,
            schema=ExplanationDraft,
            prompt_vars={
                "as_of": ctx.as_of.isoformat(),
                "acted": decision.acted,
                "stand_aside_reason": decision.stand_aside_reason or "",
                "stance": decision.market_stance.value,
                "conviction": f"{decision.conviction:.0%}",
                "confidence_used": f"{decision.confidence_used:.0%}",
                "confidence_source": decision.confidence_source,
                "is_calibrated": consensus.is_calibrated if consensus else False,
                "stronger": _view_dicts(decision, Lean.STRONGER),
                "weaker": _view_dicts(decision, Lean.WEAKER),
                "watch_items": decision.watch_items,
                "change_my_mind": decision.what_would_change_my_mind,
                "regime": regime.regime.value if regime else "UNKNOWN",
                "regime_reasoning": regime.reasoning if regime else "",
                "risk_level": risk.risk_level if risk else "UNKNOWN",
                "top_risks": risk.top_risks if risk else [],
                "synthesis": consensus.synthesis if consensus else "",
                "disagreements": consensus.disagreements if consensus else [],
                "scenarios": [
                    {
                        "name": s.name,
                        "probability": f"{s.probability:.0%}",
                        "move": f"{s.expected_move_pct:+.1f}%",
                        "narrative": s.narrative,
                    }
                    for s in (scenario.scenarios if scenario else [])
                ],
                "evidence": [
                    {
                        "agent": e.source_agent,
                        "claim": e.claim,
                        "value": str(e.value) if e.value is not None else "",
                        "provenance": e.provenance.value,
                    }
                    for e in chain[:max_items]
                ],
                "agents_contributing": sorted(ctx.succeeded),
                "failed_agents": sorted(ctx.failed),
                "data_quality_flags": self._quality_flags(ctx),
            },
        )

        out = ExplanationOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            headline=draft.headline,
            executive_summary=draft.executive_summary,
            sections=draft.sections,
            confidence_statement=draft.confidence_statement,
            caveats=draft.caveats,
            full_evidence_chain=chain,
            agents_contributing=sorted(ctx.succeeded),
            disclaimer=_full_disclaimer(self.config.disclaimer),
            quality=decision.quality,
        )
        self._append_mandatory_caveats(out, ctx, consensus)
        self._flag_prescriptive_language(out)
        return out

    def offline_fallback(self, ctx: RunContext) -> ExplanationOutput:
        decision = ctx.optional("decision_intelligence", DecisionOutput)
        if decision is None:
            return ExplanationOutput(
                agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
                headline="No decision was produced",
                executive_summary="The decision layer did not run successfully.",
                quality=DataQuality.MISSING,
                disclaimer=_full_disclaimer(self.config.disclaimer),
            )
        return self._structured(
            ctx, decision,
            ctx.optional("swarm_consensus", SwarmConsensusOutput),
            ctx.optional("mirofish_scenario", ScenarioOutput),
            ctx.optional("market_regime", MarketRegimeOutput),
            ctx.optional("risk_assessment", RiskAssessmentOutput),
            self._evidence_chain(ctx),
        )

    def degraded_output(self, ctx: RunContext, reason: str) -> ExplanationOutput:
        out = self.offline_fallback(ctx)
        return self._mark_synthetic(out, reason)

    # -- evidence ------------------------------------------------------------
    def _evidence_chain(self, ctx: RunContext) -> list[Evidence]:
        """Every piece of evidence, ordered by the layer that produced it."""
        from mirofish.core.registry import catalog

        order = {row["name"]: row["id"] for row in catalog()}
        chain = ctx.collect_evidence()
        return sorted(chain, key=lambda e: (order.get(e.source_agent, 99), e.claim))

    def _quality_flags(self, ctx: RunContext) -> list[str]:
        flags: list[str] = []
        for name, output in ctx.outputs.items():
            if output.quality in {DataQuality.SYNTHETIC, DataQuality.MISSING}:
                flags.append(f"{name}: {output.quality.value}")
        return flags

    # -- deterministic path --------------------------------------------------
    def _structured(
        self,
        ctx: RunContext,
        decision: DecisionOutput,
        consensus: SwarmConsensusOutput | None,
        scenario: ScenarioOutput | None,
        regime: MarketRegimeOutput | None,
        risk: RiskAssessmentOutput | None,
        chain: list[Evidence],
    ) -> ExplanationOutput:
        """Assemble the explanation directly from the evidence chain, no LLM."""
        if decision.acted:
            headline = (
                f"{decision.market_stance.value.replace('_', ' ').title()} stance at "
                f"{decision.conviction:.0%} conviction"
            )
            stronger = [v.sector for v in decision.sector_views if v.lean == Lean.STRONGER]
            if stronger:
                headline += f" - {', '.join(stronger)} showing stronger relative strength"
        else:
            headline = "No directional view stated - confidence below the threshold"

        summary_parts = [
            f"As of {ctx.as_of}, the swarm's consensus is "
            f"{consensus.direction.value if consensus else 'UNKNOWN'} at "
            f"{decision.confidence_used:.0%} {decision.confidence_source} confidence.",
        ]
        if regime:
            summary_parts.append(
                f"The market is classified as {regime.regime.value} "
                f"({regime.confidence:.0%} confidence)."
            )
        if risk:
            summary_parts.append(f"Risk is assessed as {risk.risk_level}.")
        if not decision.acted:
            summary_parts.append(decision.stand_aside_reason or "")

        sections: list[ExplanationSection] = []

        by_agent: dict[str, list[Evidence]] = {}
        for e in chain:
            by_agent.setdefault(e.source_agent, []).append(e)

        for title, agents in (
            ("What the data shows", ["market_data", "technical_analysis", "market_breadth", "sector_rotation"]),
            ("Macro and news context", ["macro_data", "corporate_events", "news_sentiment"]),
            ("How the market is behaving", ["market_regime", "risk_assessment"]),
            ("What the specialists think", [
                "economist", "quant_trader", "fundamental_analyst",
                "institutional_behavior", "swarm_consensus",
            ]),
            ("What could happen next", ["mirofish_scenario"]),
            ("What the evidence describes", ["decision_intelligence"]),
        ):
            items = [e for a in agents for e in by_agent.get(a, [])]
            if not items:
                continue
            body = "\n".join(
                f"- {e.claim}" + (f": {e.value}" if e.value is not None else "")
                for e in items[:8]
            )
            sections.append(ExplanationSection(heading=title, body=body, evidence=items[:8]))

        confidence_statement = (
            f"Confidence of {decision.confidence_used:.0%} is "
            + (
                "calibrated against historical outcomes."
                if consensus and consensus.is_calibrated
                else "the swarm's RAW self-assessment. It has not been calibrated "
                     "against realised outcomes and should not be read as a probability."
            )
        )
        if consensus and consensus.disagreement:
            confidence_statement += (
                f" Swarm disagreement (normalised entropy) is "
                f"{consensus.disagreement.entropy:.2f}"
                + (" - the swarm is contested." if consensus.disagreement.is_contested else ".")
            )

        out = ExplanationOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            headline=headline,
            executive_summary=" ".join(p for p in summary_parts if p),
            sections=sections,
            confidence_statement=confidence_statement,
            caveats=[],
            full_evidence_chain=chain,
            agents_contributing=sorted(ctx.succeeded),
            disclaimer=_full_disclaimer(self.config.disclaimer),
            quality=decision.quality,
        )
        self._append_mandatory_caveats(out, ctx, consensus)
        return out

    @staticmethod
    def _flag_prescriptive_language(out: ExplanationOutput) -> None:
        """The narration was told not to instruct; if it did, say so loudly."""
        texts = [out.headline, out.executive_summary, out.confidence_statement]
        texts += [s.body for s in out.sections] + [c for c in out.caveats if c != DECISION_DISCLAIMER]
        hits = sorted({w for t in texts for w in find_forbidden_language(t)})
        if hits:
            out.add_warning(f"Narration contained prescriptive wording: {', '.join(hits)}")
            out.caveats.append(
                "Parts of this narration use prescriptive wording by mistake "
                f"({', '.join(hits)}). Read it as description only, not as an "
                "instruction."
            )

    def _append_mandatory_caveats(
        self,
        out: ExplanationOutput,
        ctx: RunContext,
        consensus: SwarmConsensusOutput | None,
    ) -> None:
        """Caveats the LLM is not permitted to omit."""
        mandatory: list[str] = []

        if consensus is not None and not consensus.is_calibrated:
            mandatory.append(
                "Confidence figures are uncalibrated. No mapping from stated confidence "
                "to realised accuracy has been fitted - run `mirofish backtest` first."
            )

        flags = self._quality_flags(ctx)
        if flags:
            mandatory.append(
                f"Degraded or synthetic data in this run: {', '.join(flags[:6])}."
            )

        if ctx.failed:
            mandatory.append(
                f"Agents that failed this run: {', '.join(sorted(ctx.failed))}. "
                f"Their inputs are absent from the analysis."
            )
        if ctx.skipped:
            mandatory.append(
                f"Agents skipped due to unmet dependencies: {', '.join(sorted(ctx.skipped))}."
            )
        if ctx.budget_exhausted:
            mandatory.append(
                "The LLM cost ceiling was reached mid-run; later reasoning agents fell "
                "back to rule-based logic."
            )
        if "market_data" in ctx.synthetic_agents:
            mandatory.append(
                "SYNTHETIC MARKET DATA: prices in this run were generated, not "
                "observed. This output demonstrates the pipeline and says nothing "
                "whatsoever about the real market."
            )
        elif ctx.offline:
            mandatory.append(
                "OFFLINE MODE: Vertex/OpenAI were not called for this run. Market "
                "data is real (local archive); only LLM-backed reasoning agents "
                "used their rule-based fallback."
            )

        # Always last, always present, never left to the model.
        out.disclaimer = _full_disclaimer(self.config.disclaimer)
        mandatory.append(DECISION_DISCLAIMER)

        existing = {c.lower()[:40] for c in out.caveats}
        for caveat in mandatory:
            if caveat.lower()[:40] not in existing:
                out.caveats.append(caveat)


def _full_disclaimer(config_disclaimer: str) -> str:
    """Configured disclaimer plus the mandatory descriptive-output statement."""
    base = " ".join((config_disclaimer or "").split())
    return f"{base} {DECISION_DISCLAIMER}".strip()


def _view_dicts(decision: DecisionOutput, lean: Lean) -> list[dict[str, str]]:
    return [
        {"sector": v.sector, "conviction": f"{v.conviction:.0%}", "why": v.rationale}
        for v in decision.sector_views
        if v.lean == lean
    ]
