"""Shared machinery for the Layer 4 expert swarm.

All four experts read the same feature digest and emit the same contract
(:class:`Opinion`). Only three things differ: the persona prompt, which extra
context they are handed, and their rule-based fallback heuristic.

That uniformity is the point. The Swarm Consensus Agent aggregates Opinions
without knowing anything about personas, so adding a fifth expert later means
writing one subclass and one line of YAML - no changes to consensus, decision,
or explanation.

Diversity between experts is engineered, not hoped for: each is given a
different slice of the evidence and a different objective, so their errors are
less correlated. Four LLM calls that all see the same input and agree are not
four opinions - they are one opinion counted four times.
"""

from __future__ import annotations

import abc
from typing import Any, ClassVar

from pydantic import Field

from mirofish.contracts.base import (
    DataQuality,
    Direction,
    Evidence,
    Opinion,
    StrictModel,
)
from mirofish.contracts.features import FeatureEngineeringOutput
from mirofish.contracts.scenario import ExpertOpinionOutput
from mirofish.core.context import RunContext
from mirofish.core.reasoning_agent import ReasoningAgent


class ExpertResponse(StrictModel):
    """The JSON schema every expert LLM call must satisfy."""

    direction: Direction
    conviction: float = Field(ge=0.0, le=1.0)
    horizon_days: int = Field(gt=0, le=365)
    rationale: str = Field(min_length=20, max_length=1800)
    key_drivers: list[str] = Field(default_factory=list, max_length=6)
    sector_views: dict[str, Direction] = Field(default_factory=dict)
    risks_to_view: list[str] = Field(default_factory=list, max_length=5)


class BaseExpertAgent(ReasoningAgent):
    """Base for agents [13]-[16]."""

    layer: ClassVar[int] = 4
    persona: ClassVar[str] = "generic"
    prompt_template: ClassVar[str] = "expert"
    response_schema: ClassVar[type] = ExpertResponse
    output_model: ClassVar[type] = ExpertOpinionOutput

    #: One-line brief shown to the model; the persona's actual mandate.
    mandate: ClassVar[str] = ""
    #: What this expert is explicitly told to ignore - forces differentiation.
    blind_spots: ClassVar[str] = ""

    async def run(self, ctx: RunContext) -> ExpertOpinionOutput:
        features = ctx.require("feature_engineering", FeatureEngineeringOutput, self.name)

        if not self.use_llm(ctx):
            out = self.offline_fallback(ctx)
            reason = "offline mode" if ctx.offline else (
                "LLM budget exhausted" if ctx.budget_exhausted else "no API key"
            )
            return self._mark_synthetic(out, reason)

        response = await self.think(
            ctx,
            schema=ExpertResponse,
            prompt_vars={
                "as_of": ctx.as_of.isoformat(),
                "persona": self.persona,
                "mandate": self.mandate,
                "blind_spots": self.blind_spots,
                "horizon": self.params.get("horizon", "medium"),
                "digest": features.narrative_summary,
                "coverage": f"{features.feature_coverage:.0%}",
                "sectors": sorted(self.config.sectors),
                "extra_context": self.extra_context(ctx),
            },
        )

        opinion = Opinion(
            author=self.name,
            direction=response.direction,
            conviction=response.conviction,
            horizon_days=response.horizon_days,
            rationale=response.rationale,
            key_drivers=response.key_drivers,
            sector_views=response.sector_views,
            risks_to_view=response.risks_to_view,
            evidence=self.opinion_evidence(ctx, response),
        )

        out = ExpertOpinionOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, persona=self.persona, opinion=opinion,
            quality=features.quality,
        )
        out.evidence = opinion.evidence + [
            Evidence(
                source_agent=self.name,
                claim=f"{self.persona} view",
                value=f"{response.direction.value} @ {response.conviction:.0%} conviction",
                as_of=ctx.as_of, provenance=out.quality,
            )
        ]
        if features.quality == DataQuality.SYNTHETIC:
            out.add_warning("Opinion formed on synthetic data - illustrative only")
        return out

    def degraded_output(self, ctx: RunContext, reason: str) -> ExpertOpinionOutput:
        out = self.offline_fallback(ctx)
        return self._mark_synthetic(out, reason)

    # -- to specialise -------------------------------------------------------
    def extra_context(self, ctx: RunContext) -> str:
        """Persona-specific context appended to the shared digest."""
        return ""

    def opinion_evidence(self, ctx: RunContext, response: ExpertResponse) -> list[Evidence]:
        return [
            Evidence(
                source_agent=self.name, claim=driver,
                as_of=ctx.as_of, provenance=DataQuality.LIVE,
            )
            for driver in response.key_drivers[:4]
        ]

    @abc.abstractmethod
    def heuristic(self, ctx: RunContext) -> tuple[Direction, float, str, list[str]]:
        """Rule-based stand-in: (direction, conviction, rationale, drivers)."""

    def offline_fallback(self, ctx: RunContext) -> ExpertOpinionOutput:
        features = ctx.optional("feature_engineering", FeatureEngineeringOutput)
        direction, conviction, rationale, drivers = self.heuristic(ctx)

        opinion = Opinion(
            author=self.name,
            direction=direction,
            # Rule-based views are capped: a heuristic should never claim the
            # conviction of a considered judgement.
            conviction=min(conviction, 0.6),
            horizon_days=int(self.params.get("fallback_horizon_days", 21)),
            rationale=f"[rule-based fallback] {rationale}",
            key_drivers=drivers,
            sector_views={},
            risks_to_view=["Rule-based fallback; no qualitative reasoning applied"],
        )
        return ExpertOpinionOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            persona=self.persona, opinion=opinion,
            quality=features.quality if features else DataQuality.MISSING,
        )

    # -- helpers for subclasses ---------------------------------------------
    @staticmethod
    def _features(ctx: RunContext) -> Any:
        out = ctx.optional("feature_engineering", FeatureEngineeringOutput)
        return out.features if out else None

    @staticmethod
    def _score_to_direction(score: float) -> Direction:
        return Direction.from_score(max(-1.0, min(1.0, score)))
