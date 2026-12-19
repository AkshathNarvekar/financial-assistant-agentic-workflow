"""[11] MiroFish Scenario Agent - generates future scenarios from current state.

The namesake agent. It consults all four Layer 4 experts (the DAG guarantees
they have run) and folds their opinions into a probability-weighted scenario
tree rather than a single point forecast.

Two properties worth defending to a panel:

  * Probabilities are validated to sum to ~1.0 by the schema, then renormalised
    exactly. A "scenario set" whose branches sum to 1.4 is not a distribution.
  * `scenario_dispersion` - the probability-weighted spread of outcomes - is a
    direct, honest measure of how uncertain the system is. Wide dispersion
    should reduce position size, and Layer 5 uses it that way.

Temperature is set higher (0.55) than anywhere else in the system on purpose:
scenarios that all say the same thing are useless.

Grounding (event simulation): the model never supplies a magnitude. It supplies
probabilities, narrative, triggers and WHICH band position (LOWER / CENTRAL /
UPPER) each branch sits at. Python then sets `expected_move_pct` from a band it
computed itself and clips it into that band:

  1. analogue p25..p75 of past same-type events (event_analogue agent, n >= 3)
  2. else unconditional benchmark median +/- 1 horizon sigma (same agent)
  3. else realised-vol-based band from the feature vector

so a "-15% in 21 days" the history does not support cannot reach the output.
"""

from __future__ import annotations

import math
from typing import ClassVar

from mirofish.contracts.base import DataQuality, Direction, Evidence
from mirofish.contracts.features import FeatureEngineeringOutput
from mirofish.contracts.regime import MarketRegimeOutput
from mirofish.contracts.scenario import (
    ExpertOpinionOutput,
    Scenario,
    ScenarioOutput,
)
from mirofish.contracts.shock import (
    EventAnalogueOutput,
    GroundedScenarioSet,
    ReturnBand,
)
from mirofish.core.context import RunContext
from mirofish.core.reasoning_agent import ReasoningAgent
from mirofish.core.registry import register
from mirofish.agents.layer4_experts import EXPERT_NAMES


@register
class MiroFishScenarioAgent(ReasoningAgent):
    name: ClassVar[str] = "mirofish_scenario"
    agent_id: ClassVar[int] = 11
    layer: ClassVar[int] = 3
    description: ClassVar[str] = "Generates probability-weighted future scenarios"
    output_model: ClassVar[type] = ScenarioOutput
    prompt_template: ClassVar[str] = "mirofish_scenario"
    response_schema: ClassVar[type] = GroundedScenarioSet

    async def run(self, ctx: RunContext) -> ScenarioOutput:
        features = ctx.require("feature_engineering", FeatureEngineeringOutput, self.name)
        regime = ctx.optional("market_regime", MarketRegimeOutput)
        experts = self._experts(ctx)

        if not self.use_llm(ctx):
            out = self.offline_fallback(ctx)
            reason = "offline mode" if ctx.offline else (
                "LLM budget exhausted" if ctx.budget_exhausted else "no API key"
            )
            return self._mark_synthetic(out, reason)

        horizons = [int(h) for h in self.params.get("horizon_days", [5, 21, 63])]
        bands = self._bands(ctx, features, horizons)
        analogue = ctx.optional("event_analogue", EventAnalogueOutput)

        scenario_set = await self.think(
            ctx,
            schema=GroundedScenarioSet,
            prompt_vars={
                "as_of": ctx.as_of.isoformat(),
                "digest": features.narrative_summary,
                "coverage": f"{features.feature_coverage:.0%}",
                "regime": regime.regime.value if regime else "UNKNOWN",
                "regime_confidence": f"{regime.confidence:.0%}" if regime else "n/a",
                "regime_reasoning": regime.reasoning if regime else "",
                "num_scenarios": int(self.params.get("num_scenarios", 4)),
                "horizons": horizons,
                "sectors": sorted(self.config.sectors),
                "event": self._event_vars(ctx),
                "bands": self._band_vars(bands),
                "analogues": self._analogue_vars(analogue),
                "analogue_low_sample": bool(analogue and analogue.low_sample),
                "experts": [
                    {
                        "name": e.persona,
                        "agent": e.agent_name,
                        "direction": e.opinion.direction.value,
                        "conviction": f"{e.opinion.conviction:.0%}",
                        "horizon_days": e.opinion.horizon_days,
                        "rationale": e.opinion.rationale,
                        "key_drivers": e.opinion.key_drivers,
                        "risks": e.opinion.risks_to_view,
                    }
                    for e in experts
                ],
            },
        )

        grounding_warnings: list[str] = []
        out = ScenarioOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            scenarios=self.ground_scenarios(scenario_set, bands, grounding_warnings),
            base_case=scenario_set.base_case,
            key_uncertainty=scenario_set.key_uncertainty,
            experts_consulted=[e.agent_name for e in experts],
            quality=features.quality,
        )
        for w in grounding_warnings:
            out.add_warning(w)
        self._finalise(out)
        self._band_evidence(out, bands, ctx)

        missing = set(EXPERT_NAMES) - set(out.experts_consulted)
        if missing:
            out.add_warning(f"experts unavailable this run: {', '.join(sorted(missing))}")
        return out

    def offline_fallback(self, ctx: RunContext) -> ScenarioOutput:
        """Construct a scenario tree deterministically from expert opinions.

        Magnitudes come from the same band the LLM path is clipped to: analogue
        quantiles when there are enough analogues, else baseline volatility.
        """
        features = ctx.optional("feature_engineering", FeatureEngineeringOutput)
        regime = ctx.optional("market_regime", MarketRegimeOutput)
        experts = self._experts(ctx)

        out = ScenarioOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            experts_consulted=[e.agent_name for e in experts],
            quality=features.quality if features else DataQuality.MISSING,
        )

        # Aggregate expert tilt, then build a three-branch distribution around it.
        if experts:
            tilt = sum(e.opinion.signed_score for e in experts) / len(experts)
        else:
            tilt = 0.0

        horizon = 21
        band = self._bands(ctx, features, [horizon])[horizon]
        half_width = (band.upper - band.lower) / 2.0
        analogue_based = band.source == "ANALOGUE_IQR"
        event = ctx.event
        cond = f"Conditional on '{event.title}': " if event else ""
        regime_name = regime.regime.value if regime else "UNKNOWN"
        ref = (
            f"the p25..p75 of {band.n} comparable past events"
            if analogue_based else "the unconditional one-sigma range"
        )

        bull_p = round(min(max(0.33 + tilt * 0.30, 0.10), 0.65), 3)
        bear_p = round(min(max(0.33 - tilt * 0.30, 0.10), 0.65), 3)
        base_p = round(max(1.0 - bull_p - bear_p, 0.10), 3)

        cont_move = band.clip(band.central + tilt * 0.4 * half_width)
        up_move, down_move = band.upper, band.lower

        leaders = self._leaders(ctx)
        out.scenarios = [
            Scenario(
                name="Continuation",
                probability=base_p,
                narrative=(
                    f"{cond}the prevailing {regime_name} regime persists and the index "
                    f"ends the {horizon}-session window near {cont_move:+.1f}% "
                    f"(centre of {ref}). Sector leadership is unchanged."
                ),
                market_direction=Direction.from_score(tilt * 0.5),
                expected_move_pct=round(cont_move, 2),
                horizon_days=horizon,
                triggers=["No macro surprise", "Volatility stays contained"],
                winning_sectors=leaders[:2],
                losing_sectors=[],
                early_warning_indicators=["India VIX", "Advance/decline ratio"],
                expert_support=[e.agent_name for e in experts],
            ),
            Scenario(
                name="Stronger-than-typical response" if analogue_based else "Bullish acceleration",
                probability=bull_p,
                narrative=(
                    f"{cond}breadth broadens and the index ends the {horizon}-session "
                    f"window around {up_move:+.1f}%, the top of {ref}."
                ),
                market_direction=Direction.BULLISH if up_move > 0 else Direction.NEUTRAL,
                expected_move_pct=round(up_move, 2),
                horizon_days=horizon,
                triggers=["Broadening participation", "Supportive macro print", "FII inflows"],
                winning_sectors=leaders[:3],
                losing_sectors=["FMCG", "PHARMA"],
                early_warning_indicators=["% above 50EMA rising", "New highs expanding"],
                expert_support=[
                    e.agent_name for e in experts if e.opinion.direction.score > 0
                ],
            ),
            Scenario(
                name="Weaker-than-typical response" if analogue_based else "Risk-off drawdown",
                probability=bear_p,
                narrative=(
                    f"{cond}volatility expands and the index ends the {horizon}-session "
                    f"window around {down_move:+.1f}%, the bottom of {ref}. "
                    f"Defensives outperform as positioning unwinds."
                ),
                market_direction=Direction.BEARISH if down_move < 0 else Direction.NEUTRAL,
                expected_move_pct=round(down_move, 2),
                horizon_days=horizon,
                triggers=["VIX spike above 20", "Macro shock", "Sustained FII outflows"],
                winning_sectors=["FMCG", "PHARMA"],
                losing_sectors=["METAL", "REALTY"],
                early_warning_indicators=["India VIX", "New lows expanding", "Breadth divergence"],
                expert_support=[
                    e.agent_name for e in experts if e.opinion.direction.score < 0
                ],
            ),
        ]
        out.base_case = "Continuation"
        out.key_uncertainty = (
            "Rule-based scenario construction: magnitudes are quantiles of "
            f"{'past analogue events' if analogue_based else 'benchmark volatility'}, "
            "not qualitative reasoning about specific catalysts. Treat narratives as "
            "illustrative."
        )
        self._finalise(out)
        self._band_evidence(out, {horizon: band}, ctx)
        return out

    def degraded_output(self, ctx: RunContext, reason: str) -> ScenarioOutput:
        out = self.offline_fallback(ctx)
        return self._mark_synthetic(out, reason)

    # -- grounding -----------------------------------------------------------
    def _bands(
        self, ctx: RunContext, features: FeatureEngineeringOutput | None,
        horizons: list[int],
    ) -> dict[int, ReturnBand]:
        """One band per horizon: analogue IQR > baseline vol > feature vol."""
        analogue = ctx.optional("event_analogue", EventAnalogueOutput)
        vol = (features.features.realised_vol_21d if features else None) or 18.0
        bands: dict[int, ReturnBand] = {}
        for h in horizons:
            band = analogue.band_for(h) if analogue is not None else None
            if band is None:
                band = ReturnBand.from_vol(h, vol, centre=0.0, source="FEATURE_VOL")
            bands[h] = band
        return bands

    @staticmethod
    def ground_scenarios(
        scenario_set: GroundedScenarioSet,
        bands: dict[int, ReturnBand],
        warnings: list[str] | None = None,
    ) -> list[Scenario]:
        """Turn the LLM's band choices into Scenarios with Python-set, clipped moves."""
        warnings = warnings if warnings is not None else []
        keys = sorted(bands)
        out: list[Scenario] = []
        for g in scenario_set.scenarios:
            key = min(keys, key=lambda h: abs(h - g.horizon_days))
            band = bands[key]
            move = band.clip(band.anchor(g.band))
            bullish = g.market_direction.score > 0
            bearish = g.market_direction.score < 0
            if (bullish and move < 0) or (bearish and move > 0):
                warnings.append(
                    f"scenario '{g.name}' is {g.market_direction.value} but its "
                    f"{g.band.value} band anchor is {move:+.1f}%"
                )
            out.append(
                Scenario(
                    name=g.name, probability=g.probability, narrative=g.narrative,
                    market_direction=g.market_direction,
                    expected_move_pct=round(move, 2), horizon_days=key,
                    triggers=g.triggers, winning_sectors=g.winning_sectors,
                    losing_sectors=g.losing_sectors,
                    early_warning_indicators=g.early_warning_indicators,
                    expert_support=g.expert_support,
                )
            )
        return out

    def _band_evidence(
        self, out: ScenarioOutput, bands: dict[int, ReturnBand], ctx: RunContext
    ) -> None:
        for h in sorted(bands):
            b = bands[h]
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"Scenario move band at {b.horizon_days}d ({b.source}, n={b.n})",
                    value=f"{b.lower:+.2f}% / {b.central:+.2f}% / {b.upper:+.2f}%",
                    as_of=out.as_of, provenance=out.quality,
                )
            )
        if ctx.event is not None and any(b.source != "ANALOGUE_IQR" for b in bands.values()):
            out.add_warning(
                "event scenarios are bounded by baseline volatility, not by analogue "
                "outcomes (LOW_SAMPLE or no analogues); treat magnitudes as generic"
            )

    @staticmethod
    def _event_vars(ctx: RunContext) -> dict | None:
        e = ctx.event
        if e is None:
            return None
        return {
            "title": e.title, "description": e.description,
            "type": e.event_type.value, "date": e.event_date.isoformat(),
            "symbols": e.symbols, "sectors": e.sectors,
            "severity": e.severity,
        }

    @staticmethod
    def _band_vars(bands: dict[int, ReturnBand]) -> list[dict]:
        return [
            {
                "horizon": h, "lower": f"{b.lower:+.2f}", "central": f"{b.central:+.2f}",
                "upper": f"{b.upper:+.2f}", "source": b.source, "n": b.n,
            }
            for h, b in sorted(bands.items())
        ]

    @staticmethod
    def _analogue_vars(analogue: EventAnalogueOutput | None) -> list[dict]:
        if analogue is None:
            return []
        return [
            {
                "name": a.name, "date": a.event_date.isoformat(),
                "returns": ", ".join(f"{h}d {r:+.1f}%" for h, r in sorted(a.returns_pct.items())),
            }
            for a in analogue.analogues
        ]

    # -- helpers -------------------------------------------------------------
    def _experts(self, ctx: RunContext) -> list[ExpertOpinionOutput]:
        found: list[ExpertOpinionOutput] = []
        for name in EXPERT_NAMES:
            out = ctx.optional(name, ExpertOpinionOutput)
            if out is not None:
                found.append(out)
        return found

    def _leaders(self, ctx: RunContext) -> list[str]:
        from mirofish.contracts.market import SectorRotationOutput

        rotation = ctx.optional("sector_rotation", SectorRotationOutput)
        return rotation.leaders if rotation and rotation.leaders else ["BANKING", "CAPITAL_GOODS"]

    def _finalise(self, out: ScenarioOutput) -> None:
        if not out.scenarios:
            out.add_warning("no scenarios produced")
            return

        out.normalise_probabilities()
        out.expected_value_move_pct = round(out.compute_expected_move() or 0.0, 3)

        mean = out.expected_value_move_pct
        variance = sum(
            s.probability * (s.expected_move_pct - mean) ** 2 for s in out.scenarios
        )
        out.scenario_dispersion = round(math.sqrt(variance), 3)

        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim=f"Probability-weighted expected move ({len(out.scenarios)} scenarios)",
                value=f"{out.expected_value_move_pct:+.2f}%",
                as_of=out.as_of, provenance=out.quality,
            )
        )
        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim="Scenario dispersion (uncertainty measure)",
                value=f"{out.scenario_dispersion:.2f}pp",
                as_of=out.as_of, provenance=out.quality,
            )
        )
        for s in sorted(out.scenarios, key=lambda x: x.probability, reverse=True)[:3]:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"Scenario '{s.name}' ({s.market_direction.value})",
                    value=f"{s.probability:.0%} probability, {s.expected_move_pct:+.1f}% move",
                    as_of=out.as_of, provenance=out.quality,
                )
            )
