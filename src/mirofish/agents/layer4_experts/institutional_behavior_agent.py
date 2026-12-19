"""[16] Institutional Behavior Agent - FII/DII and large-fund positioning.

Important framing for the panel: this agent *infers* institutional behaviour
from observable footprints - breadth, participation, sector rotation, and the
FII/DII cash-flow print when NSE serves it. It does not have position-level
data and does not claim to. Where the inference is indirect, that is stated in
the opinion rather than smoothed over.
"""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import Direction
from mirofish.contracts.market import BreadthOutput, SectorRotationOutput
from mirofish.core.context import RunContext
from mirofish.core.registry import register
from mirofish.agents.layer4_experts.base_expert import BaseExpertAgent


@register
class InstitutionalBehaviorAgent(BaseExpertAgent):
    name: ClassVar[str] = "institutional_behavior"
    agent_id: ClassVar[int] = 16
    persona: ClassVar[str] = "Institutional Flow Strategist"
    description: ClassVar[str] = "Infers FII/DII and large-fund positioning from flow footprints"

    mandate: ClassVar[str] = (
        "You reason about who is buying and who is selling. Your evidence is indirect: "
        "market breadth (are advances broad or narrow?), participation, new-high/new-low "
        "spread, sector rotation patterns, and FII/DII net cash flows when available. "
        "Narrow breadth with a rising index suggests concentrated institutional "
        "positioning; broad participation suggests retail plus domestic institutional "
        "involvement. Rotation into defensives suggests risk-off repositioning."
    )
    blind_spots: ClassVar[str] = (
        "You do not have position-level or holdings data. Never claim to know what a "
        "specific fund holds. State clearly when your inference is indirect, and "
        "distinguish 'the footprint is consistent with X' from 'X is happening'."
    )

    def extra_context(self, ctx: RunContext) -> str:
        breadth = ctx.optional("market_breadth", BreadthOutput)
        rotation = ctx.optional("sector_rotation", SectorRotationOutput)

        lines: list[str] = []
        if breadth:
            lines.append(
                f"Advances/declines: {breadth.advances}/{breadth.declines} "
                f"(ratio {breadth.advance_decline_ratio})"
            )
            lines.append(
                f"52w new highs/lows: {breadth.new_highs_52w}/{breadth.new_lows_52w}"
            )
            if breadth.participation_score is not None:
                lines.append(f"Participation score: {breadth.participation_score:.2f}")
            if breadth.divergence_with_index:
                lines.append(
                    "BREADTH DIVERGENCE: the index and the median stock are moving "
                    "apart - consistent with narrow, concentrated buying"
                )
        else:
            lines.append("Breadth data unavailable this run.")

        if rotation and rotation.sectors:
            defensives = {"FMCG", "PHARMA"}
            cyclicals = {"METAL", "REALTY", "AUTO", "CAPITAL_GOODS"}
            def_rs = [
                s.composite_rs for k, s in rotation.sectors.items()
                if k in defensives and s.composite_rs is not None
            ]
            cyc_rs = [
                s.composite_rs for k, s in rotation.sectors.items()
                if k in cyclicals and s.composite_rs is not None
            ]
            if def_rs and cyc_rs:
                tilt = sum(cyc_rs) / len(cyc_rs) - sum(def_rs) / len(def_rs)
                lines.append(
                    f"Cyclicals-minus-defensives relative strength: {tilt:+.2f}pp "
                    f"({'risk-on' if tilt > 0 else 'risk-off'} tilt)"
                )
            lines.append(rotation.rotation_narrative or "")

        return "FLOW FOOTPRINT:\n" + "\n".join(f"  - {x}" for x in lines if x)

    def heuristic(self, ctx: RunContext) -> tuple[Direction, float, str, list[str]]:
        breadth = ctx.optional("market_breadth", BreadthOutput)
        rotation = ctx.optional("sector_rotation", SectorRotationOutput)
        fv = self._features(ctx)

        score = 0.0
        drivers: list[str] = []

        if breadth:
            if breadth.advance_decline_ratio is not None:
                if breadth.advance_decline_ratio > 1.5:
                    score += 0.4
                    drivers.append(f"Broad accumulation (A/D {breadth.advance_decline_ratio:.2f})")
                elif breadth.advance_decline_ratio < 0.67:
                    score -= 0.4
                    drivers.append(f"Broad distribution (A/D {breadth.advance_decline_ratio:.2f})")

            if breadth.divergence_with_index:
                score -= 0.35
                drivers.append("Index/breadth divergence - the advance is narrow and fragile")

            if breadth.new_lows_52w > breadth.new_highs_52w * 2 and breadth.new_lows_52w > 3:
                score -= 0.3
                drivers.append("New lows dominating new highs - persistent supply")

        if rotation and rotation.leaders:
            defensives = {"FMCG", "PHARMA"}
            if set(rotation.leaders[:2]) & defensives:
                score -= 0.25
                drivers.append("Defensive sectors leading - consistent with risk-off rotation")
            cyclicals = {"METAL", "REALTY", "CAPITAL_GOODS", "AUTO"}
            if set(rotation.leaders[:2]) & cyclicals:
                score += 0.25
                drivers.append("Cyclical leadership - consistent with risk-on positioning")

        if fv is not None and fv.participation_score is not None and fv.participation_score < 0.15:
            drivers.append("Low participation - no decisive institutional footprint")

        if not drivers:
            return (
                Direction.NEUTRAL, 0.2,
                "No clear institutional footprint in the available breadth/rotation data.", [],
            )

        conviction = min(0.25 + 0.1 * len(drivers), 0.6)
        rationale = (
            "Flow inference from breadth and rotation footprints (indirect evidence). "
            + "; ".join(drivers)
        )
        return self._score_to_direction(score), conviction, rationale, drivers[:6]
