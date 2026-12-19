"""[13] Economist Agent - interprets the macro regime."""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import Direction
from mirofish.contracts.macro import MacroDataOutput
from mirofish.core.context import RunContext
from mirofish.core.registry import register
from mirofish.agents.layer4_experts.base_expert import BaseExpertAgent


@register
class EconomistAgent(BaseExpertAgent):
    name: ClassVar[str] = "economist"
    agent_id: ClassVar[int] = 13
    persona: ClassVar[str] = "Macroeconomist"
    description: ClassVar[str] = "Interprets macroeconomic events and policy"

    mandate: ClassVar[str] = (
        "You assess Indian equities strictly through the macro lens: the RBI policy "
        "cycle, the real policy rate, CPI relative to the 4% +/- 2% target band, GDP "
        "momentum, the rupee, the 10Y G-sec yield, and crude. You reason about "
        "liquidity, cost of capital, and the direction of the policy cycle. You care "
        "about the transmission mechanism from policy to earnings, not about chart "
        "patterns."
    )
    blind_spots: ClassVar[str] = (
        "Deliberately ignore short-term price action, RSI, MACD, and technical levels. "
        "Another specialist covers those. If macro data is missing, say so and lower "
        "your conviction rather than substituting technical reasoning."
    )

    def extra_context(self, ctx: RunContext) -> str:
        macro = ctx.optional("macro_data", MacroDataOutput)
        if macro is None:
            return "MACRO DATA UNAVAILABLE this run - lower your conviction accordingly."

        bits = [
            f"Rate cycle: {macro.rate_cycle or 'unknown'}",
            f"Inflation regime: {macro.inflation_regime or 'unknown'}",
            f"Currency pressure: {macro.currency_pressure or 'unknown'}",
        ]
        if macro.yield_curve_note:
            bits.append(macro.yield_curve_note)

        for sid, series in macro.series.items():
            trend = series.trend(3)
            if trend and series.latest_value is not None:
                bits.append(f"{sid}: {series.latest_value:.2f} ({trend})")
        return "MACRO DETAIL:\n" + "\n".join(f"  - {b}" for b in bits)

    def heuristic(self, ctx: RunContext) -> tuple[Direction, float, str, list[str]]:
        fv = self._features(ctx)
        macro = ctx.optional("macro_data", MacroDataOutput)
        if fv is None:
            return Direction.NEUTRAL, 0.2, "No feature vector available.", []

        score = 0.0
        drivers: list[str] = []

        if fv.real_rate is not None:
            if fv.real_rate > 2.0:
                score -= 0.35
                drivers.append(f"Restrictive real policy rate ({fv.real_rate:+.2f}%)")
            elif fv.real_rate < 0.5:
                score += 0.35
                drivers.append(f"Accommodative real policy rate ({fv.real_rate:+.2f}%)")

        if macro and macro.rate_cycle == "EASING":
            score += 0.4
            drivers.append("RBI in an easing cycle")
        elif macro and macro.rate_cycle == "TIGHTENING":
            score -= 0.4
            drivers.append("RBI in a tightening cycle")

        if fv.cpi_yoy is not None and fv.cpi_yoy > 6.0:
            score -= 0.3
            drivers.append(f"CPI above the RBI tolerance band ({fv.cpi_yoy:.2f}%)")

        if fv.gdp_yoy is not None:
            if fv.gdp_yoy > 6.5:
                score += 0.3
                drivers.append(f"Strong GDP growth ({fv.gdp_yoy:.2f}%)")
            elif fv.gdp_yoy < 4.5:
                score -= 0.3
                drivers.append(f"Weak GDP growth ({fv.gdp_yoy:.2f}%)")

        if fv.usdinr_chg_21d is not None and fv.usdinr_chg_21d > 1.5:
            score -= 0.25
            drivers.append(f"Rupee depreciating ({fv.usdinr_chg_21d:+.2f}% over 21d)")

        if fv.crude_brent is not None and fv.crude_brent > 95:
            score -= 0.25
            drivers.append(f"Elevated crude (${fv.crude_brent:.0f}/bbl) pressures the import bill")

        conviction = min(0.25 + 0.12 * len(drivers), 0.6)
        rationale = (
            "Macro heuristic over the policy rate, inflation band, growth, currency and "
            "crude. " + ("; ".join(drivers) if drivers else "No decisive macro signal.")
        )
        return self._score_to_direction(score), conviction, rationale, drivers[:6]
