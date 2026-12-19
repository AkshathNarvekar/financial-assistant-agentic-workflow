"""[14] Quant Trader Agent - price action, momentum, volatility."""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import Direction
from mirofish.contracts.market import TechnicalAnalysisOutput
from mirofish.core.context import RunContext
from mirofish.core.registry import register
from mirofish.agents.layer4_experts.base_expert import BaseExpertAgent


@register
class QuantTraderAgent(BaseExpertAgent):
    name: ClassVar[str] = "quant_trader"
    agent_id: ClassVar[int] = 14
    persona: ClassVar[str] = "Systematic Quant Trader"
    description: ClassVar[str] = "Price action, momentum and technical signals"

    mandate: ClassVar[str] = (
        "You trade signals, not stories. You reason about trend (price vs 200EMA, ADX), "
        "momentum (RSI, MACD histogram, multi-horizon returns), volatility (India VIX, "
        "realised vol, ATR) and the risk/reward of entering here. You think in terms of "
        "position sizing and stop distance. You state precisely what price level would "
        "invalidate your view."
    )
    blind_spots: ClassVar[str] = (
        "Deliberately ignore macroeconomic narrative and company fundamentals - other "
        "specialists cover those. Do not justify a view with 'the economy looks strong'; "
        "justify it with what the price and volatility data show."
    )

    def extra_context(self, ctx: RunContext) -> str:
        tech = ctx.optional("technical_analysis", TechnicalAnalysisOutput)
        if tech is None:
            return "TECHNICAL DATA UNAVAILABLE - lower your conviction accordingly."

        lines = [f"Benchmark signal: {tech.benchmark_signal.value}"]
        if tech.aggregate_rsi is not None:
            lines.append(f"Universe mean RSI: {tech.aggregate_rsi:.1f}")
        if tech.pct_above_200ema is not None:
            lines.append(f"{tech.pct_above_200ema:.1f}% of constituents above 200EMA")

        strong = [
            f"{s}: {i.signal.value} (RSI {i.rsi_14:.0f}, ADX {i.adx_14:.0f})"
            for s, i in tech.indicators.items()
            if i.adx_14 is not None and i.adx_14 >= 25 and i.rsi_14 is not None
        ][:8]
        if strong:
            lines.append("Symbols in strong trends: " + "; ".join(strong))
        return "TECHNICAL DETAIL:\n" + "\n".join(f"  - {x}" for x in lines)

    def heuristic(self, ctx: RunContext) -> tuple[Direction, float, str, list[str]]:
        fv = self._features(ctx)
        if fv is None:
            return Direction.NEUTRAL, 0.2, "No feature vector available.", []

        score = 0.0
        drivers: list[str] = []

        if fv.dist_from_200ema_pct is not None:
            if fv.dist_from_200ema_pct > 2:
                score += 0.5
                drivers.append(f"Benchmark {fv.dist_from_200ema_pct:+.1f}% above its 200EMA")
            elif fv.dist_from_200ema_pct < -2:
                score -= 0.5
                drivers.append(f"Benchmark {fv.dist_from_200ema_pct:+.1f}% below its 200EMA")

        if fv.macd_hist is not None:
            score += 0.3 if fv.macd_hist > 0 else -0.3
            drivers.append(f"MACD histogram {fv.macd_hist:+.2f}")

        if fv.rsi_14 is not None:
            if fv.rsi_14 > 70:
                score -= 0.2
                drivers.append(f"RSI overbought at {fv.rsi_14:.0f}")
            elif fv.rsi_14 < 30:
                score += 0.2
                drivers.append(f"RSI oversold at {fv.rsi_14:.0f}")
            elif fv.rsi_14 > 55:
                score += 0.25
                drivers.append(f"RSI constructive at {fv.rsi_14:.0f}")

        if fv.ret_21d is not None:
            score += 0.3 if fv.ret_21d > 0 else -0.3
            drivers.append(f"21-day return {fv.ret_21d:+.2f}%")

        # Volatility does not set direction; it scales conviction.
        damp = 1.0
        if fv.india_vix is not None and fv.india_vix > 20:
            damp = 0.7
            drivers.append(f"Elevated India VIX ({fv.india_vix:.1f}) caps position size")

        if fv.adx_14 is not None and fv.adx_14 >= 25:
            score *= 1.15
            drivers.append(f"ADX {fv.adx_14:.0f} confirms a trending regime")

        conviction = min((0.3 + 0.1 * len(drivers)) * damp, 0.6)
        rationale = (
            "Systematic scoring over trend, momentum and volatility. "
            + ("; ".join(drivers) if drivers else "No decisive technical signal.")
        )
        return self._score_to_direction(score), conviction, rationale, drivers[:6]
