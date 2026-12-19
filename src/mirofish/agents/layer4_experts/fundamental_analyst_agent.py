"""[15] Fundamental Analyst Agent - earnings quality and company financials."""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import Direction
from mirofish.contracts.events import CorporateEventsOutput, EventType
from mirofish.core.context import RunContext
from mirofish.core.registry import register
from mirofish.agents.layer4_experts.base_expert import BaseExpertAgent


@register
class FundamentalAnalystAgent(BaseExpertAgent):
    name: ClassVar[str] = "fundamental_analyst"
    agent_id: ClassVar[int] = 15
    persona: ClassVar[str] = "Fundamental Equity Analyst"
    description: ClassVar[str] = "Evaluates company financials and earnings quality"

    mandate: ClassVar[str] = (
        "You assess whether earnings justify current prices. You reason about the "
        "reported earnings surprise trend, the beat/miss ratio, the density of upcoming "
        "results, capital-return signals (dividends, buybacks), and which sectors have "
        "earnings momentum behind them. You take the longest horizon of the four "
        "specialists and you are explicitly willing to disagree with price action."
    )
    blind_spots: ClassVar[str] = (
        "Deliberately ignore short-term technical signals and intraday volatility. If "
        "earnings coverage this run is thin, say so plainly and lower your conviction - "
        "do not fill the gap with macro or technical reasoning."
    )

    def extra_context(self, ctx: RunContext) -> str:
        events = ctx.optional("corporate_events", CorporateEventsOutput)
        if events is None or not events.events:
            return (
                "CORPORATE EARNINGS DATA UNAVAILABLE this run. State this limitation "
                "explicitly and lower your conviction."
            )

        lines = [
            f"Events in window: {len(events.events)}",
            f"Recent beats/misses: {events.recent_beats}/{events.recent_misses}",
            f"Upcoming reports: {events.upcoming_earnings_count}",
        ]
        if events.aggregate_surprise_pct is not None:
            lines.append(f"Mean EPS surprise: {events.aggregate_surprise_pct:+.2f}%")

        notable = [
            f"{e.symbol}: EPS {e.eps_actual:.2f} vs {e.eps_estimate:.2f} est "
            f"({e.eps_surprise_pct:+.1f}%)"
            for e in events.by_type(EventType.EARNINGS)
            if e.eps_surprise_pct is not None
        ][:8]
        if notable:
            lines.append("Notable results: " + "; ".join(notable))

        buybacks = events.by_type(EventType.BUYBACK)
        lines.append(
            f"Buyback announcements: {len(buybacks)}"
            if buybacks
            else "Buyback data not covered by available providers - treat as unknown, not zero"
        )
        return "EARNINGS DETAIL:\n" + "\n".join(f"  - {x}" for x in lines)

    def heuristic(self, ctx: RunContext) -> tuple[Direction, float, str, list[str]]:
        fv = self._features(ctx)
        events = ctx.optional("corporate_events", CorporateEventsOutput)
        if fv is None:
            return Direction.NEUTRAL, 0.2, "No feature vector available.", []

        score = 0.0
        drivers: list[str] = []

        if fv.earnings_surprise_agg is not None:
            if fv.earnings_surprise_agg > 3:
                score += 0.55
                drivers.append(f"Earnings beating estimates by {fv.earnings_surprise_agg:+.1f}% on average")
            elif fv.earnings_surprise_agg < -3:
                score -= 0.55
                drivers.append(f"Earnings missing estimates by {fv.earnings_surprise_agg:+.1f}% on average")
            else:
                drivers.append("Earnings broadly in line with estimates")

        if events is not None:
            total = events.recent_beats + events.recent_misses
            if total >= 5:
                beat_rate = events.recent_beats / total
                if beat_rate > 0.65:
                    score += 0.35
                    drivers.append(f"{beat_rate:.0%} of reports beat estimates")
                elif beat_rate < 0.35:
                    score -= 0.35
                    drivers.append(f"Only {beat_rate:.0%} of reports beat estimates")
            if events.buyback_activity_score:
                score += 0.2
                drivers.append("Buyback activity signals management confidence")

        # Valuation proxy: a market far above trend with weak earnings support.
        if fv.ret_252d is not None and fv.earnings_surprise_agg is not None:
            if fv.ret_252d > 25 and fv.earnings_surprise_agg < 0:
                score -= 0.3
                drivers.append(
                    f"Price up {fv.ret_252d:.0f}% over 12m while earnings disappoint - "
                    f"multiple expansion not earnings-led"
                )

        if not drivers:
            return (
                Direction.NEUTRAL, 0.2,
                "Insufficient earnings coverage to form a fundamental view.", [],
            )

        conviction = min(0.25 + 0.11 * len(drivers), 0.6)
        rationale = "Earnings-based heuristic. " + "; ".join(drivers)
        return self._score_to_direction(score), conviction, rationale, drivers[:6]
