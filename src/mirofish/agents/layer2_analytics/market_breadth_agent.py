"""[6] Market Breadth Agent - advance/decline, new highs/lows, participation.

Breadth is the system's main lie-detector. An index can rise on five megacaps
while the median stock falls; this agent computes that divergence explicitly
(`divergence_with_index`) and it is one of the highest-signal inputs to the
Institutional Behavior expert and the regime classifier.

Breadth is computed from the constituent series directly rather than trusting a
vendor's A/D print, so it is reproducible and available offline.
"""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import DataQuality, Direction, Evidence
from mirofish.contracts.market import BreadthOutput, MarketDataOutput
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register
from mirofish.indicators.trend import ema
from mirofish.providers import NSEProvider


@register
class MarketBreadthAgent(DeterministicAgent):
    name: ClassVar[str] = "market_breadth"
    agent_id: ClassVar[int] = 6
    layer: ClassVar[int] = 2
    description: ClassVar[str] = "Advance/decline, new highs/lows, participation breadth"
    output_model: ClassVar[type] = BreadthOutput

    async def run(self, ctx: RunContext) -> BreadthOutput:
        market = ctx.require("market_data", MarketDataOutput, self.name)

        out = BreadthOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, quality=market.quality,
        )

        constituents = market.series
        if not constituents:
            out.quality = DataQuality.MISSING
            out.add_warning("no constituent series available for breadth")
            return out

        self._advance_decline(out, market)
        self._new_highs_lows(out, market)
        self._participation(out, market)
        await self._overlay_nse(ctx, out)
        self._classify(out, market)
        self._evidence(out)
        return out

    def degraded_output(self, ctx: RunContext, reason: str) -> BreadthOutput:
        return BreadthOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, quality=DataQuality.MISSING,
        )

    # -- components ----------------------------------------------------------
    def _advance_decline(self, out: BreadthOutput, market: MarketDataOutput) -> None:
        for series in market.series.values():
            change = series.pct_change(1)
            if change is None:
                continue
            if change > 0.05:
                out.advances += 1
            elif change < -0.05:
                out.declines += 1
            else:
                out.unchanged += 1

        if out.declines > 0:
            out.advance_decline_ratio = round(out.advances / out.declines, 3)
        elif out.advances > 0:
            out.advance_decline_ratio = float(out.advances)

        total = out.advances + out.declines
        if total:
            out.ad_line = round((out.advances - out.declines) / total, 4)

    def _new_highs_lows(self, out: BreadthOutput, market: MarketDataOutput) -> None:
        window_days = int(self.params.get("new_high_low_window", 52)) * 5  # weeks -> sessions
        for series in market.series.values():
            bars = series.bars[-window_days:]
            if len(bars) < 40:
                continue
            closes = [b.close for b in bars]
            last = closes[-1]
            if last >= max(closes) * 0.999:
                out.new_highs_52w += 1
            elif last <= min(closes) * 1.001:
                out.new_lows_52w += 1

        if out.new_lows_52w > 0:
            out.high_low_ratio = round(out.new_highs_52w / out.new_lows_52w, 3)
        elif out.new_highs_52w > 0:
            out.high_low_ratio = float(out.new_highs_52w)

    def _participation(self, out: BreadthOutput, market: MarketDataOutput) -> None:
        above = 0
        counted = 0
        for series in market.series.values():
            closes = series.closes
            ema_50 = ema(closes, 50)
            if ema_50 is None or not closes:
                continue
            counted += 1
            if closes[-1] > ema_50:
                above += 1

        if counted:
            out.pct_above_50ema = round(above / counted * 100.0, 2)
            # Participation: how far breadth is from a 50/50 coin flip, scaled 0-1.
            out.participation_score = round(abs(above / counted - 0.5) * 2.0, 3)

    async def _overlay_nse(self, ctx: RunContext, out: BreadthOutput) -> None:
        """Prefer the exchange's own A/D print when it is reachable."""
        if ctx.offline:
            return
        nse = NSEProvider(self.config)
        if not nse.available:
            return
        try:
            ad = await nse.fetch_advance_decline(ctx.as_of)
        except Exception as exc:  # noqa: BLE001
            self.log.debug("NSE advance/decline unavailable: %s", exc)
            return
        if not ad:
            return

        out.advances = ad["advances"]
        out.declines = ad["declines"]
        out.unchanged = ad.get("unchanged", 0)
        out.advance_decline_ratio = (
            round(out.advances / out.declines, 3) if out.declines else float(out.advances)
        )
        total = out.advances + out.declines
        out.ad_line = round((out.advances - out.declines) / total, 4) if total else None
        out.quality = DataQuality.LIVE

    def _classify(self, out: BreadthOutput, market: MarketDataOutput) -> None:
        score = 0.0
        parts = 0

        if out.advance_decline_ratio is not None:
            parts += 1
            r = out.advance_decline_ratio
            score += 0.8 if r > 1.5 else 0.4 if r > 1.1 else -0.8 if r < 0.67 else -0.4 if r < 0.9 else 0.0

        if out.high_low_ratio is not None:
            parts += 1
            h = out.high_low_ratio
            score += 0.7 if h > 2.0 else 0.35 if h > 1.0 else -0.7 if h < 0.5 else -0.35

        if out.pct_above_50ema is not None:
            parts += 1
            p = out.pct_above_50ema
            score += 0.6 if p > 65 else 0.3 if p > 55 else -0.6 if p < 35 else -0.3 if p < 45 else 0.0

        out.breadth_signal = (
            Direction.from_score(score / parts) if parts else Direction.NEUTRAL
        )

        # Divergence: index up but breadth negative (or vice versa).
        bench = market.index_series.get(market.benchmark) or next(
            iter(market.index_series.values()), None
        )
        if bench and out.ad_line is not None:
            index_move = bench.pct_change(5)
            if index_move is not None:
                out.divergence_with_index = (
                    (index_move > 0.5 and out.ad_line < -0.1)
                    or (index_move < -0.5 and out.ad_line > 0.1)
                )

    def _evidence(self, out: BreadthOutput) -> None:
        if out.advance_decline_ratio is not None:
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim="Advance/decline ratio",
                    value=out.advance_decline_ratio, as_of=out.as_of,
                    provenance=out.quality,
                )
            )
        out.evidence.append(
            Evidence(
                source_agent=self.name, claim="52-week new highs vs new lows",
                value=f"{out.new_highs_52w} / {out.new_lows_52w}",
                as_of=out.as_of, provenance=out.quality,
            )
        )
        if out.pct_above_50ema is not None:
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim="Stocks above 50-day EMA",
                    value=f"{out.pct_above_50ema:.1f}%", as_of=out.as_of,
                    provenance=out.quality,
                )
            )
        if out.divergence_with_index:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim="Breadth is diverging from the index - move is narrow",
                    value="TRUE", as_of=out.as_of, provenance=out.quality,
                )
            )
