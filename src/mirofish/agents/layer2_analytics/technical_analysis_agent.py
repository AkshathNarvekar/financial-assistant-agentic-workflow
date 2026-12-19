"""[5] Technical Analysis Agent - RSI, EMA, MACD, ADX, ATR.

Pure computation over Agent [1]'s output. No LLM: an EMA has one correct value,
and asking a language model for it introduces cost, latency, and the chance of a
wrong number that looks right.

Signal derivation is a transparent scoring rule (documented below), not a black
box, so a panel member can hand-check any symbol's signal from the indicators.
"""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import DataQuality, Direction, Evidence
from mirofish.contracts.market import (
    IndicatorSet,
    MarketDataOutput,
    SymbolSeries,
    TechnicalAnalysisOutput,
)
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register
from mirofish.indicators.momentum import adx, macd, rsi
from mirofish.indicators.trend import ema, trend_strength
from mirofish.indicators.volatility import atr


@register
class TechnicalAnalysisAgent(DeterministicAgent):
    name: ClassVar[str] = "technical_analysis"
    agent_id: ClassVar[int] = 5
    layer: ClassVar[int] = 2
    description: ClassVar[str] = "RSI, EMA, MACD, ADX, ATR and per-symbol signals"
    output_model: ClassVar[type] = TechnicalAnalysisOutput

    async def run(self, ctx: RunContext) -> TechnicalAnalysisOutput:
        market = ctx.require("market_data", MarketDataOutput, self.name)

        out = TechnicalAnalysisOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, quality=market.quality,
        )

        universe = {**market.series, **market.index_series}
        for symbol, series in universe.items():
            indicators = self._compute(symbol, series)
            if indicators is not None:
                out.indicators[symbol] = indicators

        if not out.indicators:
            out.add_warning("no symbol had enough history to compute indicators")
            out.quality = DataQuality.MISSING
            return out

        self._aggregate(out, market)
        return out

    def degraded_output(self, ctx: RunContext, reason: str) -> TechnicalAnalysisOutput:
        return TechnicalAnalysisOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, quality=DataQuality.MISSING,
        )

    # -- computation ---------------------------------------------------------
    def _compute(self, symbol: str, series: SymbolSeries) -> IndicatorSet | None:
        bars = series.bars
        if len(bars) < 40:
            return None

        closes = [b.close for b in bars]
        highs = [b.high for b in bars]
        lows = [b.low for b in bars]

        p = self.params
        macd_val, macd_sig, macd_hist = macd(
            closes,
            fast=int(p.get("ema_fast", 12)),
            slow=int(p.get("ema_slow", 26)),
            signal=int(p.get("macd_signal", 9)),
        )
        atr_val = atr(highs, lows, closes, int(p.get("atr_period", 14)))
        adx_val = adx(highs, lows, closes, int(p.get("adx_period", 14)))
        ema_200 = ema(closes, int(p.get("ema_trend", 200)))
        close = closes[-1]

        ind = IndicatorSet(
            symbol=symbol,
            close=close,
            rsi_14=rsi(closes, int(p.get("rsi_period", 14))),
            ema_12=ema(closes, int(p.get("ema_fast", 12))),
            ema_26=ema(closes, int(p.get("ema_slow", 26))),
            ema_200=ema_200,
            macd=macd_val,
            macd_signal=macd_sig,
            macd_hist=macd_hist,
            adx_14=adx_val,
            atr_14=atr_val,
            atr_pct=(atr_val / close * 100.0) if atr_val and close else None,
            above_ema_200=(close > ema_200) if ema_200 else None,
            trend_strength=trend_strength(adx_val),
        )
        ind.signal = self._signal(ind)
        return ind

    @staticmethod
    def _signal(ind: IndicatorSet) -> Direction:
        """Transparent additive scoring rule over four independent signals.

        Each component contributes to [-1, +1]; the sum is mapped onto the
        Direction enum. Weights are equal by design - an unweighted composite is
        harder to overfit and easier to defend than tuned coefficients that were
        never validated out of sample.
        """
        score = 0.0
        components = 0

        if ind.rsi_14 is not None:
            components += 1
            if ind.rsi_14 >= 70:
                score -= 0.5            # overbought: mean-reversion risk
            elif ind.rsi_14 >= 55:
                score += 0.5
            elif ind.rsi_14 <= 30:
                score += 0.5            # oversold: bounce potential
            elif ind.rsi_14 <= 45:
                score -= 0.5

        if ind.macd_hist is not None:
            components += 1
            score += 0.6 if ind.macd_hist > 0 else -0.6

        if ind.above_ema_200 is not None:
            components += 1
            score += 0.8 if ind.above_ema_200 else -0.8

        if ind.adx_14 is not None and ind.adx_14 >= 25:
            # ADX is direction-agnostic: it amplifies the existing tilt.
            score *= 1.2

        if components == 0:
            return Direction.NEUTRAL
        return Direction.from_score(max(-1.0, min(1.0, score / max(components, 1))))

    # -- aggregation ---------------------------------------------------------
    def _aggregate(self, out: TechnicalAnalysisOutput, market: MarketDataOutput) -> None:
        stock_inds = [
            ind for sym, ind in out.indicators.items() if sym in market.series
        ]

        above = [i.above_ema_200 for i in stock_inds if i.above_ema_200 is not None]
        if above:
            out.pct_above_200ema = round(sum(above) / len(above) * 100.0, 2)

        rsis = [i.rsi_14 for i in stock_inds if i.rsi_14 is not None]
        if rsis:
            out.aggregate_rsi = round(sum(rsis) / len(rsis), 2)

        bench = out.indicators.get(market.benchmark)
        if bench is None:
            bench = next(
                (out.indicators[s] for s in market.index_series if s in out.indicators), None
            )
        if bench:
            out.benchmark_signal = bench.signal
            out.notes.append(
                f"{bench.symbol}: RSI {bench.rsi_14:.1f}, ADX {bench.adx_14:.1f} "
                f"({bench.trend_strength}), "
                f"{'above' if bench.above_ema_200 else 'below'} 200EMA"
                if bench.rsi_14 is not None and bench.adx_14 is not None
                else f"{bench.symbol}: partial indicators"
            )
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"{bench.symbol} technical signal",
                    value=bench.signal.value, as_of=out.as_of, provenance=out.quality,
                )
            )
            if bench.rsi_14 is not None:
                out.evidence.append(
                    Evidence(
                        source_agent=self.name, claim=f"{bench.symbol} RSI(14)",
                        value=round(bench.rsi_14, 1), as_of=out.as_of,
                        provenance=out.quality,
                    )
                )

        if out.pct_above_200ema is not None:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim="Constituents trading above their 200-day EMA",
                    value=f"{out.pct_above_200ema:.1f}%",
                    as_of=out.as_of, provenance=out.quality,
                )
            )
