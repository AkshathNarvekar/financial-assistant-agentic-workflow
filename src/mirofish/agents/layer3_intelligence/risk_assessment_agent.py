"""[10] Risk Assessment Agent - VaR, volatility, drawdown, liquidity.

Deliberately deterministic. VaR has a definition; asking a language model to
produce one would be strictly worse than computing it. This agent is the
system's brake: its `position_sizing_multiplier` is applied to whatever Layer 5
decides, so a high-conviction bullish call in an extreme-volatility regime still
comes out sized down.
"""

from __future__ import annotations

import statistics
from typing import ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.features import FeatureEngineeringOutput
from mirofish.contracts.market import MarketDataOutput
from mirofish.contracts.risk import (
    DrawdownStats,
    LiquidityStats,
    RiskAssessmentOutput,
    VaRResult,
)
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register
from mirofish.indicators.volatility import (
    classify_vol_regime,
    current_drawdown,
    historical_var,
    max_drawdown,
    realised_volatility,
    volatility_percentile,
)


@register
class RiskAssessmentAgent(DeterministicAgent):
    name: ClassVar[str] = "risk_assessment"
    agent_id: ClassVar[int] = 10
    layer: ClassVar[int] = 3
    description: ClassVar[str] = "VaR, volatility, drawdown and liquidity risk"
    output_model: ClassVar[type] = RiskAssessmentOutput

    async def run(self, ctx: RunContext) -> RiskAssessmentOutput:
        market = ctx.require("market_data", MarketDataOutput, self.name)
        features = ctx.optional("feature_engineering", FeatureEngineeringOutput)

        out = RiskAssessmentOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, quality=market.quality,
        )

        bench = market.index_series.get(market.benchmark) or next(
            iter(market.index_series.values()), None
        )
        if bench is None or len(bench.bars) < 60:
            out.quality = DataQuality.MISSING
            out.add_warning("insufficient benchmark history for risk measures")
            out.risk_level = "UNKNOWN"
            return out

        closes = bench.closes
        self._var(out, closes)
        self._volatility(out, closes, market)
        self._drawdown(out, bench)
        self._liquidity(out, market)
        self._beta(out, market, bench)
        self._score(out, features)
        self._evidence(out)
        return out

    def degraded_output(self, ctx: RunContext, reason: str) -> RiskAssessmentOutput:
        return RiskAssessmentOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            quality=DataQuality.MISSING, risk_level="UNKNOWN",
            risk_score=0.5, position_sizing_multiplier=0.5,
            top_risks=[f"Risk engine unavailable ({reason}); exposure halved by default"],
        )

    # -- components ----------------------------------------------------------
    def _var(self, out: RiskAssessmentOutput, closes: list[float]) -> None:
        for confidence in self.params.get("var_confidence", [0.95, 0.99]):
            for horizon in (1, 5):
                var_pct, cvar_pct = historical_var(closes, float(confidence), horizon)
                if var_pct is None:
                    continue
                out.var.append(
                    VaRResult(
                        confidence=float(confidence),
                        horizon_days=horizon,
                        var_pct=round(var_pct, 3),
                        cvar_pct=round(cvar_pct, 3) if cvar_pct else None,
                        method=str(self.params.get("var_method", "historical")),
                        observations=len(closes) - 1,
                    )
                )

    def _volatility(
        self, out: RiskAssessmentOutput, closes: list[float], market: MarketDataOutput
    ) -> None:
        out.realised_vol_21d = _r(realised_volatility(closes, 21))
        out.realised_vol_63d = _r(realised_volatility(closes, 63))
        out.vol_percentile_5y = _r(volatility_percentile(closes, 21, 1260))
        out.implied_vol = market.india_vix
        out.vol_regime = classify_vol_regime(out.vol_percentile_5y)

        if out.implied_vol is not None and out.realised_vol_21d:
            spread = out.implied_vol - out.realised_vol_21d
            if spread > 8:
                out.tail_risk_flag = True

    def _drawdown(self, out: RiskAssessmentOutput, bench) -> None:
        window = int(self.params.get("drawdown_window_days", 252))
        bars = bench.bars[-window:]
        closes = [b.close for b in bars]
        if len(closes) < 20:
            return

        mdd, peak_idx, trough_idx = max_drawdown(closes)
        current = current_drawdown(closes)
        peak_value = max(closes[: trough_idx + 1]) if trough_idx else closes[0]
        recovery = None
        if mdd < 0 and peak_value:
            trough_value = closes[trough_idx]
            if peak_value != trough_value:
                recovery = round(
                    (closes[-1] - trough_value) / (peak_value - trough_value) * 100.0, 2
                )

        peak_pos = closes.index(max(closes))
        out.drawdown = DrawdownStats(
            current_drawdown_pct=round(current, 3),
            max_drawdown_pct=round(mdd, 3),
            max_drawdown_start=bars[peak_idx].d if peak_idx < len(bars) else None,
            max_drawdown_trough=bars[trough_idx].d if trough_idx < len(bars) else None,
            days_since_peak=len(closes) - 1 - peak_pos,
            recovery_pct=recovery,
        )

    def _liquidity(self, out: RiskAssessmentOutput, market: MarketDataOutput) -> None:
        days = int(self.params.get("liquidity_adv_days", 20))
        adv_values: list[float] = []
        illiquid: list[str] = []

        for symbol, series in market.series.items():
            bars = series.bars[-days:]
            turnovers = [b.volume * b.close for b in bars if b.volume]
            if not turnovers:
                illiquid.append(symbol)
                continue
            adv = statistics.median(turnovers)
            adv_values.append(adv)
            if adv < 5e7:            # < Rs 5 crore median daily turnover
                illiquid.append(symbol)

        if not adv_values:
            out.liquidity = LiquidityStats(
                illiquid_symbols=illiquid,
                volume_trend="unknown",
                liquidity_score=None,
            )
            return

        median_adv = statistics.median(adv_values)
        score = max(0.0, min(1.0, 1.0 - len(illiquid) / max(len(market.series), 1)))
        out.liquidity = LiquidityStats(
            median_adv_value=round(median_adv, 0),
            illiquid_symbols=sorted(illiquid)[:10],
            liquidity_score=round(score, 3),
            volume_trend="normal",
        )

    def _beta(self, out: RiskAssessmentOutput, market: MarketDataOutput, bench) -> None:
        """Equal-weight portfolio beta vs the benchmark, over the last 126 sessions."""
        bench_rets = _returns(bench.closes)[-126:]
        if len(bench_rets) < 40:
            return

        portfolio: list[float] = []
        for i in range(len(bench_rets)):
            day: list[float] = []
            for series in market.series.values():
                rets = _returns(series.closes)[-126:]
                if len(rets) == len(bench_rets):
                    day.append(rets[i])
            if day:
                portfolio.append(sum(day) / len(day))

        if len(portfolio) != len(bench_rets) or len(portfolio) < 40:
            return

        var_bench = statistics.pvariance(bench_rets)
        if var_bench == 0:
            return
        mean_b = statistics.mean(bench_rets)
        mean_p = statistics.mean(portfolio)
        cov = sum(
            (b - mean_b) * (p - mean_p) for b, p in zip(bench_rets, portfolio, strict=True)
        ) / len(bench_rets)
        out.beta_to_benchmark = round(cov / var_bench, 3)

        # Correlation breakdown: constituents no longer moving with the index.
        if abs(out.beta_to_benchmark) < 0.4:
            out.correlation_breakdown = True

    # -- scoring -------------------------------------------------------------
    def _score(self, out: RiskAssessmentOutput, features) -> None:
        """Blend the components into one 0-1 risk score and a sizing multiplier."""
        components: list[float] = []

        if out.vol_percentile_5y is not None:
            components.append(out.vol_percentile_5y)
        if out.implied_vol is not None:
            components.append(min(max((out.implied_vol - 10.0) / 25.0, 0.0), 1.0))
        if out.drawdown is not None:
            components.append(min(abs(out.drawdown.current_drawdown_pct) / 20.0, 1.0))
        var95 = out.var_at(0.95, 1)
        if var95:
            components.append(min(var95.var_pct / 3.0, 1.0))
        if out.liquidity and out.liquidity.liquidity_score is not None:
            components.append(1.0 - out.liquidity.liquidity_score)

        out.risk_score = round(sum(components) / len(components), 3) if components else 0.5

        if out.risk_score >= 0.75:
            out.risk_level = "SEVERE"
            out.position_sizing_multiplier = 0.35
        elif out.risk_score >= 0.6:
            out.risk_level = "HIGH"
            out.position_sizing_multiplier = 0.6
        elif out.risk_score >= 0.35:
            out.risk_level = "MODERATE"
            out.position_sizing_multiplier = 1.0
        else:
            out.risk_level = "LOW"
            out.position_sizing_multiplier = 1.25

        risks: list[str] = []
        if out.vol_regime in {"ELEVATED", "EXTREME"}:
            risks.append(f"Volatility regime is {out.vol_regime}")
        if out.drawdown and out.drawdown.current_drawdown_pct < -8:
            risks.append(
                f"Benchmark {out.drawdown.current_drawdown_pct:.1f}% below its recent peak"
            )
        if var95:
            risks.append(f"1-day 95% VaR of {var95.var_pct:.2f}%")
        if out.tail_risk_flag:
            risks.append("Implied volatility well above realised - options market pricing tail risk")
        if out.correlation_breakdown:
            risks.append("Constituent/index correlation has broken down; diversification unreliable")
        if out.liquidity and out.liquidity.illiquid_symbols:
            risks.append(f"{len(out.liquidity.illiquid_symbols)} names with thin turnover")
        out.top_risks = risks[:6]

    def _evidence(self, out: RiskAssessmentOutput) -> None:
        var95 = out.var_at(0.95, 1)
        if var95:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"1-day VaR at 95% ({var95.method}, n={var95.observations})",
                    value=f"{var95.var_pct:.2f}%", as_of=out.as_of, provenance=out.quality,
                )
            )
            if var95.cvar_pct:
                out.evidence.append(
                    Evidence(
                        source_agent=self.name, claim="1-day CVaR at 95% (expected shortfall)",
                        value=f"{var95.cvar_pct:.2f}%", as_of=out.as_of, provenance=out.quality,
                    )
                )
        if out.realised_vol_21d is not None:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"21-day realised volatility ({out.vol_regime} regime)",
                    value=f"{out.realised_vol_21d:.1f}% annualised",
                    as_of=out.as_of, provenance=out.quality,
                )
            )
        if out.drawdown:
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim="Current drawdown from peak",
                    value=f"{out.drawdown.current_drawdown_pct:.2f}%",
                    as_of=out.as_of, provenance=out.quality,
                )
            )
        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim=f"Composite risk level (sizing multiplier {out.position_sizing_multiplier:.2f}x)",
                value=f"{out.risk_level} ({out.risk_score:.2f})",
                as_of=out.as_of, provenance=out.quality,
            )
        )


def _returns(closes: list[float]) -> list[float]:
    return [
        (closes[i] / closes[i - 1] - 1.0)
        for i in range(1, len(closes))
        if closes[i - 1]
    ]


def _r(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None
