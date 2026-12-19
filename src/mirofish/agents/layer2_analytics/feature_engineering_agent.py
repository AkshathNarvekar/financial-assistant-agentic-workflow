"""[8] Feature Engineering Agent - the narrow waist of the pipeline.

Collapses everything from Layers 1-2 into one flat FeatureVector, plus a compact
natural-language digest. Two consumers, two formats:

  * `features` / `normalised`  -> the ML-ready numeric row (backtest, calibration)
  * `narrative_summary`        -> what the reasoning agents actually read

Handing an LLM 40kB of nested JSON and hoping it picks out the right numbers is
how you get confident nonsense. Every reasoning agent downstream reads the
digest, and cites the numeric fields by name.

This is a barrier agent: it waits for all seven upstream agents.
"""

from __future__ import annotations

import statistics
from typing import Any, ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.events import CorporateEventsOutput
from mirofish.contracts.features import FeatureEngineeringOutput, FeatureVector
from mirofish.contracts.macro import MacroDataOutput
from mirofish.contracts.market import (
    BreadthOutput,
    MarketDataOutput,
    SectorRotationOutput,
    TechnicalAnalysisOutput,
)
from mirofish.contracts.news import NewsSentimentOutput
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register
from mirofish.indicators.trend import rolling_zscore
from mirofish.indicators.volatility import realised_volatility


@register
class FeatureEngineeringAgent(DeterministicAgent):
    name: ClassVar[str] = "feature_engineering"
    agent_id: ClassVar[int] = 8
    layer: ClassVar[int] = 2
    description: ClassVar[str] = "Combines all signals into an ML-ready feature vector"
    output_model: ClassVar[type] = FeatureEngineeringOutput

    async def run(self, ctx: RunContext) -> FeatureEngineeringOutput:
        market = ctx.require("market_data", MarketDataOutput, self.name)
        technical = ctx.optional("technical_analysis", TechnicalAnalysisOutput)
        breadth = ctx.optional("market_breadth", BreadthOutput)
        rotation = ctx.optional("sector_rotation", SectorRotationOutput)
        macro = ctx.optional("macro_data", MacroDataOutput)
        events = ctx.optional("corporate_events", CorporateEventsOutput)
        news = ctx.optional("news_sentiment", NewsSentimentOutput)

        fv = FeatureVector(as_of=ctx.as_of)
        self._price_features(fv, market)
        self._technical_features(fv, technical, market)
        self._volatility_features(fv, market)
        self._breadth_features(fv, breadth)
        self._sector_features(fv, rotation)
        self._macro_features(fv, macro)
        self._event_news_features(fv, events, news)

        out = FeatureEngineeringOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, features=fv, quality=market.quality,
        )
        out.feature_coverage = round(fv.coverage(), 3)
        out.missing_features = sorted(
            k for k, v in fv.model_dump(exclude={"as_of"}).items() if v is None
        )
        out.normalised = self._normalise(fv, market)
        out.narrative_summary = self._narrate(fv, market, technical, breadth, rotation, macro, news)

        if self.params.get("emit_parquet", True):
            out.parquet_path = self._write_parquet(ctx, fv)

        if out.feature_coverage < 0.5:
            out.add_warning(
                f"only {out.feature_coverage:.0%} of features populated; downstream "
                f"confidence should be discounted accordingly"
            )

        out.evidence.append(
            Evidence(
                source_agent=self.name, claim="Feature coverage",
                value=f"{out.feature_coverage:.0%}", as_of=ctx.as_of,
                provenance=out.quality,
            )
        )
        return out

    def degraded_output(self, ctx: RunContext, reason: str) -> FeatureEngineeringOutput:
        return FeatureEngineeringOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            features=FeatureVector(as_of=ctx.as_of), quality=DataQuality.MISSING,
        )

    # -- feature blocks ------------------------------------------------------
    def _price_features(self, fv: FeatureVector, market: MarketDataOutput) -> None:
        bench = market.index_series.get(market.benchmark) or next(
            iter(market.index_series.values()), None
        )
        if bench is None or not bench.bars:
            return

        fv.benchmark_close = bench.last_close
        for attr, periods in (
            ("ret_1d", 1), ("ret_5d", 5), ("ret_21d", 21),
            ("ret_63d", 63), ("ret_252d", 252),
        ):
            setattr(fv, attr, _round(bench.pct_change(periods)))

        closes = bench.closes
        if len(closes) >= 252:
            high_52w = max(closes[-252:])
            if high_52w:
                fv.dist_from_52w_high_pct = _round((closes[-1] / high_52w - 1.0) * 100.0)

    def _technical_features(
        self,
        fv: FeatureVector,
        technical: TechnicalAnalysisOutput | None,
        market: MarketDataOutput,
    ) -> None:
        if technical is None:
            return
        fv.pct_above_200ema = technical.pct_above_200ema

        bench_ind = technical.indicators.get(market.benchmark)
        if bench_ind is None:
            bench_ind = next(
                (technical.indicators[s] for s in market.index_series if s in technical.indicators),
                None,
            )
        if bench_ind is None:
            fv.rsi_14 = technical.aggregate_rsi
            return

        fv.rsi_14 = bench_ind.rsi_14
        fv.macd_hist = _round(bench_ind.macd_hist)
        fv.adx_14 = _round(bench_ind.adx_14)
        fv.atr_pct = _round(bench_ind.atr_pct)
        if bench_ind.close and bench_ind.ema_200:
            fv.dist_from_200ema_pct = _round(
                (bench_ind.close / bench_ind.ema_200 - 1.0) * 100.0
            )

    def _volatility_features(self, fv: FeatureVector, market: MarketDataOutput) -> None:
        fv.india_vix = market.india_vix
        fv.vix_change_pct = _round(market.india_vix_change_pct)

        bench = market.index_series.get(market.benchmark) or next(
            iter(market.index_series.values()), None
        )
        if bench and len(bench.bars) > 40:
            fv.realised_vol_21d = _round(realised_volatility(bench.closes, 21))
            vol_63 = realised_volatility(bench.closes, 63)
            if fv.realised_vol_21d is not None and vol_63:
                fv.vol_of_vol = _round(abs(fv.realised_vol_21d - vol_63))

    def _breadth_features(self, fv: FeatureVector, breadth: BreadthOutput | None) -> None:
        if breadth is None:
            return
        fv.advance_decline_ratio = breadth.advance_decline_ratio
        fv.new_high_low_ratio = breadth.high_low_ratio
        fv.participation_score = breadth.participation_score
        fv.breadth_divergence = 1.0 if breadth.divergence_with_index else 0.0

    def _sector_features(self, fv: FeatureVector, rotation: SectorRotationOutput | None) -> None:
        if rotation is None or not rotation.sectors:
            return
        values = [
            s.composite_rs for s in rotation.sectors.values() if s.composite_rs is not None
        ]
        if not values:
            return
        fv.top_sector_rs = _round(max(values))
        fv.sector_rs_dispersion = _round(
            statistics.pstdev(values) if len(values) > 1 else 0.0
        )
        moving = sum(
            1 for s in rotation.sectors.values()
            if s.momentum_state in {"IMPROVING", "WEAKENING"}
        )
        fv.rotation_intensity = _round(moving / len(rotation.sectors))

    def _macro_features(self, fv: FeatureVector, macro: MacroDataOutput | None) -> None:
        if macro is None:
            return
        fv.repo_rate = macro.repo_rate
        fv.cpi_yoy = macro.cpi_yoy
        fv.gdp_yoy = macro.gdp_yoy
        fv.usdinr = macro.usdinr
        fv.gsec_10y = macro.gsec_10y
        fv.crude_brent = macro.crude_brent

        if macro.repo_rate is not None and macro.cpi_yoy is not None:
            fv.real_rate = _round(macro.repo_rate - macro.cpi_yoy)

        usd = macro.series.get("usdinr")
        if usd and len(usd.points) > 21:
            prev = usd.points[-22].value
            if prev:
                fv.usdinr_chg_21d = _round((usd.points[-1].value / prev - 1.0) * 100.0)

    def _event_news_features(
        self,
        fv: FeatureVector,
        events: CorporateEventsOutput | None,
        news: NewsSentimentOutput | None,
    ) -> None:
        if events is not None:
            fv.earnings_surprise_agg = events.aggregate_surprise_pct
            fv.upcoming_earnings_count = float(events.upcoming_earnings_count)
        if news is not None and news.article_count:
            fv.news_sentiment = news.weighted_sentiment
            fv.news_dispersion = news.sentiment_dispersion

    # -- derived -------------------------------------------------------------
    def _normalise(self, fv: FeatureVector, market: MarketDataOutput) -> dict[str, float]:
        """Z-score the features that have a meaningful trailing distribution."""
        out: dict[str, float] = {}
        window = int(self.params.get("zscore_window", 252))

        bench = market.index_series.get(market.benchmark) or next(
            iter(market.index_series.values()), None
        )
        if bench and len(bench.bars) > 60:
            closes = bench.closes
            z = rolling_zscore(closes, window)
            if z is not None:
                out["benchmark_close_z"] = round(z, 3)

            rets = [
                (closes[i] / closes[i - 1] - 1.0) * 100.0
                for i in range(1, len(closes))
                if closes[i - 1]
            ]
            z_ret = rolling_zscore(rets, window)
            if z_ret is not None:
                out["ret_1d_z"] = round(z_ret, 3)

        # Fixed-range features get min-max scaled to [-1, 1] instead.
        if fv.rsi_14 is not None:
            out["rsi_scaled"] = round((fv.rsi_14 - 50.0) / 50.0, 3)
        if fv.india_vix is not None:
            out["vix_scaled"] = round(min(max((fv.india_vix - 15.0) / 15.0, -1.0), 2.0), 3)
        if fv.pct_above_200ema is not None:
            out["breadth_scaled"] = round((fv.pct_above_200ema - 50.0) / 50.0, 3)
        return out

    def _narrate(
        self,
        fv: FeatureVector,
        market: MarketDataOutput,
        technical: TechnicalAnalysisOutput | None,
        breadth: BreadthOutput | None,
        rotation: SectorRotationOutput | None,
        macro: MacroDataOutput | None,
        news: NewsSentimentOutput | None,
    ) -> str:
        """The digest every reasoning agent reads. Dense, numeric, no adjectives."""
        lines: list[str] = [f"MARKET SNAPSHOT as of {fv.as_of}"]

        if fv.benchmark_close is not None:
            lines.append(
                f"Benchmark {market.benchmark}: {fv.benchmark_close:,.1f} "
                f"(1d {_pct(fv.ret_1d)}, 5d {_pct(fv.ret_5d)}, 21d {_pct(fv.ret_21d)}, "
                f"63d {_pct(fv.ret_63d)}, 252d {_pct(fv.ret_252d)})"
            )
        if fv.dist_from_52w_high_pct is not None:
            lines.append(f"Distance from 52-week high: {fv.dist_from_52w_high_pct:+.1f}%")

        tech_bits = []
        if fv.rsi_14 is not None:
            tech_bits.append(f"RSI(14) {fv.rsi_14:.1f}")
        if fv.macd_hist is not None:
            tech_bits.append(f"MACD histogram {fv.macd_hist:+.2f}")
        if fv.adx_14 is not None:
            tech_bits.append(f"ADX {fv.adx_14:.1f}")
        if fv.dist_from_200ema_pct is not None:
            tech_bits.append(f"{fv.dist_from_200ema_pct:+.1f}% vs 200EMA")
        if tech_bits:
            lines.append("TECHNICAL: " + ", ".join(tech_bits))
        if technical is not None:
            lines.append(f"Benchmark technical signal: {technical.benchmark_signal.value}")

        vol_bits = []
        if fv.india_vix is not None:
            vol_bits.append(f"India VIX {fv.india_vix:.2f} ({_pct(fv.vix_change_pct)})")
        if fv.realised_vol_21d is not None:
            vol_bits.append(f"21d realised vol {fv.realised_vol_21d:.1f}% annualised")
        if vol_bits:
            lines.append("VOLATILITY: " + ", ".join(vol_bits))

        if breadth is not None:
            lines.append(
                f"BREADTH: A/D {breadth.advances}/{breadth.declines}"
                + (f" (ratio {fv.advance_decline_ratio:.2f})" if fv.advance_decline_ratio else "")
                + f", 52w highs/lows {breadth.new_highs_52w}/{breadth.new_lows_52w}"
                + (f", {fv.pct_above_200ema:.0f}% above 200EMA" if fv.pct_above_200ema is not None else "")
                + f", signal {breadth.breadth_signal.value}"
                + (" — DIVERGING from index" if breadth.divergence_with_index else "")
            )

        if rotation is not None and rotation.sectors:
            lines.append(
                f"SECTORS: leaders {', '.join(rotation.leaders)}; "
                f"laggards {', '.join(rotation.laggards)}. {rotation.rotation_narrative}"
            )

        if macro is not None:
            macro_bits = []
            for label, value, suffix in (
                ("repo", macro.repo_rate, "%"), ("CPI YoY", macro.cpi_yoy, "%"),
                ("GDP YoY", macro.gdp_yoy, "%"), ("USD/INR", macro.usdinr, ""),
                ("10Y G-sec", macro.gsec_10y, "%"), ("Brent", macro.crude_brent, " USD"),
            ):
                if value is not None:
                    macro_bits.append(f"{label} {value:.2f}{suffix}")
            if macro_bits:
                lines.append("MACRO: " + ", ".join(macro_bits))
            state = [
                x for x in (macro.rate_cycle, macro.inflation_regime, macro.currency_pressure)
                if x
            ]
            if state:
                lines.append("MACRO STATE: " + ", ".join(state))
            if fv.real_rate is not None:
                lines.append(f"Real policy rate: {fv.real_rate:+.2f}%")

        if news is not None and news.article_count:
            lines.append(
                f"NEWS: {news.article_count} articles, weighted sentiment "
                f"{news.weighted_sentiment:+.3f} (dispersion {news.sentiment_dispersion:.3f})"
            )
            for headline in news.market_moving_headlines[:3]:
                lines.append(f"  - {headline}")

        if fv.earnings_surprise_agg is not None:
            lines.append(
                f"EARNINGS: mean surprise {fv.earnings_surprise_agg:+.2f}%, "
                f"{int(fv.upcoming_earnings_count or 0)} reports upcoming"
            )

        lines.append(f"FEATURE COVERAGE: {fv.coverage():.0%} of fields populated")
        if market.quality.value == "SYNTHETIC":
            lines.append("!! DATA IS SYNTHETIC (offline mode) - not a real market state !!")
        return "\n".join(lines)

    def _write_parquet(self, ctx: RunContext, fv: FeatureVector) -> str | None:
        try:
            import pandas as pd

            out_dir = self.config.path("storage.feature_dir", "./data/features")
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"features_{ctx.as_of:%Y%m%d}_{ctx.run_id}.parquet"
            row: dict[str, Any] = {"as_of": str(fv.as_of), **fv.as_dict(drop_none=False)}
            pd.DataFrame([row]).to_parquet(path, index=False)
            return str(path)
        except Exception as exc:  # noqa: BLE001 - parquet is a convenience, not a contract
            self.log.warning("could not write feature parquet: %s", exc)
            return None


def _round(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


def _pct(value: float | None) -> str:
    return f"{value:+.2f}%" if value is not None else "n/a"
