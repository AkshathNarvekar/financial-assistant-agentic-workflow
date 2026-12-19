"""[9] Market Regime Agent - Bull, Bear, Sideways, High Volatility, etc.

Two-stage by design:

  1. A deterministic rule classifier reads the feature vector and produces a
     regime plus probabilities. This is reproducible and backtestable.
  2. That classification is handed to the LLM *as a prior*, along with the
     digest. The LLM may override it - but `overrode_rule_prior` records when
     it did, and the backtester measures whether those overrides actually
     improved accuracy.

Without stage 1 you cannot tell whether the LLM is adding value or noise.
"""

from __future__ import annotations

from typing import ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.features import FeatureEngineeringOutput, FeatureVector
from mirofish.contracts.regime import MarketRegimeOutput, Regime, RegimeAssessment
from mirofish.core.context import RunContext
from mirofish.core.reasoning_agent import ReasoningAgent
from mirofish.core.registry import register


@register
class MarketRegimeAgent(ReasoningAgent):
    name: ClassVar[str] = "market_regime"
    agent_id: ClassVar[int] = 9
    layer: ClassVar[int] = 3
    description: ClassVar[str] = "Detects Bull, Bear, Sideways, High Volatility regimes"
    output_model: ClassVar[type] = MarketRegimeOutput
    prompt_template: ClassVar[str] = "market_regime"
    response_schema: ClassVar[type] = RegimeAssessment

    async def run(self, ctx: RunContext) -> MarketRegimeOutput:
        features = ctx.require("feature_engineering", FeatureEngineeringOutput, self.name)
        rule_regime, probabilities, rule_signals = classify_rule_based(features.features)

        if not self.use_llm(ctx):
            out = self._from_rules(ctx, features, rule_regime, probabilities, rule_signals)
            reason = "offline mode" if ctx.offline else (
                "LLM budget exhausted" if ctx.budget_exhausted else "no API key"
            )
            return self._mark_synthetic(out, reason)

        use_prior = bool(self.params.get("use_rule_prior", True))
        assessment = await self.think(
            ctx,
            schema=RegimeAssessment,
            prompt_vars={
                "as_of": ctx.as_of.isoformat(),
                "digest": features.narrative_summary,
                "coverage": f"{features.feature_coverage:.0%}",
                "regimes": [r.value for r in Regime],
                "rule_prior": rule_regime.value if use_prior else None,
                "rule_probabilities": (
                    {k: round(v, 3) for k, v in probabilities.items()} if use_prior else None
                ),
                "rule_signals": rule_signals if use_prior else [],
            },
        )

        out = MarketRegimeOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            regime=assessment.regime,
            confidence=assessment.confidence,
            secondary_regime=assessment.secondary_regime,
            regime_probabilities={k: round(v, 4) for k, v in probabilities.items()},
            rule_based_regime=rule_regime,
            overrode_rule_prior=assessment.regime != rule_regime,
            reasoning=assessment.reasoning,
            supporting_signals=assessment.supporting_signals,
            contradicting_signals=assessment.contradicting_signals,
            expected_persistence_days=assessment.expected_persistence_days,
            invalidation_trigger=assessment.invalidation_trigger,
            quality=features.quality,
        )

        if out.overrode_rule_prior:
            out.add_warning(
                f"LLM overrode the rule-based classifier "
                f"({rule_regime.value} -> {assessment.regime.value}); "
                f"tracked for calibration"
            )

        self._evidence(out)
        return out

    def offline_fallback(self, ctx: RunContext) -> MarketRegimeOutput:
        features = ctx.optional("feature_engineering", FeatureEngineeringOutput)
        if features is None:
            return MarketRegimeOutput(
                agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
                regime=Regime.SIDEWAYS, confidence=0.15,
                reasoning="No feature vector available.", quality=DataQuality.MISSING,
            )
        regime, probs, signals = classify_rule_based(features.features)
        return self._from_rules(ctx, features, regime, probs, signals)

    def degraded_output(self, ctx: RunContext, reason: str) -> MarketRegimeOutput:
        out = self.offline_fallback(ctx)
        return self._mark_synthetic(out, reason)

    # -- helpers -------------------------------------------------------------
    def _from_rules(
        self,
        ctx: RunContext,
        features: FeatureEngineeringOutput,
        regime: Regime,
        probabilities: dict[str, float],
        signals: list[str],
    ) -> MarketRegimeOutput:
        ordered = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
        secondary = Regime(ordered[1][0]) if len(ordered) > 1 else None

        out = MarketRegimeOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            regime=regime,
            confidence=min(probabilities.get(regime.value, 0.4), 0.65),
            secondary_regime=secondary,
            regime_probabilities={k: round(v, 4) for k, v in probabilities.items()},
            rule_based_regime=regime,
            overrode_rule_prior=False,
            reasoning=(
                "[rule-based] Deterministic classification over trend, volatility and "
                "breadth features. " + "; ".join(signals)
            ),
            supporting_signals=signals,
            expected_persistence_days=21,
            invalidation_trigger="A close beyond the 200EMA with expanding volume",
            quality=features.quality,
        )
        self._evidence(out)
        return out

    def _evidence(self, out: MarketRegimeOutput) -> None:
        out.evidence.append(
            Evidence(
                source_agent=self.name, claim="Detected market regime",
                value=f"{out.regime.value} ({out.confidence:.0%} confidence)",
                as_of=out.as_of, provenance=out.quality,
            )
        )
        if out.rule_based_regime:
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim="Rule-based regime prior",
                    value=out.rule_based_regime.value,
                    as_of=out.as_of, provenance=out.quality,
                )
            )
        for signal in out.supporting_signals[:3]:
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim=f"Supporting: {signal}",
                    as_of=out.as_of, provenance=out.quality,
                )
            )


def classify_rule_based(fv: FeatureVector) -> tuple[Regime, dict[str, float], list[str]]:
    """Deterministic regime classifier.

    Scores each regime independently, then softmax-normalises into
    probabilities. Thresholds are conventional (VIX 20/28, ADX 25, 200EMA
    crossings) rather than fitted, so there is nothing here that could have been
    overfit to the sample. backtest/calibration.py measures how well they hold.
    """
    scores: dict[Regime, float] = dict.fromkeys(Regime, 0.0)
    signals: list[str] = []

    trend = fv.dist_from_200ema_pct
    ret_63 = fv.ret_63d
    ret_21 = fv.ret_21d
    vix = fv.india_vix
    rv = fv.realised_vol_21d
    adx = fv.adx_14
    breadth = fv.pct_above_200ema

    # --- volatility dominates when extreme --------------------------------
    if vix is not None:
        if vix >= 28:
            scores[Regime.HIGH_VOLATILITY] += 3.0
            signals.append(f"India VIX at {vix:.1f} (>=28) indicates a high-volatility regime")
        elif vix >= 20:
            scores[Regime.HIGH_VOLATILITY] += 1.5
            signals.append(f"India VIX elevated at {vix:.1f}")
        elif vix < 13:
            scores[Regime.BULL_TRENDING] += 0.5
            scores[Regime.DISTRIBUTION] += 0.5
            signals.append(f"India VIX compressed at {vix:.1f}")
    if rv is not None and rv > 25:
        scores[Regime.HIGH_VOLATILITY] += 1.2
        signals.append(f"21-day realised volatility {rv:.1f}% annualised")

    # --- trend -------------------------------------------------------------
    if trend is not None:
        if trend > 4:
            scores[Regime.BULL_TRENDING] += 2.0
            signals.append(f"Benchmark {trend:+.1f}% above its 200EMA")
        elif trend > 0:
            scores[Regime.BULL_TRENDING] += 0.8
            scores[Regime.RECOVERY] += 0.6
            signals.append(f"Benchmark modestly above its 200EMA ({trend:+.1f}%)")
        elif trend > -4:
            scores[Regime.SIDEWAYS] += 1.0
            scores[Regime.DISTRIBUTION] += 0.7
            signals.append(f"Benchmark hovering near its 200EMA ({trend:+.1f}%)")
        else:
            scores[Regime.BEAR_TRENDING] += 2.0
            signals.append(f"Benchmark {trend:+.1f}% below its 200EMA")

    if ret_63 is not None:
        if ret_63 > 8:
            scores[Regime.BULL_TRENDING] += 1.2
        elif ret_63 < -8:
            scores[Regime.BEAR_TRENDING] += 1.2
        else:
            scores[Regime.SIDEWAYS] += 1.0
        signals.append(f"63-day return {ret_63:+.1f}%")

    # --- recovery vs distribution: short vs medium horizon disagreement ----
    if ret_21 is not None and ret_63 is not None:
        if ret_21 > 3 and ret_63 < 0:
            scores[Regime.RECOVERY] += 2.0
            signals.append("Short-term strength against a weak medium-term trend (recovery)")
        elif ret_21 < -3 and ret_63 > 0:
            scores[Regime.DISTRIBUTION] += 2.0
            signals.append("Short-term weakness against a strong medium-term trend (distribution)")

    # --- trend strength -----------------------------------------------------
    if adx is not None:
        if adx >= 25:
            scores[Regime.BULL_TRENDING] *= 1.2
            scores[Regime.BEAR_TRENDING] *= 1.2
            signals.append(f"ADX {adx:.0f} confirms a trending market")
        else:
            scores[Regime.SIDEWAYS] += 1.2
            signals.append(f"ADX {adx:.0f} indicates no dominant trend")

    # --- breadth confirmation ----------------------------------------------
    if breadth is not None:
        if breadth > 60:
            scores[Regime.BULL_TRENDING] += 1.0
            signals.append(f"{breadth:.0f}% of constituents above their 200EMA")
        elif breadth < 40:
            scores[Regime.BEAR_TRENDING] += 1.0
            signals.append(f"Only {breadth:.0f}% of constituents above their 200EMA")

    if fv.breadth_divergence:
        scores[Regime.DISTRIBUTION] += 1.2
        signals.append("Breadth is diverging from the index")

    if all(v == 0.0 for v in scores.values()):
        scores[Regime.SIDEWAYS] = 1.0
        signals.append("Insufficient data; defaulting to SIDEWAYS")

    total = sum(max(v, 0.0) for v in scores.values()) or 1.0
    probabilities = {r.value: max(v, 0.0) / total for r, v in scores.items()}
    best = max(scores.items(), key=lambda kv: kv[1])[0]
    return best, probabilities, signals
