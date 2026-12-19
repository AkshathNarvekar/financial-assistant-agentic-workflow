"""Contracts for Agent [9] Market Regime."""

from __future__ import annotations

from datetime import date

from pydantic import Field

from mirofish.contracts.base import AgentOutput, LabelledEnum, StrictModel


class Regime(LabelledEnum):
    BULL_TRENDING = "BULL_TRENDING"
    BEAR_TRENDING = "BEAR_TRENDING"
    SIDEWAYS = "SIDEWAYS"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    RECOVERY = "RECOVERY"
    DISTRIBUTION = "DISTRIBUTION"


class RegimeAssessment(StrictModel):
    """Schema the LLM must return."""

    regime: Regime
    confidence: float = Field(ge=0.0, le=1.0)
    secondary_regime: Regime | None = None
    reasoning: str = Field(max_length=1500)
    supporting_signals: list[str] = Field(default_factory=list, max_length=8)
    contradicting_signals: list[str] = Field(default_factory=list, max_length=6)
    expected_persistence_days: int = Field(default=21, gt=0)
    invalidation_trigger: str = Field(default="", max_length=400)


class MarketRegimeOutput(AgentOutput):
    """[9] Market Regime Agent.

    Note the two-stage design: `rule_based_regime` is computed deterministically
    from the feature vector and handed to the LLM as a prior. The LLM may
    override it, but `overrode_rule_prior` records when it did - which is
    exactly the kind of thing you want to audit in a backtest.
    """

    as_of: date
    regime: Regime
    confidence: float = Field(ge=0.0, le=1.0)
    secondary_regime: Regime | None = None
    regime_probabilities: dict[str, float] = Field(default_factory=dict)
    rule_based_regime: Regime | None = None
    overrode_rule_prior: bool = False
    reasoning: str = ""
    supporting_signals: list[str] = Field(default_factory=list)
    contradicting_signals: list[str] = Field(default_factory=list)
    expected_persistence_days: int = 21
    invalidation_trigger: str = ""
