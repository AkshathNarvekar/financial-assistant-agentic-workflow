"""Contracts for Agent [8] Feature Engineering.

The FeatureVector is the narrow waist of the whole system. Everything upstream
collapses into it; everything downstream (regime, risk, all four experts,
consensus) reads from it. That is what keeps 18 agents from becoming an
18-way tangle of point-to-point dependencies.
"""

from __future__ import annotations

from datetime import date

from pydantic import Field

from mirofish.contracts.base import AgentOutput, StrictModel


class FeatureVector(StrictModel):
    """Flat, ML-ready, fully-named feature row for a single as-of date."""

    as_of: date

    # --- price / trend -----------------------------------------------------
    benchmark_close: float | None = None
    ret_1d: float | None = None
    ret_5d: float | None = None
    ret_21d: float | None = None
    ret_63d: float | None = None
    ret_252d: float | None = None
    dist_from_200ema_pct: float | None = None
    dist_from_52w_high_pct: float | None = None

    # --- technical ---------------------------------------------------------
    rsi_14: float | None = None
    macd_hist: float | None = None
    adx_14: float | None = None
    atr_pct: float | None = None
    pct_above_200ema: float | None = None

    # --- volatility --------------------------------------------------------
    india_vix: float | None = None
    vix_change_pct: float | None = None
    realised_vol_21d: float | None = None
    vol_of_vol: float | None = None

    # --- breadth -----------------------------------------------------------
    advance_decline_ratio: float | None = None
    new_high_low_ratio: float | None = None
    participation_score: float | None = None
    breadth_divergence: float | None = None

    # --- sector ------------------------------------------------------------
    top_sector_rs: float | None = None
    sector_rs_dispersion: float | None = None
    rotation_intensity: float | None = None

    # --- macro -------------------------------------------------------------
    repo_rate: float | None = None
    cpi_yoy: float | None = None
    gdp_yoy: float | None = None
    usdinr: float | None = None
    usdinr_chg_21d: float | None = None
    gsec_10y: float | None = None
    real_rate: float | None = None            # repo - cpi
    crude_brent: float | None = None

    # --- events / news -----------------------------------------------------
    earnings_surprise_agg: float | None = None
    upcoming_earnings_count: float | None = None
    news_sentiment: float | None = None
    news_dispersion: float | None = None

    def as_dict(self, drop_none: bool = True) -> dict[str, float]:
        d = self.model_dump(exclude={"as_of"})
        if drop_none:
            d = {k: v for k, v in d.items() if v is not None}
        return d

    def coverage(self) -> float:
        """Fraction of features actually populated. Reported to the panel."""
        d = self.model_dump(exclude={"as_of"})
        return sum(1 for v in d.values() if v is not None) / max(len(d), 1)


class FeatureEngineeringOutput(AgentOutput):
    """[8] Feature Engineering Agent."""

    as_of: date
    features: FeatureVector
    normalised: dict[str, float] = Field(
        default_factory=dict, description="Z-scored features vs trailing window"
    )
    feature_coverage: float = 0.0
    missing_features: list[str] = Field(default_factory=list)
    parquet_path: str | None = None
    # Compact natural-language digest handed to the reasoning agents so they
    # never have to parse raw numbers out of a giant JSON blob.
    narrative_summary: str = ""
