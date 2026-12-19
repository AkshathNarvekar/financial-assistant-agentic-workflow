"""Contracts for Agent [10] Risk Assessment."""

from __future__ import annotations

from datetime import date

from pydantic import Field

from mirofish.contracts.base import AgentOutput, StrictModel


class VaRResult(StrictModel):
    confidence: float
    horizon_days: int
    var_pct: float = Field(description="Loss threshold as a positive percentage")
    cvar_pct: float | None = Field(
        default=None, description="Expected shortfall beyond VaR"
    )
    method: str = "historical"
    observations: int = 0


class DrawdownStats(StrictModel):
    current_drawdown_pct: float
    max_drawdown_pct: float
    max_drawdown_start: date | None = None
    max_drawdown_trough: date | None = None
    days_since_peak: int = 0
    recovery_pct: float | None = None


class LiquidityStats(StrictModel):
    median_adv_value: float | None = None
    illiquid_symbols: list[str] = Field(default_factory=list)
    liquidity_score: float | None = Field(default=None, ge=0.0, le=1.0)
    volume_trend: str | None = None


class RiskAssessmentOutput(AgentOutput):
    """[10] Risk Assessment Agent."""

    as_of: date
    var: list[VaRResult] = Field(default_factory=list)
    realised_vol_21d: float | None = None
    realised_vol_63d: float | None = None
    vol_percentile_5y: float | None = None
    implied_vol: float | None = None
    vol_regime: str | None = None          # LOW | NORMAL | ELEVATED | EXTREME
    drawdown: DrawdownStats | None = None
    liquidity: LiquidityStats | None = None
    beta_to_benchmark: float | None = None
    correlation_breakdown: bool = False
    tail_risk_flag: bool = False
    risk_score: float = Field(default=0.5, ge=0.0, le=1.0)
    risk_level: str = "MODERATE"           # LOW | MODERATE | HIGH | SEVERE
    position_sizing_multiplier: float = Field(
        default=1.0, gt=0.0, le=2.0,
        description="Suggested scaling of normal exposure given current risk",
    )
    top_risks: list[str] = Field(default_factory=list, max_length=6)

    def var_at(self, confidence: float, horizon: int = 1) -> VaRResult | None:
        for v in self.var:
            if abs(v.confidence - confidence) < 1e-9 and v.horizon_days == horizon:
                return v
        return None
