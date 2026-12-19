"""Contracts for Agent [1] Market Data and Agent [5] Technical Analysis."""

from __future__ import annotations

from datetime import date

from pydantic import Field, model_validator

from mirofish.contracts.base import AgentOutput, Direction, StrictModel


class OHLCVBar(StrictModel):
    symbol: str
    d: date
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @model_validator(mode="after")
    def _bar_is_coherent(self) -> "OHLCVBar":
        # Validated after all fields are bound - a field_validator on `high`
        # cannot see `low`, because `low` is declared later.
        if self.high < self.low:
            raise ValueError(f"high {self.high} < low {self.low}")
        return self


class SymbolSeries(StrictModel):
    """A price history for one instrument, ordered oldest -> newest."""

    symbol: str
    bars: list[OHLCVBar]

    @property
    def closes(self) -> list[float]:
        return [b.close for b in self.bars]

    @property
    def last_close(self) -> float | None:
        return self.bars[-1].close if self.bars else None

    def pct_change(self, periods: int = 1) -> float | None:
        if len(self.bars) <= periods:
            return None
        prev = self.bars[-1 - periods].close
        if prev == 0:
            return None
        return (self.bars[-1].close / prev - 1.0) * 100.0


class MarketDataOutput(AgentOutput):
    """[1] Market Data Agent."""

    as_of: date
    benchmark: str
    series: dict[str, SymbolSeries] = Field(default_factory=dict)
    index_series: dict[str, SymbolSeries] = Field(default_factory=dict)
    india_vix: float | None = None
    india_vix_change_pct: float | None = None
    breadth_universe_size: int = 0

    def get(self, symbol: str) -> SymbolSeries | None:
        return self.series.get(symbol) or self.index_series.get(symbol)


class IndicatorSet(StrictModel):
    """Computed indicators for a single symbol."""

    symbol: str
    rsi_14: float | None = None
    ema_12: float | None = None
    ema_26: float | None = None
    ema_200: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    adx_14: float | None = None
    atr_14: float | None = None
    atr_pct: float | None = None
    close: float | None = None
    above_ema_200: bool | None = None
    trend_strength: str | None = None      # WEAK | MODERATE | STRONG
    signal: Direction = Direction.NEUTRAL


class TechnicalAnalysisOutput(AgentOutput):
    """[5] Technical Analysis Agent."""

    as_of: date
    indicators: dict[str, IndicatorSet] = Field(default_factory=dict)
    benchmark_signal: Direction = Direction.NEUTRAL
    pct_above_200ema: float | None = None
    aggregate_rsi: float | None = None
    notes: list[str] = Field(default_factory=list)


class BreadthOutput(AgentOutput):
    """[6] Market Breadth Agent."""

    as_of: date
    advances: int = 0
    declines: int = 0
    unchanged: int = 0
    advance_decline_ratio: float | None = None
    ad_line: float | None = None
    new_highs_52w: int = 0
    new_lows_52w: int = 0
    high_low_ratio: float | None = None
    pct_above_50ema: float | None = None
    participation_score: float | None = Field(
        default=None, description="0-1; breadth of participation in the move"
    )
    breadth_signal: Direction = Direction.NEUTRAL
    divergence_with_index: bool = False


class SectorStrength(StrictModel):
    sector: str
    rs_21d: float | None = None
    rs_63d: float | None = None
    rs_126d: float | None = None
    composite_rs: float | None = None
    rank: int | None = None
    momentum_state: str | None = None   # LEADING | IMPROVING | WEAKENING | LAGGING


class SectorRotationOutput(AgentOutput):
    """[7] Sector Rotation Agent."""

    as_of: date
    sectors: dict[str, SectorStrength] = Field(default_factory=dict)
    leaders: list[str] = Field(default_factory=list)
    laggards: list[str] = Field(default_factory=list)
    rotation_detected: bool = False
    rotation_narrative: str | None = None
