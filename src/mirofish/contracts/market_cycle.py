"""Contract for Agent [19] Market Cycle (context evidence, not a signal)."""

from __future__ import annotations

from datetime import date

from pydantic import Field

from mirofish.contracts.base import AgentOutput, StrictModel


class SymbolCycleRow(StrictModel):
    """Phase reading for one requested symbol (or the benchmark)."""

    symbol: str
    found: bool = True
    phase: str | None = None              # Accumulation | Expansion | Distribution | Contraction
    pending_phase: str | None = None      # new reading waiting for confirmation, if any
    pending_progress: str | None = None   # e.g. "9/14"
    confidence: float | None = None       # consistency score, NOT a probability
    sector: str | None = None


class SectorCycleSummary(StrictModel):
    """Phase mix of one sector in the universe snapshot."""

    sector: str
    stocks: int = 0
    phase_counts: dict[str, int] = Field(default_factory=dict)
    share_change_building: float | None = None   # 0-1


class MarketCycleOutput(AgentOutput):
    """[19] Market Cycle agent.

    The phase DESCRIBES a trend/momentum state. It is not a forecast; see
    `limitations`, which is always populated.
    """

    as_of: date
    as_of_snapshot: date | None = None
    index_phase: str | None = None
    index_pending_phase: str | None = None
    index_dwell_progress: str | None = None       # "n/15"
    universe_size: int = 0
    phase_counts: dict[str, int] = Field(default_factory=dict)
    share_change_building: float | None = None    # 0-1, stocks with a pending change
    symbols: list[SymbolCycleRow] = Field(default_factory=list)
    sectors: list[SectorCycleSummary] = Field(default_factory=list)
    rows_skipped: int = 0
    limitations: list[str] = Field(default_factory=list)
