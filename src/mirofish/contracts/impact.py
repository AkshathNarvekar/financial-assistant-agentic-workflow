"""Contract for ``outputs.event_impact`` (agent [21] ``event_impact``).

Every number is computed in Python from price history. ``rel`` values are percent
returns relative to the Nifty (stock minus Nifty) at that many sessions after the
event close. Horizon keys are strings in JSON ("1", "5", "21"); ``horizons`` lists
them as integers. See docs/impact_engine.md.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field, field_validator

from mirofish.contracts.base import AgentOutput, StrictModel

EvidenceLevel = Literal["NONE", "THIN", "SOME", "STRONG"]
ShrunkTo = Literal["stock", "sector", "market"]


def _check_horizon_keys(v: dict) -> dict:
    for k in v:
        if not str(k).isdigit():
            raise ValueError(f"horizon key must be a digit string, got {k!r}")
    return v


class MarketHorizon(StrictModel):
    """Nifty (absolute, percent) after similar events."""

    median: float
    p25: float
    p75: float
    n: int = Field(ge=0)
    hit_rate: float = Field(ge=0.0, le=1.0)


class RelHorizon(StrictModel):
    """Sector estimate: percent relative to the Nifty."""

    median: float
    p25: float
    p75: float
    hit_rate: float = Field(ge=0.0, le=1.0)
    n_events: int = Field(ge=0)


class StockRelHorizon(RelHorizon):
    shrunk_to: ShrunkTo


class SectorImpact(StrictModel):
    sector: str
    n_stocks: int = Field(ge=0)
    evidence: EvidenceLevel
    rel: dict[str, RelHorizon] = Field(default_factory=dict)

    horizon_keys = field_validator("rel")(_check_horizon_keys)


class StockImpact(StrictModel):
    symbol: str
    name: str = ""
    sector: str = "Unclassified"
    phase: str | None = None
    traded_value: float | None = None
    n_events_stock: int = Field(ge=0)
    rel: dict[str, StockRelHorizon] = Field(default_factory=dict)

    horizon_keys = field_validator("rel")(_check_horizon_keys)


class PathEntry(StrictModel):
    """Cumulative relative return (percent) at sessions 0..max horizon after one event."""

    event: str
    date: date
    path: list[float]


class EventImpactOutput(AgentOutput):
    """[21] Event Impact Agent: stock / sector / market impact after similar events."""

    limitations: list[str] = Field(default_factory=list)
    event_type: str | None = None
    as_of: date
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 21])
    n_events_used: int = Field(default=0, ge=0)
    n_events_same_direction: int | None = Field(
        default=None, ge=0,
        description="Realised same-type, same-direction past events, when the shock "
                    "has a direction; null otherwise. Additive, optional.",
    )
    evidence_level: EvidenceLevel = "NONE"
    market: dict[str, MarketHorizon] = Field(default_factory=dict)
    sectors: list[SectorImpact] = Field(default_factory=list)
    stocks: list[StockImpact] = Field(default_factory=list)
    paths: dict[str, list[PathEntry]] = Field(default_factory=dict)
    sector_paths: dict[str, list[PathEntry]] = Field(default_factory=dict)
    validation_ref: str = "docs/impact_validation.json"

    horizon_keys = field_validator("market")(_check_horizon_keys)
