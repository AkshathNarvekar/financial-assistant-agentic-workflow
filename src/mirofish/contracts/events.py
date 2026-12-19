"""Contracts for Agent [2] Corporate Events."""

from __future__ import annotations

from datetime import date

from pydantic import Field

from mirofish.contracts.base import AgentOutput, LabelledEnum, StrictModel


class EventType(LabelledEnum):
    EARNINGS = "earnings"
    DIVIDEND = "dividend"
    SPLIT = "split"
    BUYBACK = "buyback"
    BONUS = "bonus"
    RIGHTS = "rights"
    ANNOUNCEMENT = "announcement"


class CorporateEvent(StrictModel):
    symbol: str
    event_type: EventType
    event_date: date
    is_upcoming: bool = False
    # earnings
    eps_actual: float | None = None
    eps_estimate: float | None = None
    revenue_actual: float | None = None
    revenue_estimate: float | None = None
    # dividend / split / buyback
    dividend_amount: float | None = None
    split_ratio: str | None = None
    buyback_value: float | None = None
    headline: str | None = None
    url: str | None = None

    @property
    def eps_surprise_pct(self) -> float | None:
        # Same robust definition as the corporate_events agent: tiny estimates are
        # skipped and extreme prints capped (see providers/pit.py).
        from mirofish.providers.pit import robust_eps_surprise_pct

        return robust_eps_surprise_pct(self.eps_actual, self.eps_estimate)


class CorporateEventsOutput(AgentOutput):
    """[2] Corporate Events Agent."""

    as_of: date
    events: list[CorporateEvent] = Field(default_factory=list)
    upcoming_earnings_count: int = 0
    recent_beats: int = 0
    recent_misses: int = 0
    aggregate_surprise_pct: float | None = None
    buyback_activity_score: float | None = None

    def for_symbol(self, symbol: str) -> list[CorporateEvent]:
        return [e for e in self.events if e.symbol == symbol]

    def by_type(self, t: EventType) -> list[CorporateEvent]:
        return [e for e in self.events if e.event_type == t]
