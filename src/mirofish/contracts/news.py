"""Contracts for Agent [4] News & Sentiment."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import Field

from mirofish.contracts.base import AgentOutput, StrictModel


class NewsArticle(StrictModel):
    title: str
    summary: str | None = None
    url: str | None = None
    source: str | None = None
    published_at: datetime | None = None
    symbols: list[str] = Field(default_factory=list)
    sectors: list[str] = Field(default_factory=list)


class ScoredArticle(StrictModel):
    """LLM-scored article. This is the schema the Gemini call must satisfy."""

    title: str
    url: str | None = None
    sentiment: float = Field(ge=-1.0, le=1.0)
    relevance: float = Field(ge=0.0, le=1.0)
    impact_horizon: str = Field(default="short")      # short | medium | long
    affected_sectors: list[str] = Field(default_factory=list, max_length=5)
    is_market_moving: bool = False
    reasoning: str = Field(default="", max_length=400)


class SentimentBatchResponse(StrictModel):
    """Exactly what we require Gemini to return for a batch of articles."""

    scores: list[ScoredArticle]


class NewsSentimentOutput(AgentOutput):
    """[4] News & Sentiment Agent."""

    as_of: date
    articles: list[ScoredArticle] = Field(default_factory=list)
    article_count: int = 0
    overall_sentiment: float = Field(default=0.0, ge=-1.0, le=1.0)
    weighted_sentiment: float = Field(default=0.0, ge=-1.0, le=1.0)
    sector_sentiment: dict[str, float] = Field(default_factory=dict)
    market_moving_headlines: list[str] = Field(default_factory=list, max_length=10)
    sentiment_dispersion: float | None = Field(
        default=None, description="Std-dev of article sentiment; high = conflicting narrative"
    )
