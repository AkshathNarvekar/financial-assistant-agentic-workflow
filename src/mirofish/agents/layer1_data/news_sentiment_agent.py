"""[4] News & Sentiment Agent - collection plus LLM sentiment scoring.

The one Layer 1 agent that is LLM-backed, because scoring "RBI holds rates,
flags food inflation risk" as mildly hawkish is a judgement, not a lookup.
Lexicon scoring is kept as the offline fallback and is honestly labelled as
much weaker - it cannot handle negation, sarcasm, or Indian market idiom.

Articles are scored in batches to bound cost; each batch is independently
schema-validated so one bad batch cannot poison the whole score.

Point-in-time: RSS feeds only serve the last few days. For an `as_of` older than
the live window (default 3 days) the agent reports MISSING with a warning rather
than scoring today's headlines for a past date; within the window, articles
dated after `as_of` (and undated ones, unless `as_of` is today) are dropped.
"""

from __future__ import annotations

import asyncio
import statistics
from typing import ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.news import (
    NewsArticle,
    NewsSentimentOutput,
    ScoredArticle,
    SentimentBatchResponse,
)
from mirofish.core.context import RunContext
from mirofish.core.reasoning_agent import ReasoningAgent
from mirofish.core.registry import register
from mirofish.providers import NewsRSSProvider, synthetic
from mirofish.providers.pit import (
    filter_articles,
    is_live_as_of,
    live_only_reason,
    live_window_days,
)
from mirofish.providers.news_rss import tag_sectors

_POSITIVE = {
    "beat", "beats", "surge", "surges", "rally", "rallies", "gain", "gains", "record",
    "high", "strong", "growth", "upgrade", "profit", "boost", "recovery", "inflow",
    "expand", "outperform", "bullish", "positive", "rises", "jumps", "eases",
}
_NEGATIVE = {
    "miss", "misses", "fall", "falls", "plunge", "slump", "weak", "loss", "losses",
    "downgrade", "decline", "cut", "concern", "risk", "outflow", "selloff", "crash",
    "bearish", "negative", "drops", "slips", "pressure", "default", "probe",
}


@register
class NewsSentimentAgent(ReasoningAgent):
    name: ClassVar[str] = "news_sentiment"
    agent_id: ClassVar[int] = 4
    layer: ClassVar[int] = 1
    description: ClassVar[str] = "News collection, announcements, LLM sentiment scoring"
    output_model: ClassVar[type] = NewsSentimentOutput
    prompt_template: ClassVar[str] = "news_sentiment"
    response_schema: ClassVar[type] = SentimentBatchResponse

    async def run(self, ctx: RunContext) -> NewsSentimentOutput:
        window = live_window_days(self.config, self.params)
        if not ctx.offline and not is_live_as_of(ctx.as_of, window):
            out = NewsSentimentOutput(
                agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of
            )
            out.quality = DataQuality.MISSING
            out.add_warning(
                "news not used: " + live_only_reason("RSS news", ctx.as_of, window)
            )
            return out

        articles = await self._collect(ctx)
        if not articles:
            out = NewsSentimentOutput(
                agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of
            )
            out.quality = DataQuality.MISSING
            out.add_warning("no articles collected")
            return out

        if not self.use_llm(ctx):
            return self._lexicon_score(ctx, articles, reason="offline or no API key")

        scored = await self._llm_score(ctx, articles)
        if not scored:
            return self._lexicon_score(ctx, articles, reason="all LLM batches failed")

        out = self._assemble(ctx, scored)
        out.quality = DataQuality.LIVE
        return out

    def offline_fallback(self, ctx: RunContext) -> NewsSentimentOutput:
        return NewsSentimentOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            quality=DataQuality.MISSING,
        )

    def degraded_output(self, ctx: RunContext, reason: str) -> NewsSentimentOutput:
        return self.offline_fallback(ctx)

    # -- collection ----------------------------------------------------------
    async def _collect(self, ctx: RunContext) -> list[NewsArticle]:
        if ctx.offline:
            return synthetic.generate_news(ctx.as_of, int(self.params.get("max_articles", 30)))

        provider = NewsRSSProvider(self.config)
        if not provider.available:
            self.log.warning("news provider unavailable: %s", provider.unavailable_reason())
            return []
        lookback = int(self.params.get("lookback_hours", 72))
        try:
            fetched = await provider.fetch(
                lookback_hours=lookback,
                limit=int(self.params.get("max_articles", 60)),
                as_of=ctx.as_of,
            )
            # Second gate, independent of the provider.
            return filter_articles(fetched, ctx.as_of, lookback)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("news fetch failed: %s", exc)
            return []

    # -- scoring -------------------------------------------------------------
    async def _llm_score(
        self, ctx: RunContext, articles: list[NewsArticle]
    ) -> list[ScoredArticle]:
        size = int(self.params.get("batch_size", 10))
        batches = [articles[i : i + size] for i in range(0, len(articles), size)]

        async def score_batch(batch: list[NewsArticle]) -> list[ScoredArticle]:
            try:
                response = await self.think(
                    ctx,
                    schema=SentimentBatchResponse,
                    prompt_vars={
                        "as_of": ctx.as_of.isoformat(),
                        "sectors": sorted(self.config.sectors),
                        "articles": [
                            {
                                "n": i + 1,
                                "title": a.title,
                                "summary": (a.summary or "")[:300],
                                "source": a.source or "unknown",
                            }
                            for i, a in enumerate(batch)
                        ],
                    },
                )
                return response.scores
            except Exception as exc:  # noqa: BLE001
                self.log.warning("sentiment batch failed: %s", exc)
                return []

        results = await asyncio.gather(*(score_batch(b) for b in batches))
        return [s for batch in results for s in batch]

    def _lexicon_score(
        self, ctx: RunContext, articles: list[NewsArticle], reason: str
    ) -> NewsSentimentOutput:
        scored: list[ScoredArticle] = []
        for a in articles:
            text = f"{a.title} {a.summary or ''}".lower()
            words = set(text.replace(",", " ").replace(".", " ").split())
            pos, neg = len(words & _POSITIVE), len(words & _NEGATIVE)
            total = pos + neg
            sentiment = 0.0 if total == 0 else (pos - neg) / total
            scored.append(
                ScoredArticle(
                    title=a.title, url=a.url,
                    sentiment=round(max(-1.0, min(1.0, sentiment)), 3),
                    relevance=0.5,
                    impact_horizon="short",
                    # ScoredArticle caps this at 5; a broad headline can match
                    # more sector keywords than that.
                    affected_sectors=(a.sectors or tag_sectors(text))[:5],
                    is_market_moving=total >= 3,
                    reasoning="Lexicon fallback: keyword polarity only.",
                )
            )

        out = self._assemble(ctx, scored)
        self._mark_synthetic(out, reason)
        out.add_warning(
            "Sentiment from keyword lexicon, not the LLM. Cannot handle negation or "
            "context; treat these scores as weak."
        )
        return out

    # -- assembly ------------------------------------------------------------
    def _assemble(self, ctx: RunContext, scored: list[ScoredArticle]) -> NewsSentimentOutput:
        out = NewsSentimentOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            articles=scored, article_count=len(scored),
        )
        if not scored:
            return out

        sentiments = [s.sentiment for s in scored]
        out.overall_sentiment = round(sum(sentiments) / len(sentiments), 4)

        weight_total = sum(s.relevance for s in scored)
        out.weighted_sentiment = round(
            sum(s.sentiment * s.relevance for s in scored) / weight_total, 4
        ) if weight_total else out.overall_sentiment

        out.sentiment_dispersion = (
            round(statistics.pstdev(sentiments), 4) if len(sentiments) > 1 else 0.0
        )

        by_sector: dict[str, list[float]] = {}
        for s in scored:
            for sector in s.affected_sectors:
                by_sector.setdefault(sector.upper(), []).append(s.sentiment)
        out.sector_sentiment = {
            k: round(sum(v) / len(v), 4) for k, v in sorted(by_sector.items())
        }

        out.market_moving_headlines = [
            s.title for s in sorted(scored, key=lambda x: abs(x.sentiment) * x.relevance, reverse=True)
            if s.is_market_moving
        ][:10]

        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim=f"Relevance-weighted news sentiment across {len(scored)} articles",
                value=f"{out.weighted_sentiment:+.3f}",
                as_of=ctx.as_of, provenance=out.quality,
            )
        )
        for headline in out.market_moving_headlines[:3]:
            match = next((s for s in scored if s.title == headline), None)
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim=f"Market-moving: {headline}",
                    value=f"{match.sentiment:+.2f}" if match else None,
                    as_of=ctx.as_of, provenance=out.quality,
                    url=match.url if match else None,
                )
            )
        return out
