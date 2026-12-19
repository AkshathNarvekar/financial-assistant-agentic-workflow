"""News collection from RSS feeds, with symbol/sector tagging.

Tagging here is deliberately dumb keyword matching. The *scoring* is the
LLM's job (Agent [4]); mixing retrieval and judgement in one place is how you
end up unable to tell a data bug from a model bug.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, timezone
from typing import Any

from mirofish.contracts.news import NewsArticle
from mirofish.core.exceptions import ProviderUnavailable
from mirofish.providers.pit import (
    filter_articles,
    is_live_as_of,
    live_only_reason,
    live_window_days,
)

log = logging.getLogger(__name__)

_SECTOR_KEYWORDS: dict[str, list[str]] = {
    "BANKING": ["bank", "hdfc", "icici", "sbi", "kotak", "axis", "npa", "credit growth", "rbi"],
    "IT": ["it services", "infosys", "tcs", "wipro", "hcl", "tech mahindra", "software", "h-1b"],
    "AUTO": ["auto", "maruti", "tata motors", "mahindra", "bajaj", "two-wheeler", "ev "],
    "PHARMA": ["pharma", "drug", "usfda", "sun pharma", "cipla", "dr reddy", "api "],
    "FMCG": ["fmcg", "consumer", "hindustan unilever", "itc", "nestle", "britannia"],
    "METAL": ["steel", "metal", "tata steel", "jsw", "hindalco", "aluminium", "iron ore"],
    "ENERGY": ["oil", "crude", "reliance", "ongc", "power", "ntpc", "coal", "refinery"],
    "CAPITAL_GOODS": ["capital goods", "infrastructure", "l&t", "larsen", "order book", "capex"],
    "REALTY": ["realty", "real estate", "dlf", "housing", "property"],
    "FINANCIAL_SERVICES": ["nbfc", "insurance", "bajaj finance", "mutual fund", "amc"],
}


class NewsRSSProvider:
    name = "news"

    def __init__(self, config: Any = None):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        prov = self.config.get("providers.news", {}) or {}
        self.enabled = bool(prov.get("enabled", True))
        self.feeds: list[str] = list(prov.get("rss_feeds", []))
        self.timeout = float(prov.get("timeout_seconds", 20))
        self.log = logging.getLogger("mirofish.providers.news")

    @property
    def available(self) -> bool:
        return self.enabled and bool(self.feeds)

    def unavailable_reason(self) -> str:
        if not self.enabled:
            return "disabled in settings.yaml"
        if not self.feeds:
            return "no rss_feeds configured"
        return "available"

    def live_ok(self, as_of: date | None) -> bool:
        """RSS feeds only serve the last few days; there is no history."""
        if as_of is None:
            return True
        return is_live_as_of(as_of, live_window_days(self.config))

    async def fetch(
        self,
        lookback_hours: int = 72,
        limit: int = 60,
        as_of: date | None = None,
    ) -> list[NewsArticle]:
        """Recent articles, point-in-time safe.

        With `as_of` older than the live window (default 3 days) this raises
        ProviderUnavailable instead of returning today's headlines. Otherwise
        the lookback is measured back from the END of `as_of`, articles dated
        after `as_of` are dropped, and undated articles are kept only when
        `as_of` is today.
        """
        if as_of is not None and not self.live_ok(as_of):
            raise ProviderUnavailable(
                self.name,
                live_only_reason("RSS news", as_of, live_window_days(self.config)),
            )
        results = await asyncio.gather(
            *(self._fetch_feed(url) for url in self.feeds), return_exceptions=True
        )

        articles: list[NewsArticle] = []
        for url, result in zip(self.feeds, results, strict=True):
            if isinstance(result, Exception):
                self.log.warning("feed failed %s: %s", url, result)
                continue
            articles.extend(result)

        # as_of=None means "live": anchor on today so the old behaviour holds.
        recent = filter_articles(articles, as_of or date.today(), lookback_hours)

        # de-duplicate on normalised title
        seen: set[str] = set()
        unique: list[NewsArticle] = []
        for a in recent:
            key = re.sub(r"\W+", "", a.title.lower())[:80]
            if key in seen:
                continue
            seen.add(key)
            unique.append(a)

        unique.sort(key=lambda a: a.published_at or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        return unique[:limit]

    async def _fetch_feed(self, url: str) -> list[NewsArticle]:
        import httpx

        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
            resp = await client.get(
                url, headers={"User-Agent": "Mozilla/5.0 (compatible; MiroFish/0.1)"}
            )
            resp.raise_for_status()
            raw = resp.text

        return await asyncio.to_thread(self._parse_feed, raw, url)

    def _parse_feed(self, raw: str, source_url: str) -> list[NewsArticle]:
        try:
            import feedparser
        except ImportError:
            self.log.warning("feedparser not installed; skipping %s", source_url)
            return []

        parsed = feedparser.parse(raw)
        source = parsed.feed.get("title", source_url) if parsed.feed else source_url

        out: list[NewsArticle] = []
        for entry in parsed.entries:
            title = (entry.get("title") or "").strip()
            if not title:
                continue
            published = None
            if entry.get("published_parsed"):
                try:
                    published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                except (TypeError, ValueError):
                    published = None

            summary = re.sub(r"<[^>]+>", "", entry.get("summary", "") or "").strip()
            out.append(
                NewsArticle(
                    title=title,
                    summary=summary[:600] or None,
                    url=entry.get("link"),
                    source=source,
                    published_at=published,
                    sectors=tag_sectors(f"{title} {summary}"),
                )
            )
        return out


def tag_sectors(text: str) -> list[str]:
    lowered = text.lower()
    return sorted(
        sector
        for sector, keywords in _SECTOR_KEYWORDS.items()
        if any(kw in lowered for kw in keywords)
    )
