"""
pipeline/news_ingestion.py
===========================
Phase 2c — Stage 1: Real News Ingestion Infrastructure.

Pulls real news headlines for a given stock ticker from Google News RSS,
deduplicates syndicated articles, and filters entity collisions.

No API key required — uses Google News RSS which is freely accessible.

Design Decisions
----------------
- Source: Google News RSS (query-driven, no auth, no rate-limit in normal use).
- Deduplication: Jaccard similarity on headline word sets (>= 0.70 = duplicate).
- Entity Filter: Headline must contain at least one of the ticker's known name
  aliases to reject off-topic hits (e.g. "Reliance Power" when querying
  "Reliance Industries").
- Cache: Results written to data/news_cache/<TICKER>_<YYYY-MM-DD>.json so the
  blind replay can reproduce results offline without re-fetching.

Usage
-----
    from pipeline.news_ingestion import fetch_headlines
    headlines = fetch_headlines("RELIANCE", "2024-01-15", max_articles=20)
    # returns [{"title": ..., "published": ..., "source": ...}, ...]
"""

import os
import json
import re
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta


NEWS_CACHE_DIR = os.path.join("data", "news_cache")
os.makedirs(NEWS_CACHE_DIR, exist_ok=True)


# ── Ticker → Company Name Aliases ────────────────────────────────────────────
# These aliases are used for entity filtering. Any headline that doesn't mention
# at least one alias is discarded as a name-collision hit.
TICKER_ALIASES = {
    "RELIANCE":    ["Reliance Industries", "RIL", "Jio", "Mukesh Ambani"],
    "TATAMOTORS":  ["Tata Motors", "JLR", "Jaguar Land Rover"],
    "TCS":         ["TCS", "Tata Consultancy"],
    "INFY":        ["Infosys", "Infy"],
    "HDFCBANK":    ["HDFC Bank", "HDFC"],
    "ICICIBANK":   ["ICICI Bank", "ICICI"],
    "WIPRO":       ["Wipro"],
    "SBIN":        ["State Bank", "SBI"],
    "ADANIENT":    ["Adani Enterprises", "Adani", "Gautam Adani"],
    "ADANIPORTS":  ["Adani Ports", "APSEZ"],
    "BAJFINANCE":  ["Bajaj Finance", "Bajaj Fin"],
    "KOTAKBANK":   ["Kotak Mahindra", "Kotak Bank", "Kotak"],
    "AXISBANK":    ["Axis Bank"],
    "ITC":         ["ITC Limited", "ITC Ltd"],
    "LT":          ["Larsen & Toubro", "L&T", "Larsen"],
    "SUNPHARMA":   ["Sun Pharma", "Sun Pharmaceutical"],
    "DRREDDY":     ["Dr Reddy", "Dr. Reddy"],
    "ONGC":        ["ONGC", "Oil and Natural Gas"],
    "POWERGRID":   ["Power Grid", "PGCIL"],
    "TATASTEEL":   ["Tata Steel"],
}

GNEWS_RSS_TEMPLATE = (
    "https://news.google.com/rss/search?"
    "q={query}&hl=en-IN&gl=IN&ceid=IN:en"
)


def _jaccard_similarity(a: str, b: str) -> float:
    """Word-set Jaccard similarity between two strings."""
    set_a = set(re.sub(r"[^a-z0-9 ]", "", a.lower()).split())
    set_b = set(re.sub(r"[^a-z0-9 ]", "", b.lower()).split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _deduplicate(articles: list, threshold: float = 0.70) -> list:
    """
    Remove syndicated duplicate headlines.
    Two articles are considered duplicates if Jaccard(title_a, title_b) >= threshold.
    Keeps the first occurrence (typically the most-prominent outlet).
    """
    unique = []
    for article in articles:
        title = article.get("title", "")
        is_dup = any(_jaccard_similarity(title, u["title"]) >= threshold for u in unique)
        if not is_dup:
            unique.append(article)
    return unique


def _passes_entity_filter(title: str, ticker: str) -> bool:
    """
    Returns True if at least one known alias for the ticker appears in the title.
    Prevents name-collision hits (e.g. 'Reliance Power' polluting 'Reliance Industries' results).
    """
    aliases = TICKER_ALIASES.get(ticker, [ticker])
    title_lower = title.lower()
    return any(alias.lower() in title_lower for alias in aliases)


def _cache_path(ticker: str, date_str: str) -> str:
    return os.path.join(NEWS_CACHE_DIR, f"{ticker}_{date_str}.json")


def _load_from_cache(ticker: str, date_str: str):
    path = _cache_path(ticker, date_str)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _save_to_cache(ticker: str, date_str: str, articles: list):
    path = _cache_path(ticker, date_str)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)


def fetch_headlines(
    ticker: str,
    date_str: str,
    max_articles: int = 20,
    use_cache: bool = True,
    verbose: bool = False,
) -> list:
    """
    Fetch deduplicated, entity-filtered news headlines for a given stock
    and date.

    Parameters
    ----------
    ticker      : NSE ticker symbol (e.g. "RELIANCE", "TATAMOTORS")
    date_str    : ISO date string "YYYY-MM-DD" representing the trading day.
    max_articles: Maximum number of articles to return after deduplication.
    use_cache   : If True, returns cached results when available (avoids re-fetch).
    verbose     : Print debug info.

    Returns
    -------
    List of dicts with keys: title, published, source.
    Returns [] if no headlines found or fetch fails.
    """
    if use_cache:
        cached = _load_from_cache(ticker, date_str)
        if cached is not None:
            if verbose:
                print(f"  [cache hit] {ticker} {date_str}: {len(cached)} articles")
            return cached

    # Build the RSS query: company full name + ticker + sector keywords,
    # bracketed to the requested trading day using Google News' before:/after:
    # date operators (day-granularity only). Window widened to +/-3 days
    # (was +/-1/+2) because 2022-2023 mid/small-cap coverage is thin enough
    # that a tight 3-day window was starving the entity filter down to 0-1
    # articles on many days.
    aliases = TICKER_ALIASES.get(ticker, [ticker])
    primary = aliases[0]

    target_date = datetime.strptime(date_str, "%Y-%m-%d")
    after_date  = (target_date - timedelta(days=3)).strftime("%Y-%m-%d")
    before_date = (target_date + timedelta(days=3)).strftime("%Y-%m-%d")

    query = urllib.parse.quote(
        f'"{primary}" NSE India stock after:{after_date} before:{before_date}'
    )

    url = GNEWS_RSS_TEMPLATE.format(query=query)

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (FinAssist-Mini Research)"}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            raw = response.read().decode("utf-8", errors="replace")
    except Exception as e:
        if verbose:
            print(f"  [fetch error] {ticker} {date_str}: {e}")
        return []

    # Parse RSS XML
    articles = []
    try:
        root = ET.fromstring(raw)
        channel = root.find("channel")
        if channel is None:
            return []
        for item in channel.findall("item"):
            title_el = item.find("title")
            pub_el   = item.find("pubDate")
            src_el   = item.find("source")

            title     = title_el.text if title_el is not None else ""
            published = pub_el.text   if pub_el   is not None else ""
            source    = src_el.text   if src_el   is not None else "Unknown"

            # Strip Google News redirect text artifacts
            title = re.sub(r"\s*-\s*[^-]+$", "", title).strip()

            if not title:
                continue

            articles.append({
                "title":     title,
                "published": published,
                "source":    source,
            })
    except ET.ParseError as e:
        if verbose:
            print(f"  [parse error] {ticker}: {e}")
        return []

    # Entity filter: reject headlines that don't mention the company
    raw_count = len(articles)
    articles = [a for a in articles if _passes_entity_filter(a["title"], ticker)]
    post_entity_count = len(articles)

    # Deduplication
    articles = _deduplicate(articles)

    if verbose:
        print(f"  [pipeline] {ticker} {date_str}: raw={raw_count} "
              f"-> post_entity_filter={post_entity_count} -> post_dedup={len(articles)}")

    # Cap to max_articles
    articles = articles[:max_articles]

    if verbose:
        print(f"  [fetched] {ticker} {date_str}: {len(articles)} articles after dedup/filter")

    # Cache for offline replay
    _save_to_cache(ticker, date_str, articles)

    # Polite delay to avoid hammering Google
    time.sleep(1.5)

    return articles


def get_headlines_as_strings(ticker: str, date_str: str, **kwargs) -> list:
    """
    Convenience wrapper: returns just a flat list of headline strings
    for passing directly into evaluate_news_sentiment().
    """
    articles = fetch_headlines(ticker, date_str, **kwargs)
    return [a["title"] for a in articles]