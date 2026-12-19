"""Lightweight HTTP helpers. Only the Google News RSS fetch is "live" --
everything else in this project needs site-specific scraping infra that
isn't built here (see config/sources.yaml)."""
import random
import urllib.parse
import xml.etree.ElementTree as ET

import requests

USER_AGENT = "Mozilla/5.0 (compatible; ForensicAgent/1.0; +https://example.com/bot)"
TIMEOUT = 8


def fetch_google_news(company_name: str, max_items: int = 8) -> list:
    """Best-effort live fetch of recent news headlines via Google News RSS.
    Returns [] on any failure so callers can fall back to simulated data."""
    try:
        query = urllib.parse.quote(f"{company_name} India")
        url = f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        items = []
        for item in root.findall(".//item")[:max_items]:
            title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            pub_date = item.findtext("pubDate") or ""
            source_el = item.find("source")
            source = source_el.text if source_el is not None else "Google News"
            items.append({
                "article_title": title,
                "article_date": pub_date,
                "article_url": link,
                "news_source": source,
            })
        return items
    except Exception:
        return []


def simulate_news(company_name: str, fiscal_year: int, rng: random.Random, risk: float) -> list:
    headlines_clean = [
        f"{company_name} reports steady quarterly performance",
        f"{company_name} announces new product/capacity expansion",
        f"Analysts maintain coverage on {company_name}",
        f"{company_name} Q results in line with estimates",
    ]
    headlines_risky = [
        f"{company_name} shares fall on governance concerns",
        f"Auditor exit raises questions at {company_name}",
        f"{company_name} promoter pledge climbs sharply",
        f"Regulatory scrutiny reported at {company_name}",
    ]
    pool = headlines_risky if risk > 0.6 else headlines_clean
    n = rng.randint(2, 4)
    items = []
    for i in range(n):
        items.append({
            "article_title": rng.choice(pool),
            "article_date": f"{fiscal_year}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
            "article_url": "https://news.example.com/simulated",
            "news_source": rng.choice(["Moneycontrol", "Business Standard", "Economic Times", "LiveMint"]),
        })
    return items
