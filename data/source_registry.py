"""Loads config/sources.yaml and builds provenance dicts / dynamic official
URLs for companies. Nothing here hard-codes a single company's URL -- the
NSE/BSE/SEBI links are always built from a symbol/ISIN/company name passed
in at call time.
"""
from __future__ import annotations

import urllib.parse
from functools import lru_cache
from typing import Any, Optional

import yaml

CONFIG_PATH = "config/sources.yaml"


@lru_cache(maxsize=1)
def load_sources() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)["sources"]


def get_source(key: str) -> dict:
    sources = load_sources()
    if key not in sources:
        raise KeyError(f"Unknown source key: {key}")
    return sources[key]


def is_implemented(key: str) -> bool:
    return bool(get_source(key).get("implemented", False))


def build_manual_verification_link(source_key: str, company_name: str, symbol: str = "",
                                    isin: str = "") -> dict:
    """Best-effort official search/filing URL for a source that isn't
    programmatically wired up yet. Never a fabricated document link --
    always the exchange/regulator's own search or landing page."""
    src = get_source(source_key)
    q = urllib.parse.quote(company_name)

    url = None
    if source_key == "nse":
        url = src["base_urls"]["corporate_filings"]
    elif source_key == "bse":
        url = src["base_urls"]["corporate_announcements"]
    elif source_key == "sebi":
        url = src["base_urls"]["orders"]
    elif source_key == "mca":
        url = src["base_urls"]["company_master"]
    elif source_key == "company":
        url = f"https://www.google.com/search?q={q}+investor+relations+annual+report"
    elif source_key == "rating_agency":
        url = f"https://www.google.com/search?q={q}+credit+rating+CRISIL+CARE+India+Ratings"
    else:
        url = None

    return {
        "source_key": source_key,
        "source_name": src["name"],
        "source_type": src["type"],
        "tier": src["tier"],
        "url": url,
        "status": "authentication_required" if src.get("note", "").find("authenticated") >= 0 else "data_unavailable",
        "label": f"Open {src['name']} ↗" if url else None,
    }


def fmp_provenance(document_title: str, document_date: str = "", page: Optional[str] = None,
                    url: Optional[str] = None) -> dict:
    src = get_source("fmp")
    return {
        "source_key": "fmp",
        "source_name": src["name"],
        "source_type": src["type"],
        "tier": src["tier"],
        "document_title": document_title,
        "document_date": document_date,
        "url": url,
        "page": page,
        "label": "Open FMP data ↗" if url else None,
        "derived_notice": src["note"],
    }
