"""Financial Modeling Prep client: the one live data source this deployment
has. Implements caching (by request hash, with TTL), retry/backoff, and
client-side throttling per Section 33's rate-limiting requirement.

Never fabricates data: any non-200 response or empty payload is surfaced as
None so callers can render "Data unavailable -- manual verification
required" instead of silently treating missing data as zero/clean.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import requests
import yaml
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

load_dotenv()

with open("config/settings.yaml") as f:
    _SETTINGS = yaml.safe_load(f)

API_BASE = "https://financialmodelingprep.com/api/v3"
CACHE_DIR = Path(_SETTINGS["cache"]["directory"])
CACHE_TTL_SECONDS = _SETTINGS["cache"]["ttl_hours"] * 3600
TIMEOUT = _SETTINGS["http"]["request_timeout_seconds"]
MIN_INTERVAL = _SETTINGS["http"]["min_request_interval_seconds"]

_last_request_ts = 0.0


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=_SETTINGS["http"]["max_retries"],
        backoff_factor=_SETTINGS["http"]["backoff_factor"],
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


_SESSION = _session()


def _cache_key(endpoint: str, params: dict) -> str:
    raw = endpoint + json.dumps(params, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _throttle() -> None:
    global _last_request_ts
    elapsed = time.time() - _last_request_ts
    if elapsed < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - elapsed)
    _last_request_ts = time.time()


def _get(endpoint: str, params: Optional[dict] = None) -> Optional[Any]:
    """Returns parsed JSON, or None on failure/empty. Caches successful
    non-empty responses to disk keyed by request hash with a TTL."""
    params = dict(params or {})
    api_key = os.environ.get("FMP_API_KEY")
    if not api_key:
        return None

    cache_key = _cache_key(endpoint, params)
    cache_file = _cache_path(cache_key)
    if cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < CACHE_TTL_SECONDS:
            try:
                return json.loads(cache_file.read_text())["data"]
            except (json.JSONDecodeError, KeyError):
                pass

    params["apikey"] = api_key
    _throttle()
    try:
        resp = _SESSION.get(f"{API_BASE}/{endpoint}", params=params, timeout=TIMEOUT)
    except requests.RequestException:
        return None

    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    if data in (None, [], {}):
        return None
    if isinstance(data, dict) and ("Error Message" in data or "error" in data):
        return None

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({
        "retrieved_at": time.time(),
        "endpoint": endpoint,
        "params": {k: v for k, v in params.items() if k != "apikey"},
        "data": data,
    }))
    return data


def source_url(endpoint: str, symbol: str) -> str:
    return f"https://financialmodelingprep.com/financial-statements/{symbol}"


def search(query: str, limit: int = 10) -> Optional[list[dict]]:
    return _get("search", {"query": query, "limit": limit})


def profile(symbol: str) -> Optional[dict]:
    data = _get("profile", {"symbol": symbol}) or _get(f"profile/{symbol}")
    return data[0] if data else None


def income_statement(symbol: str, period: str = "annual", limit: int = 6) -> Optional[list[dict]]:
    return _get(f"income-statement/{symbol}", {"period": period, "limit": limit})


def balance_sheet(symbol: str, period: str = "annual", limit: int = 6) -> Optional[list[dict]]:
    return _get(f"balance-sheet-statement/{symbol}", {"period": period, "limit": limit})


def cash_flow(symbol: str, period: str = "annual", limit: int = 6) -> Optional[list[dict]]:
    return _get(f"cash-flow-statement/{symbol}", {"period": period, "limit": limit})


def ratios(symbol: str, period: str = "annual", limit: int = 6) -> Optional[list[dict]]:
    return _get(f"ratios/{symbol}", {"period": period, "limit": limit})


def key_metrics(symbol: str, period: str = "annual", limit: int = 6) -> Optional[list[dict]]:
    return _get(f"key-metrics/{symbol}", {"period": period, "limit": limit})


def financial_growth(symbol: str, period: str = "annual", limit: int = 6) -> Optional[list[dict]]:
    return _get(f"financial-growth/{symbol}", {"period": period, "limit": limit})


def key_executives(symbol: str) -> Optional[list[dict]]:
    return _get(f"key-executives/{symbol}")


def historical_price(symbol: str, days: int = 260) -> Optional[list[dict]]:
    data = _get(f"historical-price-full/{symbol}", {"timeseries": days})
    if not data:
        return None
    return data.get("historical")
