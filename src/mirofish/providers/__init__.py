"""Data providers. Every external dependency is isolated behind one of these."""

from __future__ import annotations

from typing import Any

from mirofish.providers.base import BaseProvider, CircuitBreaker, RateLimiter
from mirofish.providers.cache import FileCache, get_cache
from mirofish.providers.fmp import FMPProvider
from mirofish.providers.local_history import LocalHistoryProvider
from mirofish.providers.mospi import MOSPIProvider
from mirofish.providers.news_rss import NewsRSSProvider
from mirofish.providers.nse import NSEProvider
from mirofish.providers.rbi import RBIProvider

__all__ = [
    "BaseProvider", "RateLimiter", "CircuitBreaker",
    "FileCache", "get_cache",
    "FMPProvider", "NSEProvider", "RBIProvider", "MOSPIProvider",
    "NewsRSSProvider", "LocalHistoryProvider",
    "build_providers", "health_report",
]


def build_providers(config: Any = None) -> dict[str, Any]:
    """Instantiate every provider once, shared across agents in a run."""
    return {
        "fmp": FMPProvider(config),
        "nse": NSEProvider(config),
        "rbi": RBIProvider(config),
        "mospi": MOSPIProvider(config),
        "news": NewsRSSProvider(config),
        "local_history": LocalHistoryProvider(config),
    }


def health_report(config: Any = None) -> list[dict[str, Any]]:
    """What `mirofish doctor` prints - exactly which sources are live."""
    rows: list[dict[str, Any]] = []
    for name, provider in build_providers(config).items():
        rows.append(
            {
                "provider": name,
                "available": bool(getattr(provider, "available", False)),
                "reason": getattr(provider, "unavailable_reason", lambda: "n/a")(),
            }
        )
    return rows
