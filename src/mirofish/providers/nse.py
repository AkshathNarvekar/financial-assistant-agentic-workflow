"""NSE adapter - indices, India VIX, advance/decline.

Honest status: NSE publishes no official public API. The endpoints below are the
public website's internal JSON routes; they require a session cookie primed from
the homepage, they are rate-limited, and they change without notice. This
provider therefore treats failure as normal and degrades cleanly.

For production use, point NSE_BASE_URL at your own proxy or swap in a licensed
vendor (Kite Connect, Trendlyne, Tijori). The rest of the system is unaffected
because it only depends on this class's method signatures.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from mirofish.core.exceptions import ProviderError
from mirofish.providers.base import BaseProvider
from mirofish.providers.cache import get_cache
from mirofish.providers.pit import is_live_as_of, live_only_reason, live_window_days

log = logging.getLogger(__name__)


class NSEProvider(BaseProvider):
    name = "nse"
    requires_key = False
    key_env_var = "NSE_API_KEY"

    def __init__(self, config: Any = None):
        super().__init__(config)
        self.base_url = (
            self.config.secret("NSE_BASE_URL") or "https://www.nseindia.com"
        ).rstrip("/")
        self.cache = get_cache(self.config)
        self._cookies: dict[str, str] = {}

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": f"{self.base_url}/",
        }

    async def _prime_session(self) -> None:
        """NSE rejects API calls without a cookie from the homepage first."""
        if self._cookies:
            return
        import httpx

        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as c:
                resp = await c.get(self.base_url, headers=self._headers())
                self._cookies = dict(resp.cookies)
        except Exception as exc:  # noqa: BLE001
            self.log.debug("could not prime NSE session: %s", exc)

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        import httpx

        self.ensure_available()
        await self._prime_session()
        await self.limiter.acquire()

        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=True, cookies=self._cookies
            ) as client:
                resp = await client.get(url, params=params, headers=self._headers())
            if resp.status_code != 200:
                self.breaker.record_failure()
                raise ProviderError(self.name, f"{resp.status_code} on {path}", resp.status_code)
            self.breaker.record_success()
            return resp.json()
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.breaker.record_failure()
            raise ProviderError(self.name, f"{path}: {exc}") from exc

    # -- point-in-time guard ---------------------------------------------------
    def live_ok(self, as_of: date | None, what: str = "NSE snapshot") -> bool:
        """Every NSE endpoint here is a LIVE SNAPSHOT with no history.

        Pass the run's `as_of`: for one older than the live window (default 3
        days) this returns False and the caller must treat the data as missing.
        `as_of=None` means "live use" and is allowed (back-compat).
        """
        if as_of is None:
            return True
        window = live_window_days(self.config)
        if is_live_as_of(as_of, window):
            return True
        self.log.warning(live_only_reason(what, as_of, window))
        return False

    # -- public methods ------------------------------------------------------
    async def fetch_india_vix(self, as_of: date | None = None) -> dict[str, float] | None:
        if not self.live_ok(as_of, "NSE India VIX"):
            return None
        cached = self.cache.get("ohlcv", "nse:vix")
        if cached is not None:
            return cached
        payload = await self._get("api/allIndices")
        for row in (payload or {}).get("data", []):
            if "VIX" in str(row.get("index", "")).upper():
                out = {
                    "last": float(row.get("last", 0.0)),
                    "change_pct": float(row.get("percentChange", 0.0)),
                }
                self.cache.set("ohlcv", "nse:vix", out)
                return out
        return None

    async def fetch_all_indices(self, as_of: date | None = None) -> list[dict[str, Any]]:
        if not self.live_ok(as_of, "NSE index snapshot"):
            return []
        cached = self.cache.get("ohlcv", "nse:indices")
        if cached is not None:
            return cached
        payload = await self._get("api/allIndices")
        rows = (payload or {}).get("data", [])
        self.cache.set("ohlcv", "nse:indices", rows)
        return rows

    async def fetch_advance_decline(self, as_of: date | None = None) -> dict[str, int] | None:
        """Advance/decline for the broad market, from the index snapshot.

        LIVE SNAPSHOT: pass `as_of` so historical runs get None, not today's A/D.
        """
        rows = await self.fetch_all_indices(as_of)
        for row in rows:
            if str(row.get("index", "")).upper() in {"NIFTY 500", "NIFTY TOTAL MARKET"}:
                adv = row.get("advances")
                dec = row.get("declines")
                unch = row.get("unchanged")
                if adv is not None and dec is not None:
                    return {
                        "advances": int(adv),
                        "declines": int(dec),
                        "unchanged": int(unch or 0),
                    }
        return None

    async def fetch_index_constituents(
        self, index_name: str, as_of: date | None = None
    ) -> list[str]:
        """CURRENT constituents only (survivorship bias for any past as_of)."""
        if not self.live_ok(as_of, "NSE index constituents"):
            return []
        cache_key = f"nse:constituents:{index_name}"
        cached = self.cache.get("fundamentals", cache_key)
        if cached is not None:
            return cached
        payload = await self._get("api/equity-stockIndices", {"index": index_name})
        symbols = [
            str(r["symbol"])
            for r in (payload or {}).get("data", [])
            if r.get("symbol") and not str(r["symbol"]).startswith("NIFTY")
        ]
        self.cache.set("fundamentals", cache_key, symbols)
        return symbols

    async def fetch_corporate_announcements(
        self, days: int = 7, as_of: date | None = None
    ) -> list[dict[str, Any]]:
        """Latest announcements (live snapshot)."""
        if not self.live_ok(as_of, "NSE corporate announcements"):
            return []
        payload = await self._get(
            "api/corporate-announcements", {"index": "equities"}
        )
        return payload if isinstance(payload, list) else []

    async def fetch_fii_dii_activity(self, as_of: date | None = None) -> dict[str, float] | None:
        """FII/DII cash-market flows - the primary input to Agent [16].

        LIVE SNAPSHOT (latest session only): None for an `as_of` outside the
        live window rather than today's flows stamped on a past date.
        """
        if not self.live_ok(as_of, "NSE FII/DII flows"):
            return None
        try:
            payload = await self._get("api/fiidiiTradeReact")
        except ProviderError:
            return None
        out: dict[str, float] = {}
        for row in payload or []:
            category = str(row.get("category", "")).upper()
            net = row.get("netValue")
            if net is None:
                continue
            try:
                if "FII" in category or "FPI" in category:
                    out["fii_net"] = float(net)
                elif "DII" in category:
                    out["dii_net"] = float(net)
            except (TypeError, ValueError):
                continue
        return out or None
