"""Financial Modeling Prep adapter.

Coverage caveat, documented because it will be asked about: FMP is a global-first
vendor. NSE equities are reachable via the ".NS" suffix for OHLCV and
fundamentals, but Indian corporate actions (especially buybacks) and NSE index
constituents are thin-to-absent. Anything FMP cannot serve is delegated to
providers/nse.py or falls back to the local 20yr store. See docs/data_sources.md.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime
from typing import Any

from mirofish.contracts.events import CorporateEvent, EventType
from mirofish.contracts.market import OHLCVBar, SymbolSeries
from mirofish.core.exceptions import ProviderError, RateLimited
from mirofish.providers.base import BaseProvider
from mirofish.providers.cache import get_cache
from mirofish.providers.pit import filter_dated_rows, today

STABLE_BASE_URL = "https://financialmodelingprep.com/stable"

#: Phrases FMP uses when a plan, quota or endpoint tier is exhausted.
_LIMIT_PHRASES = ("limit reach", "upgrade", "exceed", "daily limit", "bandwidth")
_AUTH_PHRASES = ("invalid api key", "invalid apikey", "api key is missing")
_KEY_QS = re.compile(r"(apikey=)[^&\s\"']+", re.IGNORECASE)


class _RedactApiKey(logging.Filter):
    """httpx logs every request URL at INFO, and FMP takes the key as `?apikey=`.
    Blank it before the record reaches any handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        if "apikey=" in msg.lower():
            record.msg, record.args = _KEY_QS.sub(r"***", msg), ()
        return True


_httpx_log = logging.getLogger("httpx")
if not any(isinstance(f, _RedactApiKey) for f in _httpx_log.filters):
    _httpx_log.addFilter(_RedactApiKey())


class FMPPlanLimit(ProviderError):
    """The FMP plan cannot serve this request.

    scope == "quota":      account-wide limit reached (daily/bandwidth/"limit reach");
                           callers should stop making requests.
    scope == "restricted": this endpoint/symbol/exchange is not in the plan
                           (HTTP 402/403 'premium' or 'subscription'); other symbols
                           may still work.
    """

    def __init__(self, message: str, scope: str = "quota", status_code: int | None = None):
        self.scope = scope
        super().__init__("fmp", message, status_code)


class FMPAuthError(ProviderError):
    """Missing or invalid FMP_API_KEY."""


def _clean(text: str, key: str | None) -> str:
    out = _KEY_QS.sub(r"\1***", str(text))
    if key and len(key) >= 4:
        out = out.replace(key, "***")
    return out


class FMPProvider(BaseProvider):
    name = "fmp"
    requires_key = True
    key_env_var = "FMP_API_KEY"

    def __init__(self, config: Any = None):
        super().__init__(config)
        self.base_url = (
            self.config.secret("FMP_BASE_URL")
            or "https://financialmodelingprep.com/api"
        ).rstrip("/")
        self.stable_url = (
            self.config.get("providers.fmp.stable_base_url", STABLE_BASE_URL) or STABLE_BASE_URL
        ).rstrip("/")
        self.suffix = self.config.get("providers.fmp.ticker_suffix", ".NS")
        self.cache = get_cache(self.config)
        #: Test hooks.
        self._http_transport: Any = None
        self._sleep = asyncio.sleep
        self.requests_made = 0
        #: Set once a quota-type limit is seen; later calls fail fast without a request.
        self.quota_exhausted: str | None = None

    def _sym(self, symbol: str) -> str:
        if symbol.startswith("^") or symbol.endswith(self.suffix):
            return symbol
        return f"{symbol}{self.suffix}"

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """Single entry point. Paths starting with "stable/" go to the stable API
        (plan-limit aware); everything else is the legacy v3/v4 API, kept for the
        earnings/fundamentals callers."""
        if path.startswith("stable/"):
            return await self._stable_get(path[len("stable/"):], params)
        params = dict(params or {})
        params["apikey"] = self.api_key
        url = f"{self.base_url}/{path.lstrip('/')}"
        return await self.get_json(url, params=params)

    # -- stable API transport --------------------------------------------------
    @staticmethod
    def _classify(status: int, text: str) -> str | None:
        """Return 'quota' | 'restricted' | 'auth' | None for an error response."""
        low = text.lower()
        if status == 401 or any(p in low for p in _AUTH_PHRASES):
            return "auth"
        if any(p in low for p in _LIMIT_PHRASES):
            return "quota"
        if status in (402, 403):
            return "restricted"
        return None

    async def _stable_get(
        self, path: str, params: dict[str, Any] | None = None, retries: int = 2
    ) -> Any:
        """GET {stable}/{path}?apikey=... with polite pacing and plan-limit handling.

        Raises FMPPlanLimit (stop / skip cleanly), FMPAuthError, RateLimited
        (plain 429 that outlived the retries) or ProviderError.
        """
        import httpx

        self.ensure_available()
        if self.quota_exhausted:
            raise FMPPlanLimit(self.quota_exhausted, "quota")
        q = dict(params or {})
        q["apikey"] = self.api_key
        url = f"{self.stable_url}/{path.lstrip('/')}"
        headers = {"Accept": "application/json", "User-Agent": "MiroFish/0.1 (research)"}
        last = "no attempt"

        for attempt in range(retries + 1):
            await self.limiter.acquire()
            self.requests_made += 1
            wait: float | None = None
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, follow_redirects=True, transport=self._http_transport
                ) as client:
                    resp = await client.get(url, params=q, headers=headers)
            except httpx.TransportError as exc:
                last = f"transport error: {type(exc).__name__}"
            else:
                status, text = resp.status_code, resp.text
                kind = (
                    self._classify(status, text)
                    if (status >= 400 or _looks_like_error(text)) else None
                )
                if kind == "auth":
                    raise FMPAuthError(self.name, "FMP rejected the API key (check FMP_API_KEY)", status)
                if kind == "quota":
                    msg = (f"FMP plan limit reached ({status}): {_clean(text[:160], self.api_key)}. "
                           "Stopping; upgrade the plan or wait for the quota to reset.")
                    self.quota_exhausted = msg
                    raise FMPPlanLimit(msg, "quota", status)
                if kind == "restricted":
                    raise FMPPlanLimit(
                        f"not covered by the FMP plan ({status}): {_clean(text[:160], self.api_key)}",
                        "restricted", status,
                    )
                if status == 429:
                    last = "429 Too Many Requests"
                    try:
                        wait = float(resp.headers.get("retry-after", ""))
                    except ValueError:
                        wait = None
                elif status >= 500:
                    last = f"server error {status}"
                elif status >= 400:
                    raise ProviderError(self.name, f"{status}: {_clean(text[:160], self.api_key)}", status)
                else:
                    if _looks_like_error(text):
                        raise ProviderError(self.name, f"error response: {_clean(text[:160], self.api_key)}", status)
                    try:
                        return resp.json()
                    except ValueError:
                        last = "response was not JSON"
            if attempt < retries:
                await self._sleep(min(wait if wait is not None else 2.0 * (2 ** attempt), 60.0))

        if last.startswith("429"):
            raise RateLimited(self.name, f"429 after {retries + 1} attempts", 429)
        raise ProviderError(self.name, f"failed after {retries + 1} attempts: {last}")

    # -- OHLCV ---------------------------------------------------------------
    async def fetch_eod_rows(
        self, symbol: str, start: date | None = None, end: date | None = None
    ) -> list[dict[str, Any]]:
        """Split-adjusted daily bars, oldest first, as plain dicts
        (date, open, high, low, close, volume). Stable endpoint
        `historical-price-eod/full`. Empty list when FMP has nothing for the symbol."""
        params: dict[str, Any] = {"symbol": self._sym(symbol)}
        if start:
            params["from"] = start.isoformat()
        if end:
            params["to"] = end.isoformat()
        payload = await self._stable_get("historical-price-eod/full", params)
        out: list[dict[str, Any]] = []
        for row in _rows(payload):
            try:
                d = datetime.strptime(str(row["date"])[:10], "%Y-%m-%d").date()
                out.append({
                    "date": d,
                    "open": float(row["open"]), "high": float(row["high"]),
                    "low": float(row["low"]), "close": float(row["close"]),
                    "volume": float(row.get("volume") or 0.0),
                })
            except (KeyError, TypeError, ValueError):
                continue
        if end is not None:
            out = [r for r in out if r["date"] <= end]   # never trust the vendor `to`
        out.sort(key=lambda r: r["date"])
        return out

    async def fetch_ohlcv(
        self, symbol: str, start: date | None = None, end: date | None = None
    ) -> SymbolSeries:
        cache_key = f"fmp:ohlcv:{symbol}:{start}:{end}"
        cached = self.cache.get("ohlcv", cache_key)
        if cached is not None:
            return SymbolSeries.model_validate(cached)

        rows = await self.fetch_eod_rows(symbol, start, end)
        if not rows:
            raise ProviderError(self.name, f"no OHLCV returned for {symbol}")
        bars = [
            OHLCVBar(symbol=symbol, d=r["date"], open=r["open"], high=r["high"],
                     low=r["low"], close=r["close"], volume=r["volume"])
            for r in rows
        ]
        series = SymbolSeries(symbol=symbol, bars=bars)
        self.cache.set("ohlcv", cache_key, series.model_dump(mode="json"))
        return series

    async def fetch_profile(self, symbol: str) -> dict[str, Any] | None:
        """Company profile (sector, industry, exchange, name). Cached 24h
        (`fundamentals` category). Snapshot data: not point-in-time."""
        key = f"fmp:profile:{self._sym(symbol)}"
        cached = self.cache.get("fundamentals", key)
        if cached is not None:
            return cached or None
        rows = _rows(await self._stable_get("profile", {"symbol": self._sym(symbol)}))
        prof = rows[0] if rows else None
        self.cache.set("fundamentals", key, prof or {})
        return prof

    async def fetch_quote(self, symbol: str) -> dict[str, Any] | None:
        """LIVE SNAPSHOT ONLY - has no `as_of`; never use for a historical run."""
        rows = _rows(await self._stable_get("quote", {"symbol": self._sym(symbol)}))
        return rows[0] if rows else None

    # -- corporate events ----------------------------------------------------
    async def fetch_earnings_calendar(
        self, start: date, end: date, as_of: date | None = None
    ) -> list[CorporateEvent]:
        """Earnings rows in [start, end].

        `as_of` (default today) decides what is knowable: `is_upcoming` is
        `date > as_of`, and for rows dated after `as_of` the reported figures
        (actual EPS / revenue) are blanked - they did not exist on `as_of`.
        Scheduled dates beyond `as_of` are only trustworthy for a live
        `as_of`; callers running historically should pass `end <= as_of`.
        """
        as_of = as_of or today()
        cache_key = f"fmp:earnings:{start}:{end}"
        cached = self.cache.get("fundamentals", cache_key)
        if cached is None:
            cached = await self._get(
                "v3/earning_calendar", {"from": start.isoformat(), "to": end.isoformat()}
            )
            self.cache.set("fundamentals", cache_key, cached)

        events: list[CorporateEvent] = []
        for row in cached or []:
            sym = str(row.get("symbol", ""))
            if not sym.endswith(self.suffix):
                continue
            try:
                d = datetime.strptime(row["date"], "%Y-%m-%d").date()
            except (KeyError, ValueError):
                continue
            future = d > as_of
            events.append(
                CorporateEvent(
                    symbol=sym.replace(self.suffix, ""),
                    event_type=EventType.EARNINGS,
                    event_date=d,
                    is_upcoming=future,
                    eps_actual=None if future else _f(row.get("eps")),
                    eps_estimate=_f(row.get("epsEstimated")),
                    revenue_actual=None if future else _f(row.get("revenue")),
                    revenue_estimate=_f(row.get("revenueEstimated")),
                )
            )
        return events

    async def fetch_dividends(
        self, symbol: str, as_of: date | None = None
    ) -> list[CorporateEvent]:
        """Dividend rows dated on/before `as_of` (default today)."""
        as_of = as_of or today()
        payload = await self._get(
            f"v3/historical-price-full/stock_dividend/{self._sym(symbol)}"
        )
        out: list[CorporateEvent] = []
        for row in filter_dated_rows((payload or {}).get("historical", []), as_of):
            try:
                out.append(
                    CorporateEvent(
                        symbol=symbol,
                        event_type=EventType.DIVIDEND,
                        event_date=datetime.strptime(row["date"], "%Y-%m-%d").date(),
                        dividend_amount=_f(row.get("dividend")),
                    )
                )
            except (KeyError, ValueError):
                continue
        return out

    async def fetch_splits(
        self, symbol: str, as_of: date | None = None
    ) -> list[CorporateEvent]:
        """Split rows dated on/before `as_of` (default today)."""
        as_of = as_of or today()
        payload = await self._get(
            f"v3/historical-price-full/stock_split/{self._sym(symbol)}"
        )
        out: list[CorporateEvent] = []
        for row in filter_dated_rows((payload or {}).get("historical", []), as_of):
            try:
                num, den = row.get("numerator"), row.get("denominator")
                out.append(
                    CorporateEvent(
                        symbol=symbol,
                        event_type=EventType.SPLIT,
                        event_date=datetime.strptime(row["date"], "%Y-%m-%d").date(),
                        split_ratio=f"{num}:{den}" if num and den else row.get("label"),
                    )
                )
            except (KeyError, ValueError):
                continue
        return out

    # -- fundamentals / macro-ish -------------------------------------------
    async def fetch_key_metrics(
        self, symbol: str, limit: int = 8, as_of: date | None = None
    ) -> list[dict[str, Any]]:
        """Quarterly key metrics. With `as_of`, only periods whose results had
        been published by then (period end + 60d reporting lag) are returned.
        Without `as_of` the rows are unfiltered (live use only)."""
        payload = await self._get(
            f"v3/key-metrics/{self._sym(symbol)}",
            {"limit": limit if as_of is None else max(limit, 40), "period": "quarter"},
        )
        rows = payload if isinstance(payload, list) else []
        if as_of is not None:
            rows = filter_dated_rows(rows, as_of, lag_days=60)[:limit]
        return rows

    async def fetch_income_statement(
        self, symbol: str, limit: int = 8, as_of: date | None = None
    ) -> list[dict[str, Any]]:
        """Quarterly income statements, filtered by filing date when `as_of` given."""
        payload = await self._get(
            f"v3/income-statement/{self._sym(symbol)}",
            {"limit": limit if as_of is None else max(limit, 40), "period": "quarter"},
        )
        rows = payload if isinstance(payload, list) else []
        if as_of is not None:
            keys = ("fillingDate", "filingDate", "acceptedDate")
            if rows and all(any(r.get(k) for k in keys) for r in rows):
                rows = filter_dated_rows(rows, as_of, keys=keys)
            else:
                rows = filter_dated_rows(rows, as_of, lag_days=60)
            rows = rows[:limit]
        return rows

    # -- institutional ownership ---------------------------------------------
    async def fetch_institutional_ownership(
        self, symbol: str, as_of: date | None = None
    ) -> list[dict[str, Any]]:
        """Quarter-by-quarter institutional ownership percentage, oldest first.

        Uses FMP's v4 `institutional-ownership/symbol-ownership-percent`
        endpoint. This is gated on a paid FMP plan tier - on a free/starter
        key it will typically return an empty list or a 403, which the caller
        must treat as "unavailable," not "zero institutional interest." Never
        fabricate a value when this comes back empty.
        """
        payload = await self._get(
            "v4/institutional-ownership/symbol-ownership-percent",
            {"symbol": self._sym(symbol), "includeCurrentQuarter": "true"},
        )
        rows = payload if isinstance(payload, list) else []
        if as_of is not None:
            # 13F-style filings land ~45 days after quarter end.
            rows = filter_dated_rows(rows, as_of, lag_days=45)
        # FMP returns newest-first; normalise to oldest-first for trend math.
        return list(reversed(rows))

    async def fetch_fx(
        self, pair: str = "USDINR", as_of: date | None = None
    ) -> list[tuple[date, float]]:
        """Daily closes up to and including `as_of` (default today), oldest first."""
        as_of = as_of or today()
        payload = await self._get(
            "stable/historical-price-eod/full", {"symbol": pair, "to": as_of.isoformat()}
        )
        rows = _rows(payload)
        rows = list(reversed(sorted(rows, key=lambda r: str(r.get("date", "")))))   # newest first
        out: list[tuple[date, float]] = []
        for row in reversed(rows):
            try:
                d = datetime.strptime(row["date"], "%Y-%m-%d").date()
                if d > as_of:      # never trust the vendor `to`
                    continue
                out.append((d, float(row["close"])))
            except (KeyError, TypeError, ValueError):
                continue
        return out


def _rows(payload: Any) -> list[dict[str, Any]]:
    """FMP returns a bare list on the stable API and {"historical": [...]} on v3."""
    if isinstance(payload, dict):
        payload = payload.get("historical", [])
    return [r for r in payload if isinstance(r, dict)] if isinstance(payload, list) else []


def _looks_like_error(text: str) -> bool:
    """A 200 response whose body is an error object ({"Error Message": ...})."""
    t = text.lstrip()[:200].lower()
    return t.startswith("{") and ("error message" in t or '"error"' in t)


def _f(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
