"""Provider base: rate limiting, retries, and a circuit breaker.

Every external data source subclasses this. The circuit breaker matters more
than it looks: NSE and RBI endpoints fail in bursts, and without a breaker a
single bad afternoon turns into 200 sequential timeouts and a 20-minute run.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from mirofish.core.exceptions import ProviderError, ProviderUnavailable, RateLimited

log = logging.getLogger(__name__)


class RateLimiter:
    """Simple async token bucket."""

    def __init__(self, per_minute: int):
        self.capacity = max(per_minute, 1)
        self.tokens = float(self.capacity)
        self.refill_rate = self.capacity / 60.0
        self.updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            self.tokens = min(
                self.capacity, self.tokens + (now - self.updated) * self.refill_rate
            )
            self.updated = now
            if self.tokens < 1.0:
                wait = (1.0 - self.tokens) / self.refill_rate
                log.debug("rate limit: sleeping %.2fs", wait)
                await asyncio.sleep(wait)
                self.tokens = 0.0
                self.updated = time.monotonic()
            else:
                self.tokens -= 1.0


class CircuitBreaker:
    """Open after `threshold` consecutive failures; half-open after `reset_after`."""

    def __init__(self, threshold: int = 5, reset_after: float = 120.0):
        self.threshold = threshold
        self.reset_after = reset_after
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self.opened_at is None:
            return False
        if time.monotonic() - self.opened_at >= self.reset_after:
            self.opened_at = None
            self.failures = 0
            return False
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold and self.opened_at is None:
            self.opened_at = time.monotonic()
            log.warning("circuit opened after %d consecutive failures", self.failures)


class BaseProvider:
    """Shared HTTP behaviour for all data providers."""

    name: str = "base"
    requires_key: bool = False
    key_env_var: str | None = None

    def __init__(self, config: Any = None):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        prov = self.config.get(f"providers.{self.name}", {}) or {}
        self.enabled = bool(prov.get("enabled", True))
        self.timeout = float(prov.get("timeout_seconds", 20))
        self.limiter = RateLimiter(int(prov.get("rate_limit_per_minute", 60)))
        self.breaker = CircuitBreaker()
        self.api_key = (
            self.config.secret(self.key_env_var) if self.key_env_var else None
        )
        self.log = logging.getLogger(f"mirofish.providers.{self.name}")

    # -- availability --------------------------------------------------------
    @property
    def available(self) -> bool:
        if not self.enabled:
            return False
        if self.requires_key and not self.api_key:
            return False
        return not self.breaker.is_open

    def unavailable_reason(self) -> str:
        if not self.enabled:
            return "disabled in settings.yaml"
        if self.requires_key and not self.api_key:
            return f"{self.key_env_var} not set"
        if self.breaker.is_open:
            return "circuit breaker open"
        return "available"

    def ensure_available(self) -> None:
        if not self.available:
            raise ProviderUnavailable(self.name, self.unavailable_reason())

    # -- HTTP ----------------------------------------------------------------
    async def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        retries: int = 2,
    ) -> Any:
        import httpx

        self.ensure_available()
        await self.limiter.acquire()

        default_headers = {
            "User-Agent": "Mozilla/5.0 (compatible; MiroFish/0.1; research)",
            "Accept": "application/json, text/plain, */*",
        }
        if headers:
            default_headers.update(headers)

        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, follow_redirects=True
                ) as client:
                    resp = await client.get(url, params=params, headers=default_headers)

                if resp.status_code == 429:
                    raise RateLimited(self.name, "429 Too Many Requests", 429)
                if resp.status_code >= 500:
                    raise ProviderError(
                        self.name, f"server error {resp.status_code}", resp.status_code
                    )
                if resp.status_code >= 400:
                    self.breaker.record_failure()
                    raise ProviderError(
                        self.name,
                        f"{resp.status_code}: {resp.text[:200]}",
                        resp.status_code,
                    )

                self.breaker.record_success()
                return resp.json()

            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                self.breaker.record_failure()
                if attempt < retries:
                    backoff = 2.0**attempt
                    self.log.debug("retry %d after %.1fs (%s)", attempt + 1, backoff, exc)
                    await asyncio.sleep(backoff)

        raise ProviderError(self.name, f"failed after {retries + 1} attempts: {last_exc}")

    async def health_check(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "enabled": self.enabled,
            "available": self.available,
            "reason": self.unavailable_reason(),
            "has_key": bool(self.api_key) if self.requires_key else None,
        }
