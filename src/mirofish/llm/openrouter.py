"""OpenRouter transport (OpenAI-compatible chat completions over httpx).

Kept separate from `gemini_client.py` so the transport can be tested with an
`httpx.MockTransport` and so the key handling lives in one small place:

  * the key is only ever placed in the `Authorization` header;
  * every error message that leaves this module passes through `redact()`;
  * nothing here logs request headers or bodies.

Cost: OpenRouter reports `usage.cost` (USD credits) on every non-streaming
response. When it is missing the caller estimates from configured per-1M prices.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel

from mirofish.core.exceptions import LLMError

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-4o-mini"

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
#: hash(api key) -> reason, for keys the provider rejected (401/403) or whose account has no credit (402) in this process.
_DEAD: dict[int, str] = {}
_KEY_PATTERN = re.compile(r"sk-or-[A-Za-z0-9_\-]{6,}")


def redact(text: str, *secrets: str | None) -> str:
    """Remove any known secret (and anything shaped like an OpenRouter key)."""
    out = str(text)
    for s in secrets:
        if s and len(s) >= 4:
            out = out.replace(s, "***")
    return _KEY_PATTERN.sub("***", out)


@dataclass
class OpenRouterResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None  # None = not reported


class OpenRouterTransport:
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        max_retries: int = 2,
        backoff_seconds: float = 2.0,
        referer: str | None = None,
        title: str | None = "MiroFish",
        response_format: str = "json_object",   # json_object | json_schema | none
        http_transport: Any = None,             # httpx transport, for tests
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))
        self.backoff_seconds = backoff_seconds
        self.referer = referer
        self.title = title
        self.response_format = response_format
        self._http_transport = http_transport
        self._sleep = sleep

    # -- request construction ----------------------------------------------
    def build_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self.referer:
            headers["HTTP-Referer"] = self.referer
        if self.title:
            headers["X-Title"] = self.title
        return headers

    def build_body(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        temperature: float,
        max_tokens: int,
        use_response_format: bool = True,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if schema is not None and use_response_format and self.response_format != "none":
            if self.response_format == "json_schema":
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "strict": False,
                        "schema": schema.model_json_schema(),
                    },
                }
            else:
                # Valid JSON syntax only; schema_instructions() in the prompt and
                # parse_into() afterwards enforce the actual schema.
                body["response_format"] = {"type": "json_object"}
        return body

    # -- call ----------------------------------------------------------------
    async def complete(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        temperature: float,
        max_tokens: int,
    ) -> OpenRouterResult:
        import httpx

        dead = _DEAD.get(hash(self._api_key))
        if dead:  # a rejected key or an empty account will not recover mid-run: fail at once, no network
            raise LLMError(dead)
        url = f"{self.base_url}/chat/completions"
        use_rf = True
        degraded = False
        last_err = "no attempt made"

        attempt = 0
        while attempt <= self.max_retries:
            body = self.build_body(prompt, system, schema, temperature, max_tokens, use_rf)
            retry_after: float | None = None
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, transport=self._http_transport
                ) as client:
                    resp = await client.post(url, json=body, headers=self.build_headers())
            except httpx.TimeoutException:
                last_err = f"timed out after {self.timeout}s"
            except httpx.TransportError as exc:
                last_err = f"transport error: {type(exc).__name__}"
            else:
                status = resp.status_code
                if status == 200:
                    parsed = self._parse(resp)
                    if isinstance(parsed, OpenRouterResult):
                        return parsed
                    last_err, retryable = parsed
                    if not retryable:
                        raise LLMError(f"OpenRouter: {last_err}")
                elif status in (401, 403):
                    msg = f"OpenRouter {status}: key rejected or not permitted"
                    _DEAD[hash(self._api_key)] = msg
                    raise LLMError(msg)
                elif status == 402:
                    msg = "OpenRouter 402: insufficient credits; top up at openrouter.ai/credits"
                    _DEAD[hash(self._api_key)] = msg
                    raise LLMError(msg)
                elif (
                    status == 400 and use_rf and schema is not None
                    and not degraded and self._mentions_format(resp)
                ):
                    # Model does not support response_format: retry once without it.
                    log.warning("OpenRouter model %s rejected response_format; retrying without", self.model)
                    use_rf = False
                    degraded = True
                    continue
                elif status in _RETRYABLE_STATUS:
                    last_err = f"{status}: {redact(resp.text[:200], self._api_key)}"
                    retry_after = _retry_after(resp)
                else:
                    raise LLMError(
                        f"OpenRouter {status}: {redact(resp.text[:300], self._api_key)}"
                    )

            attempt += 1
            if attempt <= self.max_retries:
                wait = retry_after if retry_after is not None else self.backoff_seconds * (2 ** (attempt - 1))
                log.warning("OpenRouter call failed (%s); retry %d/%d in %.1fs",
                            redact(last_err, self._api_key), attempt, self.max_retries, wait)
                await self._sleep(min(wait, 60.0))

        raise LLMError(
            f"OpenRouter failed after {self.max_retries + 1} attempts: "
            f"{redact(last_err, self._api_key)}"
        )

    @staticmethod
    def _mentions_format(resp: Any) -> bool:
        t = resp.text.lower()
        return any(k in t for k in ("response_format", "json_object", "json_schema", "structured"))

    def _parse(self, resp: Any) -> OpenRouterResult | tuple[str, bool]:
        """Return a result, or (message, retryable) for an in-body error."""
        try:
            payload = resp.json()
        except ValueError:
            return "response was not JSON", True
        if not isinstance(payload, dict):
            return "unexpected response shape", False
        err = payload.get("error")
        if err:
            code = err.get("code") if isinstance(err, dict) else None
            msg = err.get("message") if isinstance(err, dict) else str(err)
            retryable = isinstance(code, int) and code in _RETRYABLE_STATUS
            return f"{code}: {redact(str(msg)[:200], self._api_key)}", retryable
        choices = payload.get("choices") or []
        choice = choices[0] if choices else {}
        if isinstance(choice, dict) and choice.get("error"):
            return f"upstream error: {redact(str(choice['error'])[:200], self._api_key)}", True
        message = choice.get("message") if isinstance(choice, dict) else None
        text = (message or {}).get("content")
        if not text:
            finish = choice.get("finish_reason") if isinstance(choice, dict) else None
            return f"returned no text (finish_reason={finish})", False
        usage = payload.get("usage") or {}
        cost = usage.get("cost")
        return OpenRouterResult(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
        )


def _retry_after(resp: Any) -> float | None:
    raw = resp.headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None
