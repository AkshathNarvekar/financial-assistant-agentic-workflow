"""LLM client with structured-output enforcement and an automatic fallback.

Five backends, one interface:

  * **openrouter** - OpenRouter (OpenAI-compatible) via `OPENROUTER_API_KEY`;
                    see `llm/openrouter.py`. Model from `MIROFISH_LLM_MODEL`,
                    `OPENROUTER_MODEL` or `llm.openrouter.model`.

  * **vertex**    - Vertex AI via a Google Cloud service account (google-genai
                    SDK, `vertexai=True`). Use when you have a service account
                    JSON key and a GCP project.
  * **aistudio**  - Google AI Studio via a plain `GEMINI_API_KEY`, over the
                    google-generativeai SDK or raw REST.
  * **mistral**   - Mistral's "La Plateforme" via `MISTRAL_API_KEY`. Uses the
                    OpenAI-compatible chat completions endpoint at Mistral's
                    base URL (no separate SDK dependency needed - the `openai`
                    package already in use just gets pointed at a different
                    base_url). Current default primary: Gemini's free tier
                    kept hitting an unusably low per-project daily quota
                    (~20 requests/day) on unlinked-billing projects, while
                    Mistral's free "Experiment" tier gives ~1B tokens/month.
  * **openai**    - OpenAI via `OPENAI_API_KEY`. Used as the PRIMARY only if
                    explicitly configured `llm.backend: openai`; otherwise it
                    is the automatic FALLBACK when the primary backend fails
                    on a call (quota, transient error, region issue).

Provider choice: env `MIROFISH_LLM_PROVIDER` (else `llm.backend`) is one of
gemini | openrouter | openai | auto (plus the legacy vertex | aistudio | mistral).
`auto` takes the first provider that has credentials, in `llm.provider_order`
(default gemini, openrouter, openai); Mistral is never auto-selected. If the
primary call raises (transport/auth/quota), the next keyed provider among
openrouter and openai gets one try before the agent sees a failure. With no
credentials at all `available` is False and agents use their rule-based
fallbacks (`describe()` says "offline"). The telemetry records which backend actually
answered, so a run that quietly failed over is never mistaken for one that
didn't.

Either way `structured()` returns a validated Pydantic model or raises -
agents never see which backend served the call.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from mirofish.core.exceptions import LLMError, SchemaViolation
from mirofish.llm.schema_guard import (
    parse_into,
    repair_prompt,
    schema_instructions,
    to_gemini_schema,
)
from mirofish.llm.openrouter import (
    DEFAULT_BASE_URL as _OR_BASE_URL,
    DEFAULT_MODEL as _OR_MODEL,
    OpenRouterTransport,
    redact,
)
from mirofish.llm.token_budget import Usage, estimate_tokens

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_REST_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

#: Scope required for Vertex AI calls with a service account.
_VERTEX_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

# Process-wide throttle state for the AI Studio backend. Free-tier keys can be
# capped as low as 5 requests/minute, and the orchestrator runs several
# LLM-backed agents concurrently within a wave - without this, a run bursts
# straight into a 429 on the second or third call. Shared across every
# GeminiClient instance in the process (one asyncio event loop per run), not
# per-instance, since the rate limit is per API key, not per agent.
_aistudio_lock = asyncio.Lock()
_aistudio_last_call_monotonic: float = 0.0


class GeminiClient:
    def __init__(
        self,
        config: Any = None,
        model: str | None = None,
        temperature: float = 0.2,
    ):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        self.temperature = temperature
        self.max_output_tokens = int(self.config.get("llm.max_output_tokens", 2048))
        self.timeout = float(self.config.get("llm.request_timeout_seconds", 60))
        self.price_in = float(self.config.get("llm.price_per_1m_input", 0.10))
        self.price_out = float(self.config.get("llm.price_per_1m_output", 0.40))

        # --- credentials -----------------------------------------------------
        self.api_key = self.config.secret("GEMINI_API_KEY")
        self.openai_api_key = self.config.secret("OPENAI_API_KEY")
        self.openai_model = (
            self.config.secret("OPENAI_MODEL")
            or self.config.get("llm.openai.model", "gpt-4o-mini")
        )
        self.fallback_enabled = bool(
            self.config.get("llm.fallback_enabled", self.config.get("llm.fallback_to_openai", True))
        )

        self.openrouter_api_key = self.config.secret("OPENROUTER_API_KEY")
        self.openrouter_model = (
            self.config.secret("OPENROUTER_MODEL")
            or self.config.get("llm.openrouter.model", _OR_MODEL)
        )
        self.openrouter_base_url = self.config.get("llm.openrouter.base_url", _OR_BASE_URL)
        #: Test hook: an httpx transport (e.g. MockTransport) and a sleep function.
        self._http_transport: Any = None
        self._sleep = asyncio.sleep
        self.provider_order = [
            str(p).lower()
            for p in (self.config.get("llm.provider_order") or ["gemini", "openrouter", "openai"])
        ]
        self.requested_provider = str(
            self.config.secret("MIROFISH_LLM_PROVIDER")
            or self.config.get("llm.backend", "auto")
        ).strip().lower()
        self.model_override = self.config.secret("MIROFISH_LLM_MODEL")

        self.mistral_api_key = self.config.secret("MISTRAL_API_KEY")
        self.mistral_model = (
            self.config.secret("MISTRAL_MODEL")
            or self.config.get("llm.mistral.model", "ministral-3b-2512")
        )
        self.mistral_base_url = self.config.get(
            "llm.mistral.base_url", "https://api.mistral.ai/v1"
        )

        sa_path = (
            self.config.secret("VERTEX_SERVICE_ACCOUNT_FILE")
            or self.config.secret("GOOGLE_APPLICATION_CREDENTIALS")
            or self.config.get("llm.vertex.service_account_file")
        )
        self.service_account_file = self._resolve_path(sa_path)
        self.project = (
            self.config.secret("VERTEX_PROJECT")
            or self.config.secret("GOOGLE_CLOUD_PROJECT")
            or self.config.get("llm.vertex.project")
        )
        self.location = (
            self.config.secret("VERTEX_LOCATION")
            or self.config.secret("GOOGLE_CLOUD_LOCATION")
            or self.config.get("llm.vertex.location", "asia-south1")
        )

        # --- backend selection ----------------------------------------------
        self.backend = self._select_backend(self.requested_provider)

        # Each backend publishes different model ids; pick the right default.
        if model:
            self.model = model
        elif self.model_override:
            # MIROFISH_LLM_MODEL applies to the primary provider only.
            self.model = self.model_override
        elif self.backend == "vertex":
            self.model = self.config.get("llm.vertex.model", "gemini-1.5-flash-002")
        elif self.backend == "mistral":
            self.model = self.mistral_model
        elif self.backend == "openai":
            self.model = self.openai_model
        elif self.backend == "openrouter":
            self.model = self.openrouter_model
        else:
            self.model = self.config.get("llm.model", "gemini-2.0-flash")
        # Keep the per-provider model attributes in step with the effective model.
        if self.backend == "openrouter":
            self.openrouter_model = self.model
        elif self.backend == "openai":
            self.openai_model = self.model

        self._sdk = None
        self._vertex_client = None

    # -- setup ---------------------------------------------------------------
    def _resolve_path(self, raw: str | None) -> Path | None:
        if not raw:
            return None
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = (self.config.root / p).resolve()
        return p

    def _has_gemini(self) -> bool:
        return bool(
            self.api_key
            or (self.service_account_file and self.service_account_file.exists() and self.project)
        )

    def _has_provider(self, name: str) -> bool:
        if name in ("gemini", "google", "aistudio", "vertex"):
            return self._has_gemini()
        if name == "openrouter":
            return bool(self.openrouter_api_key)
        if name == "openai":
            return bool(self.openai_api_key)
        if name == "mistral":
            return bool(self.mistral_api_key)
        return False

    def _gemini_backend(self) -> str:
        has_vertex = bool(
            self.service_account_file
            and self.service_account_file.exists()
            and self.project
        )
        return "vertex" if has_vertex else "aistudio"

    def _select_backend(self, requested: str) -> str:
        if requested in ("gemini", "google"):
            return self._gemini_backend()
        if requested in ("openai", "openrouter", "aistudio"):
            return requested
        if requested == "mistral":
            if not self.mistral_api_key:
                log.warning(
                    "llm provider mistral selected but MISTRAL_API_KEY is not set; "
                    "reasoning agents fall back to rule-based logic unless another "
                    "provider key is set"
                )
            return "mistral"
        if requested == "vertex":
            if not (self.service_account_file and self.service_account_file.exists() and self.project):
                log.warning(
                    "llm provider vertex selected but service account file and/or "
                    "project are missing; reasoning agents fall back to rule-based "
                    "logic unless another provider key is set"
                )
            return "vertex"
        # auto: first provider with credentials, in the configured order.
        for name in self.provider_order:
            if self._has_provider(name):
                return self._gemini_backend() if name in ("gemini", "google") else name
        return self._gemini_backend()   # nothing configured: unavailable, offline

    def _fallback_backends(self) -> list[str]:
        """Other keyed OpenAI-compatible providers, in provider order."""
        if not self.fallback_enabled:
            return []
        out: list[str] = []
        for name in self.provider_order + ["openrouter", "openai"]:
            if name in ("openrouter", "openai") and name != self.backend and name not in out:
                if self._has_provider(name):
                    out.append(name)
        return out

    @property
    def available(self) -> bool:
        """True if EITHER the primary backend or the OpenAI fallback can serve."""
        return self._primary_available or bool(self._fallback_backends())

    @property
    def _primary_available(self) -> bool:
        if self.backend == "openai":
            return bool(self.openai_api_key)
        if self.backend == "openrouter":
            return bool(self.openrouter_api_key)
        if self.backend == "mistral":
            return bool(self.mistral_api_key)
        if self.backend == "vertex":
            return bool(
                self.service_account_file
                and self.service_account_file.exists()
                and self.project
            )
        return bool(self.api_key)

    def unavailable_reason(self) -> str:
        if self.available:
            return "available"
        if self.backend == "vertex" and self.requested_provider == "vertex":
            if not self.service_account_file:
                return "VERTEX_SERVICE_ACCOUNT_FILE not set (and no other LLM key)"
            if not self.service_account_file.exists():
                return f"service account file not found: {self.service_account_file}"
            return "VERTEX_PROJECT not set (and no other LLM key)"
        names = {
            "openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY",
            "mistral": "MISTRAL_API_KEY",
        }
        if self.requested_provider in names:
            return f"{names[self.requested_provider]} not set (and no other LLM key)"
        return (
            "no LLM key set (GEMINI_API_KEY, OPENROUTER_API_KEY or OPENAI_API_KEY): "
            "offline, rule-based agents only"
        )

    def describe(self) -> str:
        if not self.available:
            return f"offline ({self.unavailable_reason()})"
        if self.backend == "vertex":
            primary = f"vertex · {self.model} · {self.project}/{self.location}"
        elif self.backend == "openai":
            primary = f"openai · {self.openai_model}"
        elif self.backend == "openrouter":
            primary = f"openrouter · {self.openrouter_model}"
        elif self.backend == "mistral":
            primary = f"mistral · {self.mistral_model}"
        else:
            primary = f"aistudio · {self.model}"
        fb = self._fallback_backends()
        if fb and self._primary_available:
            primary += "  (fallback: " + ", ".join(
                f"{b} · {self.openrouter_model if b == 'openrouter' else self.openai_model}"
                for b in fb
            ) + ")"
        return primary

    def status(self) -> dict[str, Any]:
        """Small, key-free summary for telemetry and the CLI."""
        return {
            "provider": self.backend if self._primary_available else "offline",
            "model": self.model if self._primary_available else None,
            "available": self.available,
            "label": self.describe(),
        }

    # -- public API ----------------------------------------------------------
    async def structured(
        self,
        prompt: str,
        schema: type[T],
        system: str | None = None,
        max_retries: int = 2,
    ) -> tuple[T, Usage]:
        """Call the model and return validated structured output."""
        if not self.available:
            raise LLMError(self.unavailable_reason())

        usage = Usage()
        full_prompt = f"{prompt}\n\n{schema_instructions(schema)}"
        last_raw = ""
        last_error = ""

        for attempt in range(max_retries + 1):
            raw = await self._generate(
                full_prompt, system=system, schema=schema, usage=usage
            )
            last_raw = raw
            try:
                return parse_into(raw, schema), usage
            except SchemaViolation as exc:
                last_error = str(exc)
                log.warning(
                    "schema violation for %s (attempt %d/%d): %s",
                    schema.__name__, attempt + 1, max_retries + 1, last_error[:200],
                )
                if attempt < max_retries:
                    full_prompt = repair_prompt(schema, raw, last_error)

        raise SchemaViolation(
            schema.__name__,
            f"failed after {max_retries + 1} attempts: {last_error}",
            raw=last_raw,
        )

    async def text(self, prompt: str, system: str | None = None) -> tuple[str, Usage]:
        usage = Usage()
        out = await self._generate(prompt, system=system, schema=None, usage=usage)
        return out, usage

    # -- dispatch --------------------------------------------------------------
    async def _generate(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        usage: Usage,
    ) -> str:
        """Call the primary backend; fail over to OpenAI on error, once.

        `SchemaViolation` is NOT caught here - that is a model-quality problem
        the repair-prompt loop in `structured()` already handles, and retrying
        it against a different provider would just repeat the same failure
        with different wording. Only transport/auth/quota failures (`LLMError`)
        trigger the fallback.
        """
        try:
            return await self._generate_primary(prompt, system, schema, usage)
        except LLMError as exc:
            chain = self._fallback_backends()
            if not chain:
                raise
            last: LLMError = exc
            for alt in chain:
                log.warning(
                    "primary backend '%s' failed (%s); falling back to %s",
                    self.backend, self._safe(exc), alt,
                )
                try:
                    if alt == "openrouter":
                        return await self._generate_openrouter(
                            prompt, system, schema, usage, is_fallback=True
                        )
                    return await self._generate_openai(
                        prompt, system, schema, usage, is_fallback=True
                    )
                except LLMError as exc2:
                    last = exc2
            raise last

    def _safe(self, exc: Exception) -> str:
        return redact(
            str(exc), self.api_key, self.openai_api_key,
            self.openrouter_api_key, self.mistral_api_key,
        )

    async def _generate_primary(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        usage: Usage,
    ) -> str:
        if self.backend == "vertex":
            return await self._generate_vertex(prompt, system, schema, usage)
        if self.backend == "openai":
            return await self._generate_openai(prompt, system, schema, usage)
        if self.backend == "openrouter":
            return await self._generate_openrouter(prompt, system, schema, usage)
        if self.backend == "mistral":
            return await self._generate_mistral(prompt, system, schema, usage)
        await self._throttle_aistudio()
        try:
            return await self._generate_sdk(prompt, system, schema, usage)
        except ImportError:
            return await self._generate_rest(prompt, system, schema, usage)

    async def _throttle_aistudio(self) -> None:
        """Space out AI Studio calls to stay under a free-tier rate cap.

        Configured via `llm.aistudio_min_interval_seconds`. A value of 13s
        keeps a process under ~4.6 requests/minute, safely below a 5 RPM cap
        with margin for clock drift. Set to 0 to disable (e.g. on a paid key).
        """
        interval = float(self.config.get("llm.aistudio_min_interval_seconds", 0) or 0)
        if interval <= 0:
            return

        global _aistudio_last_call_monotonic
        import time

        async with _aistudio_lock:
            now = time.monotonic()
            wait = _aistudio_last_call_monotonic + interval - now
            if wait > 0:
                log.info("aistudio throttle: waiting %.1fs to stay under the free-tier rate cap", wait)
                await asyncio.sleep(wait)
            _aistudio_last_call_monotonic = time.monotonic()

    # -- Vertex AI -----------------------------------------------------------
    def _build_vertex_client(self):
        """Authenticate with the service account and return a google-genai client."""
        try:
            from google import genai
            from google.oauth2 import service_account
        except ImportError as exc:
            raise LLMError(
                "Vertex backend needs the google-genai SDK. Install with:\n"
                '    pip install -e ".[llm]"\n'
                "or: pip install google-genai google-auth"
            ) from exc

        if not self.service_account_file or not self.service_account_file.exists():
            raise LLMError(f"service account file not found: {self.service_account_file}")

        credentials = service_account.Credentials.from_service_account_file(
            str(self.service_account_file), scopes=_VERTEX_SCOPES
        )
        log.info(
            "Vertex AI client: project=%s location=%s model=%s",
            self.project, self.location, self.model,
        )
        return genai.Client(
            vertexai=True,
            project=self.project,
            location=self.location,
            credentials=credentials,
        )

    async def _generate_vertex(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        usage: Usage,
    ) -> str:
        from google.genai import types

        if self._vertex_client is None:
            self._vertex_client = await asyncio.to_thread(self._build_vertex_client)

        cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if system:
            cfg["system_instruction"] = system
        if schema is not None:
            # JSON mode. The schema is also spelled out in the prompt by
            # schema_instructions(), and parse_into() validates regardless - so a
            # rejected response_schema degrades rather than breaking the call.
            cfg["response_mime_type"] = "application/json"
            try:
                cfg["response_schema"] = to_gemini_schema(schema)
            except Exception as exc:  # noqa: BLE001
                log.debug("could not build Vertex response schema: %s", exc)

        def _call():
            return self._vertex_client.models.generate_content(
                model=self.model,
                contents=[{"role": "user", "parts": [{"text": prompt}]}],
                config=types.GenerateContentConfig(**cfg),
            )

        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(_call), timeout=self.timeout
            )
        except asyncio.TimeoutError as exc:
            raise LLMError(f"Vertex call timed out after {self.timeout}s") from exc
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Vertex generate_content failed: {exc}") from exc

        text = self._extract_vertex_text(response)
        self._record(usage, prompt, text, getattr(response, "usage_metadata", None), "vertex")
        return text

    @staticmethod
    def _extract_vertex_text(response: Any) -> str:
        direct = getattr(response, "text", None)
        if direct:
            return direct

        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            for part in getattr(content, "parts", None) or []:
                part_text = getattr(part, "text", None)
                if part_text:
                    return part_text

        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        raise LLMError(
            f"Vertex returned no text (finish_reason={finish}). "
            f"Check the model id is available in your region."
        )

    # -- AI Studio: SDK ------------------------------------------------------
    async def _generate_sdk(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        usage: Usage,
    ) -> str:
        import google.generativeai as genai  # raises ImportError -> REST fallback

        if self._sdk is None:
            genai.configure(api_key=self.api_key)
            self._sdk = genai

        gen_config: dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if schema is not None:
            gen_config["response_mime_type"] = "application/json"

        model = self._sdk.GenerativeModel(
            model_name=self.model,
            system_instruction=system,
            generation_config=gen_config,
        )

        response = await asyncio.to_thread(model.generate_content, prompt)
        text = getattr(response, "text", "") or ""
        self._record(usage, prompt, text, getattr(response, "usage_metadata", None), "aistudio")
        return text

    # -- AI Studio: REST -----------------------------------------------------
    async def _generate_rest(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        usage: Usage,
    ) -> str:
        import httpx

        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if schema is not None:
            body["generationConfig"]["responseMimeType"] = "application/json"
            try:
                body["generationConfig"]["responseSchema"] = to_gemini_schema(schema)
            except Exception as exc:  # noqa: BLE001
                log.debug("could not build Gemini response schema: %s", exc)

        url = _REST_URL.format(model=self.model)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                url, params={"key": self.api_key}, json=body,
                headers={"Content-Type": "application/json"},
            )
            if resp.status_code != 200:
                raise LLMError(f"Gemini REST {resp.status_code}: {resp.text[:400]}")
            payload = resp.json()

        try:
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as exc:
            finish = (payload.get("candidates") or [{}])[0].get("finishReason")
            raise LLMError(
                f"unexpected Gemini response (finishReason={finish}): "
                f"{json.dumps(payload)[:400]}"
            ) from exc

        self._record(usage, prompt, text, payload.get("usageMetadata"), "aistudio")
        return text

    # -- OpenAI (primary if backend=openai, else automatic fallback) --------
    async def _generate_openai(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        usage: Usage,
        is_fallback: bool = False,
    ) -> str:
        if not self.openai_api_key:
            raise LLMError("OPENAI_API_KEY not set")

        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise LLMError(
                'OpenAI backend needs the openai package. Install with:\n'
                '    pip install -e ".[llm]"\nor: pip install openai'
            ) from exc

        client = AsyncOpenAI(api_key=self.openai_api_key)

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.openai_model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        if schema is not None:
            # response_format=json_object guarantees valid JSON syntax; it does
            # NOT enforce our Pydantic schema, which is why the prompt still
            # carries schema_instructions() and parse_into() still validates -
            # the same contract every backend has to satisfy.
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(**kwargs), timeout=self.timeout
            )
        except asyncio.TimeoutError as exc:
            raise LLMError(f"OpenAI call timed out after {self.timeout}s") from exc
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"OpenAI chat.completions failed: {exc}") from exc

        choice = response.choices[0] if response.choices else None
        text = choice.message.content if choice and choice.message else None
        if not text:
            raise LLMError(
                f"OpenAI returned no text (finish_reason="
                f"{getattr(choice, 'finish_reason', None) if choice else None})"
            )

        usage_obj = getattr(response, "usage", None)
        meta = (
            {
                "promptTokenCount": getattr(usage_obj, "prompt_tokens", 0),
                "candidatesTokenCount": getattr(usage_obj, "completion_tokens", 0),
            }
            if usage_obj
            else None
        )
        self._record(usage, prompt, text, meta, "openai", is_fallback=is_fallback)
        return text

    # -- OpenRouter ------------------------------------------------------------
    async def _generate_openrouter(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        usage: Usage,
        is_fallback: bool = False,
    ) -> str:
        if not self.openrouter_api_key:
            raise LLMError("OPENROUTER_API_KEY not set")
        transport = OpenRouterTransport(
            api_key=self.openrouter_api_key,
            model=self.openrouter_model,
            base_url=self.openrouter_base_url,
            timeout=self.timeout,
            max_retries=int(self.config.get("llm.openrouter.max_retries", 2)),
            backoff_seconds=float(self.config.get("llm.openrouter.backoff_seconds", 2.0)),
            referer=self.config.secret("OPENROUTER_REFERER")
            or self.config.get("llm.openrouter.referer"),
            title=self.config.get("llm.openrouter.title", "MiroFish"),
            response_format=str(self.config.get("llm.openrouter.response_format", "json_object")),
            http_transport=self._http_transport,
            sleep=self._sleep,
        )
        result = await transport.complete(
            prompt, system, schema, self.temperature, self.max_output_tokens
        )
        in_tok = result.prompt_tokens or estimate_tokens(prompt)
        out_tok = result.completion_tokens or estimate_tokens(result.text)
        if result.cost_usd is not None:
            usage.add_reported_cost(
                in_tok, out_tok, result.cost_usd, "openrouter", is_fallback=is_fallback
            )
        else:
            # Cost not reported: estimate with the (deliberately conservative)
            # configured rates.
            usage.add_call(
                in_tok, out_tok,
                float(self.config.get("llm.openrouter.price_per_1m_input", 0.30)),
                float(self.config.get("llm.openrouter.price_per_1m_output", 1.20)),
                "openrouter", is_fallback,
            )
        return result.text

    # -- Mistral (La Plateforme) ----------------------------------------------
    async def _generate_mistral(
        self,
        prompt: str,
        system: str | None,
        schema: type[BaseModel] | None,
        usage: Usage,
        is_fallback: bool = False,
    ) -> str:
        """Mistral's chat completions API is OpenAI-compatible, so this reuses
        the `openai` package already in the dependency tree rather than
        adding a separate `mistralai` or `langchain` dependency - same call
        shape as `_generate_openai`, just pointed at Mistral's base_url.
        """
        if not self.mistral_api_key:
            raise LLMError("MISTRAL_API_KEY not set")

        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise LLMError(
                'Mistral backend reuses the openai package. Install with:\n'
                '    pip install -e ".[llm]"\nor: pip install openai'
            ) from exc

        client = AsyncOpenAI(api_key=self.mistral_api_key, base_url=self.mistral_base_url)

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.mistral_model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        if schema is not None:
            # Same contract as every other backend: this nudges valid JSON
            # syntax, schema_instructions() in the prompt plus parse_into()
            # afterwards do the actual Pydantic-schema enforcement.
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(**kwargs), timeout=self.timeout
            )
        except asyncio.TimeoutError as exc:
            raise LLMError(f"Mistral call timed out after {self.timeout}s") from exc
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Mistral chat.completions failed: {exc}") from exc

        choice = response.choices[0] if response.choices else None
        text = choice.message.content if choice and choice.message else None
        if not text:
            raise LLMError(
                f"Mistral returned no text (finish_reason="
                f"{getattr(choice, 'finish_reason', None) if choice else None})"
            )

        usage_obj = getattr(response, "usage", None)
        meta = (
            {
                "promptTokenCount": getattr(usage_obj, "prompt_tokens", 0),
                "candidatesTokenCount": getattr(usage_obj, "completion_tokens", 0),
            }
            if usage_obj
            else None
        )
        self._record(usage, prompt, text, meta, "mistral", is_fallback=is_fallback)
        return text

    # -- accounting ----------------------------------------------------------
    def _record(
        self,
        usage: Usage,
        prompt: str,
        output: str,
        meta: Any | None,
        backend: str,
        is_fallback: bool = False,
    ) -> None:
        in_tok = out_tok = 0
        if meta is not None:
            if isinstance(meta, dict):
                in_tok = int(meta.get("promptTokenCount", 0) or 0)
                out_tok = int(meta.get("candidatesTokenCount", 0) or 0)
            else:
                in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)

        if not in_tok:
            in_tok = estimate_tokens(prompt)
        if not out_tok:
            out_tok = estimate_tokens(output)

        # Each backend prices differently; using the configured Gemini rate
        # for a non-Gemini call would under/over-state cost. This is a
        # display estimate either way, so a per-backend illustrative rate is
        # preferable to a wrong one. On Mistral's free "Experiment" tier the
        # real cost is $0 regardless - this is just what it would cost on the
        # paid tier, for comparison.
        price_in = self.price_in
        price_out = self.price_out
        if backend == "openai":
            price_in = float(self.config.get("llm.openai.price_per_1m_input", 0.15))
            price_out = float(self.config.get("llm.openai.price_per_1m_output", 0.60))
        elif backend == "mistral":
            price_in = float(self.config.get("llm.mistral.price_per_1m_input", 0.04))
            price_out = float(self.config.get("llm.mistral.price_per_1m_output", 0.04))

        usage.add_call(in_tok, out_tok, price_in, price_out, backend, is_fallback)
