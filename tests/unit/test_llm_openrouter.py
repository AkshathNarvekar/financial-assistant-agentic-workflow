"""OpenRouter backend, provider selection and key hygiene - mocked transport only."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import BaseModel, Field

from mirofish.core.exceptions import LLMError, SchemaViolation
from mirofish.llm.gemini_client import GeminiClient
from mirofish.llm.openrouter import redact

SETTINGS = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / "config" / "settings.yaml").read_text(encoding="utf-8")
)
OR_KEY = "sk-or-v1-TESTKEY1234567890abcdef"
OAI_KEY = "sk-test-openai-0000111122223333"
GEM_KEY = "gem-test-key-9999888877776666"

_ENV_VARS = [
    "GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "MISTRAL_API_KEY",
    "MIROFISH_LLM_PROVIDER", "MIROFISH_LLM_MODEL", "OPENROUTER_MODEL", "OPENAI_MODEL",
    "OPENROUTER_REFERER", "VERTEX_SERVICE_ACCOUNT_FILE", "GOOGLE_APPLICATION_CREDENTIALS",
    "VERTEX_PROJECT", "GOOGLE_CLOUD_PROJECT", "MISTRAL_MODEL",
]


class StubConfig:
    """Real settings.yaml values, env-only secrets, no .env loading."""

    def __init__(self, overrides: dict | None = None):
        import copy
        import os

        self.settings = copy.deepcopy(SETTINGS)
        self.root = Path(__file__).resolve().parents[2]
        self._os = os
        for dotted, value in (overrides or {}).items():
            node = self.settings
            *parents, last = dotted.split(".")
            for p in parents:
                node = node.setdefault(p, {})
            node[last] = value

    def get(self, dotted, default=None):
        node = self.settings
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def secret(self, name):
        return self._os.environ.get(name) or None


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for v in _ENV_VARS:
        monkeypatch.delenv(v, raising=False)


class Out(BaseModel):
    verdict: str
    score: float = Field(ge=0.0, le=1.0)


def ok_payload(text='{"verdict": "hold", "score": 0.4}', cost=0.0001, usage=True):
    body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    if usage:
        body["usage"] = {"prompt_tokens": 120, "completion_tokens": 30}
        if cost is not None:
            body["usage"]["cost"] = cost
    return body


def make_client(handler, monkeypatch=None, **cfg):
    client = GeminiClient(StubConfig(cfg))
    client._http_transport = httpx.MockTransport(handler)
    client.sleeps = []

    async def fake_sleep(s):
        client.sleeps.append(s)

    client._sleep = fake_sleep
    return client


# -- request shape ---------------------------------------------------------------
async def test_request_shape_and_headers(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    monkeypatch.setenv("OPENROUTER_REFERER", "https://example.test")
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_payload())

    client = make_client(handler)
    assert client.backend == "openrouter"
    result, usage = await client.structured("Assess X.", Out, system="be precise")

    assert result.verdict == "hold"
    assert seen["url"] == "https://openrouter.ai/api/v1/chat/completions"
    h = seen["headers"]
    assert h["authorization"] == f"Bearer {OR_KEY}"
    assert h["http-referer"] == "https://example.test"
    assert h["x-title"] == "MiroFish"
    body = seen["body"]
    assert body["model"] == "openai/gpt-4o-mini"
    assert body["messages"][0] == {"role": "system", "content": "be precise"}
    assert body["messages"][1]["role"] == "user"
    assert "JSON Schema" in body["messages"][1]["content"]
    assert body["response_format"] == {"type": "json_object"}
    assert OR_KEY not in json.dumps(body)
    assert usage.last_backend == "openrouter" and usage.calls == 1


async def test_json_schema_mode(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_payload())

    client = make_client(handler, **{"llm.openrouter.response_format": "json_schema"})
    await client.structured("p", Out)
    rf = seen["body"]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["name"] == "Out"
    assert "verdict" in rf["json_schema"]["schema"]["properties"]


async def test_response_format_rejected_degrades_once(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    bodies = []

    def handler(request):
        b = json.loads(request.content)
        bodies.append(b)
        if "response_format" in b:
            return httpx.Response(400, json={"error": {"message": "response_format not supported"}})
        return httpx.Response(200, json=ok_payload())

    client = make_client(handler)
    result, _ = await client.structured("p", Out)
    assert result.score == 0.4
    assert len(bodies) == 2 and "response_format" not in bodies[1]


# -- key hygiene -------------------------------------------------------------------
async def test_key_never_leaks(monkeypatch, caplog):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    caplog.set_level(logging.DEBUG)

    def handler(request):
        # A hostile upstream that echoes the credential back in its error text.
        return httpx.Response(500, text=f"boom, saw Authorization: Bearer {OR_KEY}")

    client = make_client(handler)
    with pytest.raises(LLMError) as ei:
        await client.structured("p", Out)
    usage_repr = repr(client.status()) + client.describe()
    assert OR_KEY not in str(ei.value)
    assert OR_KEY not in caplog.text
    assert OR_KEY not in usage_repr
    assert "sk-or-" not in caplog.text


async def test_key_not_in_successful_run_artifacts(monkeypatch, caplog):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    caplog.set_level(logging.DEBUG)
    client = make_client(lambda r: httpx.Response(200, json=ok_payload()))
    result, usage = await client.structured("p", Out)
    blob = json.dumps(
        {"result": result.model_dump(), "usage": usage.__dict__, "status": client.status()}
    )
    assert OR_KEY not in blob and OR_KEY not in caplog.text


def test_redact_helper():
    assert OR_KEY not in redact(f"x {OR_KEY} y")
    assert "sk-or-abcdef123456" not in redact("token sk-or-abcdef123456 leaked")
    assert redact("plain", None, "") == "plain"


# -- structured-output repair ---------------------------------------------------------
async def test_schema_repair_path(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    prompts = []
    replies = iter(
        [
            ok_payload("Sure! here you go: {verdict: hold, score: 7}"),   # invalid
            ok_payload('```json\n{"verdict": "buy-side lean", "score": 0.7,}\n```'),  # repairable
        ]
    )

    def handler(request):
        prompts.append(json.loads(request.content)["messages"][-1]["content"])
        return httpx.Response(200, json=next(replies))

    client = make_client(handler)
    result, usage = await client.structured("p", Out)
    assert result.score == 0.7
    assert len(prompts) == 2
    assert "did not satisfy" in prompts[1]
    assert usage.calls == 2


async def test_schema_failure_raises(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    client = make_client(lambda r: httpx.Response(200, json=ok_payload("nonsense")))
    with pytest.raises(SchemaViolation):
        await client.structured("p", Out, max_retries=1)


# -- provider selection ---------------------------------------------------------------
def _backend(monkeypatch, env: dict, **cfg):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return GeminiClient(StubConfig(cfg))


def test_auto_order_gemini_first(monkeypatch):
    c = _backend(monkeypatch, {"GEMINI_API_KEY": GEM_KEY, "OPENROUTER_API_KEY": OR_KEY, "OPENAI_API_KEY": OAI_KEY},
                 **{"llm.provider_order": ["gemini", "openrouter", "openai"]})  # the shipped order puts openrouter first
    assert c.backend == "aistudio" and c.available
    assert c._fallback_backends() == ["openrouter", "openai"]


def test_auto_picks_openrouter_without_gemini(monkeypatch):
    c = _backend(monkeypatch, {"OPENROUTER_API_KEY": OR_KEY, "OPENAI_API_KEY": OAI_KEY})
    assert c.backend == "openrouter"
    assert c.model == "openai/gpt-4o-mini"
    assert c._fallback_backends() == ["openai"]


def test_auto_picks_openai_last(monkeypatch):
    c = _backend(monkeypatch, {"OPENAI_API_KEY": OAI_KEY})
    assert c.backend == "openai"


def test_env_provider_overrides_settings_and_order(monkeypatch):
    c = _backend(monkeypatch, {"MIROFISH_LLM_PROVIDER": "openai", "OPENROUTER_API_KEY": OR_KEY, "OPENAI_API_KEY": OAI_KEY})
    assert c.backend == "openai"
    c2 = _backend(monkeypatch, {"MIROFISH_LLM_PROVIDER": "openrouter"})
    assert c2.backend == "openrouter"


def test_custom_provider_order(monkeypatch):
    c = _backend(
        monkeypatch,
        {"GEMINI_API_KEY": GEM_KEY, "OPENROUTER_API_KEY": OR_KEY},
        **{"llm.provider_order": ["openrouter", "gemini", "openai"]},
    )
    assert c.backend == "openrouter"


def test_model_env_override_applies_to_primary(monkeypatch):
    c = _backend(monkeypatch, {"OPENROUTER_API_KEY": OR_KEY, "MIROFISH_LLM_MODEL": "google/gemini-2.5-flash"})
    assert c.model == "google/gemini-2.5-flash" and c.openrouter_model == "google/gemini-2.5-flash"
    assert "google/gemini-2.5-flash" in c.describe()


def test_mistral_never_auto_selected(monkeypatch):
    c = _backend(monkeypatch, {"MISTRAL_API_KEY": "mk-test-123456"})
    assert not c.available and c.backend != "mistral"


# -- no key -> offline --------------------------------------------------------------
async def test_no_key_is_offline_and_raises():
    client = GeminiClient(StubConfig())
    assert not client.available
    assert client.describe().startswith("offline")
    assert client.status()["provider"] == "offline"
    with pytest.raises(LLMError):
        await client.structured("p", Out)


# -- retries ----------------------------------------------------------------------------
async def test_rate_limit_retry_honours_retry_after(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, headers={"retry-after": "3"}, json={"error": {"message": "slow down"}})
        return httpx.Response(200, json=ok_payload())

    client = make_client(handler, **{"llm.openrouter.max_retries": 2})
    result, _ = await client.structured("p", Out)
    assert result.verdict == "hold"
    assert len(calls) == 3 and client.sleeps == [3.0, 3.0]


async def test_server_error_exhausts_retries(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, text="unavailable")

    client = make_client(handler, **{"llm.openrouter.max_retries": 2})
    with pytest.raises(LLMError, match="3 attempts"):
        await client.structured("p", Out)
    assert len(calls) == 3
    assert client.sleeps == [2.0, 4.0]


async def test_timeout_is_retried(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json=ok_payload())

    client = make_client(handler)
    await client.structured("p", Out)
    assert len(calls) == 2


@pytest.mark.parametrize("status,needle", [(401, "rejected"), (402, "credits")])
async def test_auth_and_credit_errors_not_retried(monkeypatch, status, needle):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, json={"error": {"message": "x"}})

    client = make_client(handler)
    with pytest.raises(LLMError, match=needle):
        await client.structured("p", Out)
    assert len(calls) == 1


async def test_in_body_error_with_200(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    replies = iter([{"error": {"code": 429, "message": "rate limited"}}, ok_payload()])
    client = make_client(lambda r: httpx.Response(200, json=next(replies)))
    result, _ = await client.structured("p", Out)
    assert result.verdict == "hold"


# -- cost accounting ----------------------------------------------------------------------
async def test_reported_cost_used(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    client = make_client(lambda r: httpx.Response(200, json=ok_payload(cost=0.0042)))
    _, usage = await client.structured("p", Out)
    assert usage.cost_usd == pytest.approx(0.0042)
    assert (usage.input_tokens, usage.output_tokens) == (120, 30)


async def test_unknown_cost_is_estimated_conservatively(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    client = make_client(lambda r: httpx.Response(200, json=ok_payload(cost=None)))
    _, usage = await client.structured("p", Out)
    expected = (120 * 0.30 + 30 * 1.20) / 1_000_000
    assert usage.cost_usd == pytest.approx(expected)
    # above gpt-4o-mini list price (0.15 / 0.60)
    assert usage.cost_usd > (120 * 0.15 + 30 * 0.60) / 1_000_000


async def test_missing_usage_estimates_tokens(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    client = make_client(lambda r: httpx.Response(200, json=ok_payload(usage=False)))
    _, usage = await client.structured("p", Out)
    assert usage.input_tokens > 0 and usage.output_tokens > 0 and usage.cost_usd > 0


# -- fallback ---------------------------------------------------------------------------------
async def test_failover_to_openrouter(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", OAI_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    monkeypatch.setenv("MIROFISH_LLM_PROVIDER", "openai")
    client = make_client(lambda r: httpx.Response(200, json=ok_payload()))
    assert client.backend == "openai"

    async def boom(*a, **k):
        raise LLMError("openai quota")

    monkeypatch.setattr(client, "_generate_openai", boom)
    result, usage = await client.structured("p", Out)
    assert result.verdict == "hold"
    assert usage.last_backend == "openrouter" and usage.fallback_used


async def test_fallback_disabled(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", OAI_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", OR_KEY)
    monkeypatch.setenv("MIROFISH_LLM_PROVIDER", "openai")
    client = make_client(lambda r: httpx.Response(200, json=ok_payload()), **{"llm.fallback_enabled": False})

    async def boom(*a, **k):
        raise LLMError("openai quota")

    monkeypatch.setattr(client, "_generate_openai", boom)
    with pytest.raises(LLMError):
        await client.structured("p", Out)
