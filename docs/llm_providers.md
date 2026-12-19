# LLM and data-key setup

Put keys in `mirofish/.env` (git-ignored). Placeholders only below; never commit a real value.

```
# --- LLM (set at least one; none = offline) ---
OPENROUTER_API_KEY=<your OpenRouter key>
# OPENAI_API_KEY=<your OpenAI key>        # later, when the project moves to OpenAI
# GEMINI_API_KEY=<your AI Studio key>     # optional

# --- which provider, which model (both optional) ---
MIROFISH_LLM_PROVIDER=auto                # gemini | openrouter | openai | auto
# MIROFISH_LLM_MODEL=openai/gpt-4o-mini   # model of the primary provider
# OPENROUTER_REFERER=https://your.site    # optional attribution header
# MIROFISH_MAX_RUN_COST_USD=2.00          # hard ceiling per run (existing setting)

# --- prices (FMP) ---
FMP_API_KEY=<your FMP key>
```

## Provider choice

`MIROFISH_LLM_PROVIDER` (else `llm.backend` in `config/settings.yaml`, default `auto`):

| Value | Meaning |
|---|---|
| `auto` | first provider that has a key, in `llm.provider_order`: gemini, openrouter, openai |
| `gemini` | Vertex if a service account and project are set, else AI Studio (`GEMINI_API_KEY`) |
| `openrouter` | OpenRouter, `https://openrouter.ai/api/v1`, `Authorization: Bearer` |
| `openai` | OpenAI |

`mistral`, `vertex` and `aistudio` remain valid explicit values. Mistral is never chosen by `auto`.
Change the order with `llm.provider_order` (for example `[openrouter, gemini, openai]`).

If the primary provider fails (auth, quota, outage) after its own retries, each other keyed provider among
openrouter and openai gets one try. The run telemetry records which backend answered and flags a failover.
Switch off with `llm.fallback_enabled: false`. Gemini is only ever a primary, never a fallback.

Moving to OpenAI later: add `OPENAI_API_KEY` and set `MIROFISH_LLM_PROVIDER=openai`. No agent changes.

## Model

Order of precedence for the primary provider: per-agent `model` in `agents.yaml`, then `MIROFISH_LLM_MODEL`,
then `OPENROUTER_MODEL` / `OPENAI_MODEL`, then settings (`llm.openrouter.model`). Default for OpenRouter:
`openai/gpt-4o-mini` (small, cheap, supports JSON mode). On OpenRouter use `vendor/model` slugs, for example
`google/gemini-2.5-flash`. `MIROFISH_LLM_MODEL` does not apply to fallback providers.

## Structured output

Every agent reply is validated against its Pydantic schema. OpenRouter requests use `response_format:
json_object` (`llm.openrouter.response_format`: `json_object`, `json_schema` or `none`). If a model rejects
the format the call is retried once without it. Malformed JSON goes through the existing repair path
(`schema_guard`, up to `llm.max_retries_on_schema_violation` repair prompts).

## Retries and timeouts

OpenRouter calls time out after `llm.request_timeout_seconds` (60) and retry up to
`llm.openrouter.max_retries` (2) on 429, 408, 5xx, timeouts and in-body upstream errors, with exponential
backoff (2s, 4s) or the `Retry-After` header. 401/403 (bad key) and 402 (no credits) are not retried.

## Cost controls

- OpenRouter's reported `usage.cost` is used when present; otherwise tokens are priced at
  `llm.openrouter.price_per_1m_input/output` (0.30 / 1.20 USD, above gpt-4o-mini list price, so the
  estimate errs high). If tokens are missing too, they are estimated at 4 characters per token.
- `llm.max_output_tokens` (2048) caps each reply; `MIROFISH_MAX_RUN_COST_USD` / `llm.max_run_cost_usd`
  stops further LLM calls in a run once exceeded; the agents then use their rule-based fallback.
- Set a monthly credit limit on the key in the OpenRouter dashboard as the outer guard.

## Key hygiene

The key lives only in the process environment and the `Authorization` header. It is never put in a URL,
request body, log line, telemetry record or run artifact; error text from the provider is scrubbed
(`sk-or-...` patterns and the configured key). The FMP key travels as `?apikey=` (FMP's convention), so the
`httpx` request log line is redacted too.

## No keys at all

`client.available` is false, `describe()` reads `offline (no LLM key set ...)`, and every reasoning agent
uses its deterministic rule-based fallback, stamped SYNTHETIC with an "LLM unavailable" warning. Nothing
crashes; `mirofish doctor` shows the LLM row as DOWN.

## FMP (prices, profile, quote)

Base `https://financialmodelingprep.com/stable`, key from `FMP_API_KEY`, NSE symbols with the `.NS` suffix.

| Use | Endpoint |
|---|---|
| Daily prices (split-adjusted) | `historical-price-eod/full?symbol=TCS.NS&from=&to=` |
| Company profile (sector) | `profile?symbol=TCS.NS` |
| Quote (live snapshot only) | `quote?symbol=TCS.NS` |

Rate: `providers.fmp.rate_limit_per_minute` (120). Responses are cached under `data/cache/`.
A quota message ("limit reached", "upgrade", HTTP 402/429) raises `FMPPlanLimit` and the provider refuses
further requests in that process; endpoint-only restrictions (402 premium) raise a `restricted` variant.

Fill missing price history (symbols with no prices anywhere, about 1,126):

```powershell
python scripts/refresh_prices_fmp.py --dry-run            # plan only, no key needed
python scripts/refresh_prices_fmp.py --max-requests 50    # small live test
python scripts/refresh_prices_fmp.py --max-requests 1200  # when the plan allows
```

Resumable; writes CSVs to `history_ext` and the progress report `docs/fmp_fill_report.md`.
