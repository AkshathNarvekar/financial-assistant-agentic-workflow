"""Base class for Layer 3-5 agents: Gemini-backed judgement.

Three properties every reasoning agent inherits:

1. **Schema-enforced output.** The model is handed a JSON schema and its reply
   is parsed into a Pydantic model. Invalid output triggers a repair prompt;
   persistent failure raises SchemaViolation rather than passing junk downstream.
2. **Offline determinism.** With `--offline`, or when no API key is present,
   `offline_fallback()` produces a rule-based result so the full 18-agent
   pipeline still runs end-to-end. Output is stamped SYNTHETIC.
3. **Budget awareness.** Token usage and estimated cost are accumulated onto
   the run context; the orchestrator halts LLM calls at the ceiling.
"""

from __future__ import annotations

import abc
from typing import Any, ClassVar, TypeVar

from pydantic import BaseModel

from mirofish.contracts.base import AgentOutput, DataQuality
from mirofish.core.base_agent import Agent
from mirofish.core.context import RunContext
from mirofish.llm.gemini_client import GeminiClient, Usage

S = TypeVar("S", bound=BaseModel)


class ReasoningAgent(Agent):
    kind: ClassVar[str] = "reasoning"

    #: Jinja template in mirofish/prompts/ used for the main call.
    prompt_template: ClassVar[str] = ""
    #: Pydantic schema the model's reply must satisfy.
    response_schema: ClassVar[type[BaseModel] | None] = None

    def __init__(self, config: Any = None):
        super().__init__(config)
        self._usage = Usage()
        self._client: GeminiClient | None = None

    # -- LLM plumbing --------------------------------------------------------
    @property
    def client(self) -> GeminiClient:
        if self._client is None:
            override = self.settings.get("model")
            if override:
                # Explicit per-agent override in config - honour it verbatim.
                self._client = GeminiClient(
                    config=self.config,
                    model=override,
                    temperature=float(self.settings.get("temperature", 0.2)),
                )
            else:
                # Let GeminiClient pick its own backend-correct default
                # (llm.vertex.model for Vertex, llm.model for AI Studio/OpenAI).
                # Previously this always passed the AI Studio model name
                # ("gemini-2.0-flash"), which Vertex doesn't publish under
                # that id in most projects/regions - every Vertex call 404'd
                # and silently fell through to the OpenAI fallback.
                client = GeminiClient(
                    config=self.config,
                    temperature=float(self.settings.get("temperature", 0.2)),
                )
                # llm.expert_model is an AI-Studio-only override (a Gemini
                # model id) - applying it regardless of backend would silently
                # break Mistral/OpenAI Layer-4 calls by overwriting their
                # model with a Gemini model name that means nothing to them.
                if client.backend == "aistudio" and self.layer == 4:
                    client.model = self.config.get("llm.expert_model", client.model)
                self._client = client
        return self._client

    def use_llm(self, ctx: RunContext) -> bool:
        """False when offline, key-less, or the run budget is exhausted."""
        if ctx.offline and not getattr(ctx, "llm_when_offline", False):
            return False
        if ctx.budget_exhausted:
            return False
        return self.client.available

    async def think(
        self,
        ctx: RunContext,
        schema: type[S],
        prompt_vars: dict[str, Any],
        template: str | None = None,
        system: str | None = None,
    ) -> S:
        """Render the prompt, call Gemini, and return validated structured output."""
        from mirofish.llm.prompt_loader import render_prompt

        tmpl = template or self.prompt_template
        prompt = render_prompt(tmpl, **prompt_vars)
        result, usage = await self.client.structured(
            prompt=prompt,
            schema=schema,
            system=system or self.system_prompt(),
            max_retries=int(self.config.get("llm.max_retries_on_schema_violation", 2)),
        )
        self._usage.merge(usage)
        return result

    def system_prompt(self) -> str:
        return (
            "You are a component of MiroFish, a multi-agent Indian equity market "
            "research system. Be precise, quantitative, and calibrated. State "
            "uncertainty honestly. Never fabricate a number you were not given. "
            "Respond only with JSON matching the provided schema."
        )

    # -- offline path --------------------------------------------------------
    @abc.abstractmethod
    def offline_fallback(self, ctx: RunContext) -> AgentOutput:
        """Deterministic, rule-based stand-in used when the LLM is unavailable."""

    def _mark_synthetic(self, output: AgentOutput, reason: str) -> AgentOutput:
        output.quality = DataQuality.SYNTHETIC
        output.add_warning(f"LLM unavailable ({reason}); rule-based fallback used")
        return output

    @property
    def is_reproducible(self) -> bool:
        return False
