"""The Agent base class - uniform contract for all 18 agents.

Every agent, whether it computes an EMA or reasons about monetary policy,
implements the same interface:

    async def run(self, ctx: RunContext) -> AgentOutput

`execute()` wraps that with timeout, retry, telemetry and failure policy, so no
individual agent has to implement any of it. Two subclasses specialise the base:

    DeterministicAgent  - Layers 1-2: pure computation, reproducible, no LLM
    ReasoningAgent      - Layers 3-5: Gemini-backed, schema-validated output

Both are first-class agents in the swarm. The split is about *implementation*,
not status: see docs/adr/0002-deterministic-vs-reasoning-agents.md.
"""

from __future__ import annotations

import abc
import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, ClassVar

from mirofish.contracts.base import AgentOutput, DataQuality, Telemetry
from mirofish.core.context import RunContext
from mirofish.core.exceptions import AgentError, AgentTimeout

log = logging.getLogger(__name__)


class Agent(abc.ABC):
    """Abstract base for every MiroFish agent."""

    # -- identity (set by subclasses) ----------------------------------------
    name: ClassVar[str] = "unnamed"
    agent_id: ClassVar[int] = 0
    layer: ClassVar[int] = 0
    kind: ClassVar[str] = "deterministic"
    description: ClassVar[str] = ""
    output_model: ClassVar[type[AgentOutput]] = AgentOutput

    def __init__(self, config: Any = None):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        self.settings = self.config.agent_config(self.name)
        self.params: dict[str, Any] = self.settings.get("params", {})
        self.timeout: float = float(self.settings.get("timeout_seconds", 60))
        self.max_retries: int = int(self.settings.get("max_retries", 2))
        self.backoff: float = float(self.settings.get("retry_backoff_seconds", 2.0))
        self.fail_policy: str = self.settings.get("fail_policy", "degrade")
        self.log = logging.getLogger(f"mirofish.agents.{self.name}")

    # -- to implement --------------------------------------------------------
    @abc.abstractmethod
    async def run(self, ctx: RunContext) -> AgentOutput:
        """Do the agent's actual work. Raise on unrecoverable failure."""

    def degraded_output(self, ctx: RunContext, reason: str) -> AgentOutput | None:
        """Best-effort fallback when `run` fails and fail_policy == 'degrade'.

        Returning None means "no usable output"; the orchestrator will mark the
        agent failed and let downstream agents decide whether they can proceed.
        """
        return None

    # -- orchestration wrapper -----------------------------------------------
    async def execute(self, ctx: RunContext) -> AgentOutput | None:
        started = datetime.now(timezone.utc)
        attempts = 0
        last_error: Exception | None = None

        while attempts <= self.max_retries:
            attempts += 1
            try:
                output = await asyncio.wait_for(self.run(ctx), timeout=self.timeout)
                if output is None:
                    raise AgentError(self.name, "run() returned None")
                self._stamp(output)
                self._finish(ctx, started, attempts, "ok", output)
                return output

            except asyncio.TimeoutError as exc:
                last_error = AgentTimeout(
                    self.name, f"exceeded {self.timeout}s (attempt {attempts})"
                )
                self.log.warning("timeout after %.0fs (attempt %d)", self.timeout, attempts)
                _ = exc

            except Exception as exc:  # noqa: BLE001 - agents may raise anything
                last_error = exc
                self.log.warning("attempt %d failed: %s", attempts, exc)

            if attempts <= self.max_retries:
                await asyncio.sleep(self.backoff * attempts)

        # all attempts exhausted
        reason = str(last_error) if last_error else "unknown failure"
        self.log.error("failed after %d attempts: %s", attempts, reason)

        if self.fail_policy == "degrade":
            try:
                fallback = self.degraded_output(ctx, reason)
            except Exception as exc:  # noqa: BLE001
                self.log.error("degraded_output() also failed: %s", exc)
                fallback = None

            if fallback is not None:
                self._stamp(fallback)
                fallback.quality = DataQuality.MISSING
                fallback.add_warning(f"degraded: {reason}")
                ctx.note(f"{self.name} degraded ({reason})")
                self._finish(ctx, started, attempts, "degraded", fallback, error=reason)
                return fallback

        ctx.mark_failed(self.name, reason)
        self._finish(ctx, started, attempts, "failed", None, error=reason)

        if self.fail_policy == "fail_run":
            raise AgentError(self.name, f"fatal (fail_policy=fail_run): {reason}", last_error)
        return None

    # -- helpers -------------------------------------------------------------
    def _stamp(self, output: AgentOutput) -> None:
        output.agent_name = self.name
        output.agent_id = self.agent_id

    def _finish(
        self,
        ctx: RunContext,
        started: datetime,
        attempts: int,
        status: str,
        output: AgentOutput | None,
        error: str | None = None,
    ) -> None:
        finished = datetime.now(timezone.utc)
        usage = getattr(self, "_usage", None)
        ctx.record_telemetry(
            Telemetry(
                agent_name=self.name,
                agent_id=self.agent_id,
                layer=self.layer,
                kind=self.kind,
                status=status,
                started_at=started,
                finished_at=finished,
                duration_ms=(finished - started).total_seconds() * 1000.0,
                attempts=attempts,
                llm_calls=getattr(usage, "calls", 0) if usage else 0,
                input_tokens=getattr(usage, "input_tokens", 0) if usage else 0,
                output_tokens=getattr(usage, "output_tokens", 0) if usage else 0,
                estimated_cost_usd=getattr(usage, "cost_usd", 0.0) if usage else 0.0,
                error=error,
                meta={
                    **({"quality": output.quality.value} if output else {}),
                    **(
                        {
                            "llm_backend": getattr(usage, "last_backend", ""),
                            "llm_fallback_used": getattr(usage, "fallback_used", False),
                        }
                        if usage and getattr(usage, "calls", 0)
                        else {}
                    ),
                },
            )
        )

    def __repr__(self) -> str:
        return f"<{type(self).__name__} [{self.agent_id}] {self.name} L{self.layer}>"
