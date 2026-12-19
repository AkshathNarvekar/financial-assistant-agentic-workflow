"""Token accounting and cost estimation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Usage:
    """Accumulating record of LLM usage for one agent."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    #: Backend that served the most recent call - "vertex" | "aistudio" | "openai".
    #: Lets telemetry show when a call silently failed over to the fallback.
    last_backend: str = ""
    fallback_used: bool = False

    def merge(self, other: "Usage") -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd
        if other.last_backend:
            self.last_backend = other.last_backend
        self.fallback_used = self.fallback_used or other.fallback_used

    def add_call(
        self,
        input_tokens: int,
        output_tokens: int,
        price_in_per_1m: float,
        price_out_per_1m: float,
        backend: str = "",
        is_fallback: bool = False,
    ) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += (
            input_tokens * price_in_per_1m + output_tokens * price_out_per_1m
        ) / 1_000_000.0
        if backend:
            self.last_backend = backend
        self.fallback_used = self.fallback_used or is_fallback

    def add_reported_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        backend: str = "",
        is_fallback: bool = False,
    ) -> None:
        """Record a call whose provider reported the real cost (e.g. OpenRouter)."""
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += max(0.0, float(cost_usd))
        if backend:
            self.last_backend = backend
        self.fallback_used = self.fallback_used or is_fallback


def estimate_tokens(text: str) -> int:
    """Rough token count used only when the API omits usage metadata.

    ~4 characters per token is the usual English approximation; it is a
    fallback for cost display, never for truncation decisions.
    """
    return max(1, len(text) // 4)
