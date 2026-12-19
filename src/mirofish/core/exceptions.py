"""MiroFish exception hierarchy."""

from __future__ import annotations


class MiroFishError(Exception):
    """Base class for all MiroFish errors."""


class ConfigError(MiroFishError):
    """Malformed or missing configuration."""


class DAGError(MiroFishError):
    """Invalid dependency graph (cycle, unknown node, orphan)."""


class AgentError(MiroFishError):
    """An agent failed during execution."""

    def __init__(self, agent_name: str, message: str, cause: Exception | None = None):
        self.agent_name = agent_name
        self.cause = cause
        super().__init__(f"[{agent_name}] {message}")


class AgentTimeout(AgentError):
    """Agent exceeded its configured timeout."""


class DependencyMissing(AgentError):
    """A required upstream output was absent from the run context."""


class ProviderError(MiroFishError):
    """A data provider failed."""

    def __init__(self, provider: str, message: str, status_code: int | None = None):
        self.provider = provider
        self.status_code = status_code
        super().__init__(f"[{provider}] {message}")


class ProviderUnavailable(ProviderError):
    """Provider not configured, disabled, or circuit-broken."""


class RateLimited(ProviderError):
    """Provider returned a rate-limit response."""


class LLMError(MiroFishError):
    """LLM call failed."""


class SchemaViolation(LLMError):
    """LLM returned output that could not be coerced into the required schema."""

    def __init__(self, schema_name: str, message: str, raw: str | None = None):
        self.schema_name = schema_name
        self.raw = raw
        super().__init__(f"schema '{schema_name}' violated: {message}")
