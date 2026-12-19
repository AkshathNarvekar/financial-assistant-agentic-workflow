"""Shared primitives for every inter-agent contract.

Every agent output in MiroFish is a Pydantic model deriving from
:class:`AgentOutput`. This is the single most important design decision in the
system: agents never pass raw dicts to each other, so a downstream agent can
never silently consume a malformed upstream result, and every LLM response is
forced through schema validation before it is allowed into the run context.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class StrictModel(BaseModel):
    """Base model: forbids unknown fields so schema drift fails loudly."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
        use_enum_values=False,
    )


class LabelledEnum(str, Enum):
    """str-Enum whose str() is the value, not 'ClassName.MEMBER'.

    Without this, every f-string and Jinja template renders 'Direction.BULLISH'
    instead of 'BULLISH'. Cosmetic, but it appears throughout the report.
    """

    def __str__(self) -> str:
        return self.value


class Direction(LabelledEnum):
    STRONG_BULLISH = "STRONG_BULLISH"
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"
    STRONG_BEARISH = "STRONG_BEARISH"

    @property
    def score(self) -> float:
        """Map to [-1, 1] so opinions can be numerically aggregated."""
        return {
            "STRONG_BULLISH": 1.0,
            "BULLISH": 0.5,
            "NEUTRAL": 0.0,
            "BEARISH": -0.5,
            "STRONG_BEARISH": -1.0,
        }[self.value]

    @classmethod
    def from_score(cls, s: float) -> "Direction":
        if s >= 0.6:
            return cls.STRONG_BULLISH
        if s >= 0.2:
            return cls.BULLISH
        if s > -0.2:
            return cls.NEUTRAL
        if s > -0.6:
            return cls.BEARISH
        return cls.STRONG_BEARISH


class Lean(LabelledEnum):
    """Descriptive read of a sector's strength relative to the market.

    Not a portfolio instruction: STRONGER means the sector has been behaving
    more strongly than the benchmark on the evidence available, nothing more.
    """

    STRONGER = "STRONGER"
    NEUTRAL = "NEUTRAL"
    WEAKER = "WEAKER"


# Backwards-compatible alias so existing `from mirofish.contracts.base import
# Stance` imports keep working. The portfolio-instruction wording was removed.
Stance = Lean


class DataQuality(LabelledEnum):
    """Provenance grade attached to every Layer 1 payload."""

    LIVE = "LIVE"              # fetched from a real provider this run
    CACHED = "CACHED"          # served from cache within TTL
    LOCAL_HISTORY = "LOCAL"    # served from the 20yr local dataset
    SYNTHETIC = "SYNTHETIC"    # generated for offline demo - never for decisions
    MISSING = "MISSING"


class Evidence(StrictModel):
    """One citable fact. The Explanation Agent renders these verbatim."""

    source_agent: str
    claim: str
    value: float | str | None = None
    as_of: date | None = None
    provenance: DataQuality = DataQuality.LIVE
    url: str | None = None


class AgentOutput(StrictModel):
    """Every agent returns a subclass of this."""

    agent_name: str
    agent_id: int
    produced_at: datetime = Field(default_factory=utcnow)
    quality: DataQuality = DataQuality.LIVE
    warnings: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)


class Opinion(StrictModel):
    """The common currency of the swarm.

    Every Layer 3/4 agent - regardless of persona - emits an Opinion. This is
    what makes weighted consensus possible: the Swarm Consensus Agent never
    needs to know what an Economist is, only that it produced an Opinion.
    """

    author: str
    direction: Direction
    conviction: float = Field(ge=0.0, le=1.0, description="Self-reported conviction")
    horizon_days: int = Field(gt=0)
    rationale: str = Field(min_length=1, max_length=2000)
    key_drivers: list[str] = Field(default_factory=list, max_length=8)
    sector_views: dict[str, Direction] = Field(default_factory=dict)
    risks_to_view: list[str] = Field(default_factory=list, max_length=6)
    evidence: list[Evidence] = Field(default_factory=list)

    @property
    def signed_score(self) -> float:
        return self.direction.score * self.conviction


class Telemetry(StrictModel):
    """Per-agent execution record. Powers the cost/latency table in the report."""

    agent_name: str
    agent_id: int
    layer: int
    kind: str
    status: str
    started_at: datetime
    finished_at: datetime
    duration_ms: float
    attempts: int = 1
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)
