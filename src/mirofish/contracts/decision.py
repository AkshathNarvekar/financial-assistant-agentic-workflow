"""Contracts for Agents [17] Decision Intelligence and [18] Explanation.

Language rule: these contracts describe what the swarm's evidence says about the
market. They never carry instructions (buy, sell, size, overweight, exposure).
That is a compliance boundary as well as a modelling one - see
docs/compliance.md.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import Field

from mirofish.contracts.base import (
    AgentOutput,
    Direction,
    Evidence,
    Lean,
    StrictModel,
)

DECISION_DISCLAIMER = (
    "Descriptive research output only. This is not investment advice and not a "
    "recommendation to buy, sell, hold or size any position. Its directional "
    "reads have not been shown to beat a plain 12-month momentum baseline, "
    "confidence figures are uncalibrated unless stated otherwise, and nothing "
    "here accounts for your circumstances."
)

# Prescriptive wording the decision layer must never emit. Hyphenated forms such
# as "sell-off" and compounds such as "buyback" are descriptive and allowed.
_FORBIDDEN = re.compile(
    r"(?<![\w-])(?:buy|sell|overweight|underweight|accumulate|allocate|allocation|"
    r"rebalance|go long|go short|position[- ]siz\w*|exposure|"
    r"add to|take profits?)(?![\w-])",
    re.IGNORECASE,
)


def find_forbidden_language(text: str) -> list[str]:
    """Return prescriptive phrases found in ``text`` (empty when clean)."""
    return sorted({m.group(0).lower() for m in _FORBIDDEN.finditer(text or "")})


class SectorView(StrictModel):
    """A sector's lean relative to the market. Descriptive, not an instruction."""

    sector: str
    lean: Lean
    conviction: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(max_length=600)
    supporting_agents: list[str] = Field(default_factory=list)


# Backwards-compatible alias for older imports (contracts/__init__.py).
SectorAllocation = SectorView


class DecisionGuidance(StrictModel):
    """Schema the LLM must return for Layer 5. Descriptive language only."""

    market_stance: Direction
    conviction: float = Field(ge=0.0, le=1.0)
    sector_views: list[SectorView] = Field(default_factory=list, max_length=12)
    watch_items: list[str] = Field(default_factory=list, max_length=6)
    what_would_change_my_mind: list[str] = Field(default_factory=list, max_length=5)
    time_horizon_days: int = Field(default=21, gt=0)


class DecisionOutput(AgentOutput):
    """[17] Decision Intelligence Agent - a descriptive market read.

    `market_stance` is a classification of the swarm's evidence, not a forecast
    that has been validated against a naive baseline.
    """

    as_of: date
    market_stance: Direction
    conviction: float = Field(ge=0.0, le=1.0)
    confidence_used: float = Field(ge=0.0, le=1.0)
    confidence_source: str = "raw"          # raw | calibrated
    acted: bool = Field(
        default=True,
        description="False when confidence < min_confidence_to_act; no view is stated",
    )
    stand_aside_reason: str | None = None

    sector_views: list[SectorView] = Field(default_factory=list)
    watch_items: list[str] = Field(
        default_factory=list, description="What to monitor - not what to do"
    )
    what_would_change_my_mind: list[str] = Field(default_factory=list)
    time_horizon_days: int = 21
    risk_overlay_applied: bool = False
    risk_overlay_note: str | None = None


class ExplanationSection(StrictModel):
    heading: str
    body: str
    evidence: list[Evidence] = Field(default_factory=list)


class ExplanationDraft(StrictModel):
    """Schema the LLM must return for the explanation."""

    headline: str = Field(max_length=200)
    executive_summary: str = Field(max_length=1200)
    sections: list[ExplanationSection] = Field(default_factory=list, max_length=8)
    confidence_statement: str = Field(max_length=600)
    caveats: list[str] = Field(default_factory=list, max_length=6)


class ExplanationOutput(AgentOutput):
    """[18] Explanation Agent - the audit trail."""

    as_of: date
    headline: str = ""
    executive_summary: str = ""
    sections: list[ExplanationSection] = Field(default_factory=list)
    confidence_statement: str = ""
    caveats: list[str] = Field(default_factory=list)
    full_evidence_chain: list[Evidence] = Field(default_factory=list)
    agents_contributing: list[str] = Field(default_factory=list)
    disclaimer: str = ""
