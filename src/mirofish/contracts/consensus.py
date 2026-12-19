"""Contracts for Agent [12] Swarm Consensus.

Design note for the panel: `raw_confidence` is what the swarm *says*.
`calibrated_confidence` is that number passed through an isotonic/Platt mapping
fitted on historical outcomes (see backtest/calibration.py). Only the calibrated
number is allowed to drive sizing in Layer 5. An uncalibrated LLM confidence is
a vibe, not a probability.
"""

from __future__ import annotations

from datetime import date

from pydantic import Field

from mirofish.contracts.base import AgentOutput, Direction, StrictModel


class WeightedVote(StrictModel):
    author: str
    direction: Direction
    conviction: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0)
    contribution: float = Field(description="direction.score * conviction * weight")


class DisagreementReport(StrictModel):
    entropy: float = Field(ge=0.0, description="Shannon entropy over direction votes")
    max_pairwise_gap: float = Field(ge=0.0, le=2.0)
    dissenting_experts: list[str] = Field(default_factory=list)
    dissent_summary: str = Field(default="", max_length=800)
    is_contested: bool = False


class ConsensusJudgement(StrictModel):
    """Schema the LLM must return when synthesising the swarm."""

    direction: Direction
    confidence: float = Field(ge=0.0, le=1.0)
    synthesis: str = Field(max_length=1500)
    agreements: list[str] = Field(default_factory=list, max_length=6)
    disagreements: list[str] = Field(default_factory=list, max_length=6)
    sector_consensus: dict[str, Direction] = Field(default_factory=dict)
    confidence_rationale: str = Field(default="", max_length=600)


class SwarmConsensusOutput(AgentOutput):
    """[12] Swarm Consensus Agent."""

    as_of: date
    direction: Direction
    raw_confidence: float = Field(ge=0.0, le=1.0)
    calibrated_confidence: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="None until a calibration model has been fitted",
    )
    calibration_model: str | None = None
    is_calibrated: bool = False

    numeric_score: float = Field(
        default=0.0, ge=-1.0, le=1.0,
        description="Deterministic weighted vote, computed before the LLM sees anything",
    )
    votes: list[WeightedVote] = Field(default_factory=list)
    disagreement: DisagreementReport | None = None

    synthesis: str = ""
    agreements: list[str] = Field(default_factory=list)
    disagreements: list[str] = Field(default_factory=list)
    sector_consensus: dict[str, Direction] = Field(default_factory=dict)
    confidence_rationale: str = ""
    participants: list[str] = Field(default_factory=list)

    @property
    def actionable_confidence(self) -> float:
        """Never silently substitute raw for calibrated."""
        return self.calibrated_confidence if self.is_calibrated else self.raw_confidence
