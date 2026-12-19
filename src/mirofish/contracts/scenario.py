"""Contracts for Agent [11] MiroFish Scenario and Layer 4 expert opinions."""

from __future__ import annotations

from datetime import date

from pydantic import Field, field_validator, model_validator

from mirofish.contracts.base import AgentOutput, Direction, Opinion, StrictModel


class ExpertOpinionOutput(AgentOutput):
    """Wrapper returned by each Layer 4 expert agent [13]-[16]."""

    as_of: date
    persona: str
    opinion: Opinion


class Scenario(StrictModel):
    """One branch of the MiroFish scenario tree."""

    name: str = Field(max_length=80)
    probability: float = Field(ge=0.0, le=1.0)
    narrative: str = Field(max_length=1200)
    market_direction: Direction
    expected_move_pct: float = Field(
        description="Expected benchmark move over the horizon, signed"
    )
    horizon_days: int = Field(gt=0)
    triggers: list[str] = Field(default_factory=list, max_length=6)
    winning_sectors: list[str] = Field(default_factory=list, max_length=5)
    losing_sectors: list[str] = Field(default_factory=list, max_length=5)
    early_warning_indicators: list[str] = Field(default_factory=list, max_length=5)
    expert_support: list[str] = Field(
        default_factory=list,
        description="Which of the four experts' views this branch is consistent with",
    )


class ScenarioSet(StrictModel):
    """Schema the LLM must return for the scenario tree."""

    scenarios: list[Scenario] = Field(min_length=2, max_length=6)
    base_case: str
    key_uncertainty: str = Field(max_length=400)

    @field_validator("scenarios")
    @classmethod
    def _probabilities_sane(cls, v: list[Scenario]) -> list[Scenario]:
        total = sum(s.probability for s in v)
        if not (0.85 <= total <= 1.15):
            raise ValueError(f"scenario probabilities sum to {total:.3f}, expected ~1.0")
        return v

    @model_validator(mode="after")
    def _base_case_exists(self) -> "ScenarioSet":
        names = {s.name for s in self.scenarios}
        if self.base_case not in names:
            raise ValueError(f"base_case '{self.base_case}' not among {sorted(names)}")
        return self


class ScenarioOutput(AgentOutput):
    """[11] MiroFish Scenario Agent."""

    as_of: date
    scenarios: list[Scenario] = Field(default_factory=list)
    base_case: str = ""
    key_uncertainty: str = ""
    expected_value_move_pct: float | None = Field(
        default=None, description="Probability-weighted expected benchmark move"
    )
    scenario_dispersion: float | None = Field(
        default=None, description="Std-dev of outcomes; a direct read on uncertainty"
    )
    experts_consulted: list[str] = Field(default_factory=list)

    def normalise_probabilities(self) -> None:
        total = sum(s.probability for s in self.scenarios)
        if total > 0:
            for s in self.scenarios:
                s.probability = s.probability / total

    def compute_expected_move(self) -> float | None:
        if not self.scenarios:
            return None
        return sum(s.probability * s.expected_move_pct for s in self.scenarios)
