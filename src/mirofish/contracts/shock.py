"""Contracts for the event-simulation core.

An :class:`EventShock` is the user-supplied "what if this happens" input. The
event-analogue agent turns it into an *empirical* distribution (what the
benchmark did after comparable past events, next to what it does on any day),
and the scenario agent is only allowed to place its branches inside that band.

Numbers in this module are always computed in Python from price history. No LLM
is ever asked for a magnitude.
"""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Literal

from pydantic import Field, field_validator, model_validator

from mirofish.contracts.base import (
    AgentOutput,
    Direction,
    LabelledEnum,
    StrictModel,
)

#: Forward horizons (trading days) the event study reports.
DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 21, 63)
#: Below this many matched analogues the study is flagged LOW_SAMPLE.
MIN_ANALOGUES: int = 3


class ShockType(LabelledEnum):
    """Fixed vocabulary of event classes. Matching is done on this tag."""

    RATE_DECISION = "RATE_DECISION"
    BUDGET = "BUDGET"
    ELECTION = "ELECTION"
    GEOPOLITICAL = "GEOPOLITICAL"
    GLOBAL_SHOCK = "GLOBAL_SHOCK"
    SHORT_SELLER_REPORT = "SHORT_SELLER_REPORT"
    CORPORATE_GOVERNANCE = "CORPORATE_GOVERNANCE"
    REGULATORY = "REGULATORY"
    EARNINGS_SHOCK = "EARNINGS_SHOCK"
    OTHER = "OTHER"


class EventShock(StrictModel):
    """The event a user wants simulated."""

    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    event_type: ShockType
    event_date: date
    symbols: list[str] = Field(default_factory=list)
    sectors: list[str] = Field(default_factory=list)
    direction: Literal["UP", "DOWN", "HOLD", "NONE"] | None = Field(
        default=None,
        description="Optional direction of the move (e.g. a rate hike is UP); same "
                    "values as the catalogue. Used only to pick same-direction analogues.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Optional lowercase tags; for event_type OTHER they select "
                    "catalogue analogues by overlap.",
    )
    severity: float | None = Field(
        default=None, ge=0.0, le=1.0,
        description="Optional analyst judgement of size, 0 (minor) to 1 (extreme). "
                    "Informational only: it never changes a computed number.",
    )


#: The 11 sector names used across the project (same labels as the Market Cycle
#: universe). Catalogue ``sectors`` may only contain these.
SECTOR_NAMES: tuple[str, ...] = (
    "Industrials", "Basic Materials", "Consumer Cyclical", "Financial Services",
    "Technology", "Healthcare", "Consumer Defensive", "Real Estate",
    "Communication Services", "Energy", "Utilities",
)
_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,29}$")


class CatalogueEvent(StrictModel):
    """One curated, source-verified entry of config/events.yaml."""

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    event_type: ShockType
    event_date: date
    origin: Literal["IN", "US", "GLOBAL"] = "IN"
    after_close: bool = Field(
        default=False,
        description="True when the news reached Indian investors after the NSE close "
                    "on event_date, so the first affected session is the next one.",
    )
    source_url: str
    verified_on: date
    # -- optional descriptors (all default to "unknown / not given") ----------
    direction: Literal["UP", "DOWN", "HOLD", "NONE"] | None = Field(
        default=None,
        description="Direction of the policy move, e.g. a repo-rate hike is UP. "
                    "Left unset when the notion does not apply.",
    )
    surprise: Literal["EXPECTED", "SURPRISE", "UNKNOWN"] | None = Field(
        default=None,
        description="Versus market expectation, only where a source shows it.",
    )
    magnitude: str | None = Field(
        default=None, max_length=80,
        description="Free-text size of the move, e.g. '50 bp' or '25% tariff'.",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Short lowercase tags (letters, digits, '_' or '-').",
    )
    sectors: list[str] = Field(
        default_factory=list,
        description="Sectors the event mainly affected, from SECTOR_NAMES.",
    )

    @field_validator("source_url")
    @classmethod
    def _url_is_http(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("source_url must be an http(s) URL")
        return v

    @field_validator("tags")
    @classmethod
    def _tags_are_short_lowercase(cls, v: list[str]) -> list[str]:
        for tag in v:
            if not _TAG_RE.match(tag):
                raise ValueError(f"bad tag {tag!r}: use short lowercase letters, digits, '_' or '-'")
        if len(set(v)) != len(v):
            raise ValueError("duplicate tags")
        return v

    @field_validator("sectors")
    @classmethod
    def _sectors_are_known(cls, v: list[str]) -> list[str]:
        for sector in v:
            if sector not in SECTOR_NAMES:
                raise ValueError(f"unknown sector {sector!r}; allowed: {', '.join(SECTOR_NAMES)}")
        if len(set(v)) != len(v):
            raise ValueError("duplicate sectors")
        return v


# --------------------------------------------------------------------------
# Event-study outputs
# --------------------------------------------------------------------------
class AnalogueStat(StrictModel):
    """Distribution of forward benchmark returns (in %) at one horizon."""

    horizon_days: int = Field(gt=0)
    n: int = Field(ge=0)
    median: float | None = None
    p25: float | None = None
    p75: float | None = None


class AnalogueMatch(StrictModel):
    """One matched past event and what the benchmark did after it."""

    event_id: str
    name: str
    event_date: date
    event_type: ShockType
    source_url: str = ""
    returns_pct: dict[int, float] = Field(default_factory=dict)


class ReturnBand(StrictModel):
    """The only range of moves a scenario may occupy at a horizon (in %)."""

    horizon_days: int
    lower: float
    central: float
    upper: float
    source: Literal["ANALOGUE_IQR", "BASELINE_VOL", "FEATURE_VOL"]
    n: int = 0

    @model_validator(mode="after")
    def _ordered(self) -> "ReturnBand":
        if not (self.lower <= self.central <= self.upper):
            raise ValueError(
                f"band not ordered: {self.lower} <= {self.central} <= {self.upper}"
            )
        return self

    def clip(self, move_pct: float) -> float:
        """Force a move into [lower, upper]. NaN becomes the central value."""
        if move_pct is None or (isinstance(move_pct, float) and math.isnan(move_pct)):
            return self.central
        return min(max(move_pct, self.lower), self.upper)

    def anchor(self, band: "ScenarioBand") -> float:
        return {
            ScenarioBand.LOWER: self.lower,
            ScenarioBand.CENTRAL: self.central,
            ScenarioBand.UPPER: self.upper,
        }[band]

    @classmethod
    def from_vol(
        cls, horizon_days: int, annual_vol_pct: float, centre: float = 0.0,
        source: Literal["BASELINE_VOL", "FEATURE_VOL"] = "FEATURE_VOL", n: int = 0,
    ) -> "ReturnBand":
        """centre +/- one horizon standard deviation (sigma = vol*sqrt(h/252))."""
        sigma = annual_vol_pct / math.sqrt(252.0) * math.sqrt(horizon_days)
        return cls(
            horizon_days=horizon_days, lower=centre - sigma, central=centre,
            upper=centre + sigma, source=source, n=n,
        )


class EventAnalogueOutput(AgentOutput):
    """[19] Event Analogue Agent: benchmark event study, point-in-time."""

    as_of: date
    event: EventShock | None = None
    benchmark: str = ""
    matched_event_type: ShockType | None = None
    horizons: list[int] = Field(default_factory=lambda: list(DEFAULT_HORIZONS))
    n_analogues: int = 0
    min_analogues: int = MIN_ANALOGUES
    low_sample: bool = False
    analogue_stats: list[AnalogueStat] = Field(default_factory=list)
    baseline_stats: list[AnalogueStat] = Field(default_factory=list)
    analogues: list[AnalogueMatch] = Field(default_factory=list)
    baseline_daily_vol_pct: float | None = None
    history_start: date | None = None
    history_end: date | None = None
    history_sessions: int = 0
    catalogue_size: int = 0
    n_same_direction: int | None = Field(
        default=None,
        description="Realised same-type, same-direction catalogue events available "
                    "when the shock carries a direction; None when it does not.",
    )
    n_not_yet_realised: int = Field(
        default=0,
        description="Same-type catalogue events dropped because their 63-session "
                    "forward window was not complete at as_of (point-in-time rule).",
    )

    # -- lookups -------------------------------------------------------------
    def analogue_stat(self, horizon_days: int) -> AnalogueStat | None:
        return next((s for s in self.analogue_stats if s.horizon_days == horizon_days), None)

    def baseline_stat(self, horizon_days: int) -> AnalogueStat | None:
        return next((s for s in self.baseline_stats if s.horizon_days == horizon_days), None)

    def nearest_horizon(self, horizon_days: int) -> int | None:
        if not self.horizons:
            return None
        return min(self.horizons, key=lambda h: abs(h - horizon_days))

    def band_for(self, horizon_days: int) -> ReturnBand | None:
        """Band a scenario at this horizon must sit in.

        Analogue interquartile range when there are enough analogues; otherwise
        the unconditional (all-days) median +/- one horizon sigma. `None` when the
        study has no usable history at all.
        """
        h = self.nearest_horizon(horizon_days)
        if h is None:
            return None
        stat = self.analogue_stat(h)
        if (
            stat is not None and not self.low_sample
            and stat.n >= self.min_analogues
            and None not in (stat.p25, stat.median, stat.p75)
        ):
            return ReturnBand(
                horizon_days=h, lower=stat.p25, central=stat.median,
                upper=stat.p75, source="ANALOGUE_IQR", n=stat.n,
            )
        base = self.baseline_stat(h)
        if self.baseline_daily_vol_pct is not None:
            centre = base.median if base is not None and base.median is not None else 0.0
            sigma_ann = self.baseline_daily_vol_pct * math.sqrt(252.0)
            return ReturnBand.from_vol(
                h, sigma_ann, centre=centre, source="BASELINE_VOL",
                n=base.n if base else 0,
            )
        return None


# --------------------------------------------------------------------------
# LLM response schema for the grounded scenario agent. There is deliberately NO
# magnitude field: the model picks a position inside the Python-computed band.
# --------------------------------------------------------------------------
class ScenarioBand(LabelledEnum):
    LOWER = "LOWER"      # bottom of the band (analogue p25)
    CENTRAL = "CENTRAL"  # middle of the band (analogue median)
    UPPER = "UPPER"      # top of the band (analogue p75)


class GroundedScenario(StrictModel):
    name: str = Field(max_length=80)
    probability: float = Field(ge=0.0, le=1.0)
    narrative: str = Field(max_length=1200)
    market_direction: Direction
    band: ScenarioBand
    horizon_days: int = Field(gt=0)
    triggers: list[str] = Field(default_factory=list, max_length=6)
    winning_sectors: list[str] = Field(default_factory=list, max_length=5)
    losing_sectors: list[str] = Field(default_factory=list, max_length=5)
    early_warning_indicators: list[str] = Field(default_factory=list, max_length=5)
    expert_support: list[str] = Field(default_factory=list)


class GroundedScenarioSet(StrictModel):
    scenarios: list[GroundedScenario] = Field(min_length=2, max_length=6)
    base_case: str
    key_uncertainty: str = Field(max_length=400)

    @field_validator("scenarios")
    @classmethod
    def _probabilities_sane(cls, v: list[GroundedScenario]) -> list[GroundedScenario]:
        total = sum(s.probability for s in v)
        if not (0.85 <= total <= 1.15):
            raise ValueError(f"scenario probabilities sum to {total:.3f}, expected ~1.0")
        return v

    @model_validator(mode="after")
    def _base_case_exists(self) -> "GroundedScenarioSet":
        names = {s.name for s in self.scenarios}
        if self.base_case not in names:
            raise ValueError(f"base_case '{self.base_case}' not among {sorted(names)}")
        return self
