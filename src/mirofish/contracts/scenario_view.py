"""The per-stock / per-sector / index price-path view ("Scenario levels").

Illustrative levels derived from what happened after past comparable events.
Never a forecast, never a buy/sell/target/stop. Every number is computed in
Python upstream; this module only validates the shape.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from mirofish.contracts.base import LabelledEnum, StrictModel
from mirofish.contracts.scope import Scope

SCHEMA_VERSION = "1.0"

#: Finite float (JSON cannot carry NaN or infinity).
Num = Annotated[float, Field(allow_inf_nan=False)]

HONESTY_STRIP = "Tested: no better than 12-month momentum. Scenario context only, not a forecast."
CAPTION = "Illustrative scenario levels from past events. Not a forecast or advice."


class Basis(LabelledEnum):
    ABSOLUTE = "ABSOLUTE"   # price levels in rupees (index points for an index)
    RELATIVE = "RELATIVE"   # percent relative to the Nifty


class SubjectKind(LabelledEnum):
    STOCK = "STOCK"
    SECTOR = "SECTOR"
    INDEX = "INDEX"
    BASKET = "BASKET"


class Subject(StrictModel):
    """What the levels are for. UNIVERSE scope -> BASKET, NIFTY50 -> INDEX,
    SECTOR -> SECTOR, STOCK -> STOCK."""

    kind: SubjectKind
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    n_members: int | None = Field(default=None, ge=0)
    basket_note: str | None = None


class Bar(StrictModel):
    date: date
    open: Num
    high: Num
    low: Num
    close: Num

    @model_validator(mode="after")
    def _ohlc(self) -> "Bar":
        if min(self.open, self.high, self.low, self.close) <= 0:
            raise ValueError("prices must be positive")
        if not (self.low <= min(self.open, self.close) and max(self.open, self.close) <= self.high):
            raise ValueError(f"bar {self.date}: need low <= open, close <= high")
        return self


class LevelPoint(StrictModel):
    """Quartiles of past analogues at one session after the event (0 = event close)."""

    session: int = Field(ge=0)
    p25: Num
    median: Num
    p75: Num

    @model_validator(mode="after")
    def _ordered(self) -> "LevelPoint":
        if not (self.p25 <= self.median <= self.p75):
            raise ValueError(f"session {self.session}: need p25 <= median <= p75")
        return self


class BandPoint(StrictModel):
    """Normal-day baseline band (what any ordinary stretch of days does) at one session."""

    session: int = Field(ge=0)
    low: Num
    high: Num

    @model_validator(mode="after")
    def _ordered(self) -> "BandPoint":
        if self.low > self.high:
            raise ValueError(f"session {self.session}: need low <= high")
        return self


class AnalogueLine(StrictModel):
    """One past event's path.

    ``path_rel``: cumulative percent vs the Nifty, session 0 first (empty when the
    subject is the Nifty itself). ``path_abs``: the price level (rupees) the
    subject would be at if it had followed that past event's own percent move
    from today's last close, i.e. rebased so it overlays ``levels_abs``.
    """

    event: str = Field(min_length=1)
    date: date
    path_abs: list[Num] | None = None
    path_rel: list[Num] = Field(default_factory=list)

    @model_validator(mode="after")
    def _same_length(self) -> "AnalogueLine":
        if self.path_abs is not None and self.path_rel and len(self.path_abs) != len(self.path_rel):
            raise ValueError("path_abs and path_rel must have the same number of sessions")
        return self


def _sessions_increasing(points: list, what: str) -> None:
    last = -1
    for p in points:
        if p.session <= last:
            raise ValueError(f"{what}: sessions must be strictly increasing")
        last = p.session


class ScenarioView(StrictModel):
    schema_version: str = SCHEMA_VERSION
    subject: Subject
    scope: Scope
    event_type: str = Field(min_length=1)
    event_title: str = Field(min_length=1)
    event_date: date
    direction: str | None = None
    as_of: date
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 21])
    last_close: Num | None = Field(default=None, gt=0)
    history: list[Bar] = Field(default_factory=list)
    levels_abs: list[LevelPoint] = Field(default_factory=list)
    levels_rel: list[LevelPoint] = Field(default_factory=list)
    baseline_band: list[BandPoint] = Field(default_factory=list)
    analogues: list[AnalogueLine] = Field(default_factory=list)
    n_events: int = Field(default=0, ge=0)
    n_events_subject: int = Field(default=0, ge=0)
    evidence_level: Literal["NONE", "THIN", "SOME", "STRONG"] = "NONE"
    shrunk_to: Literal["stock", "sector", "market"] | None = None
    validation_label: str | None = None
    validation_caveat: str | None = None
    honesty_strip: str = HONESTY_STRIP
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    caption: str = CAPTION

    @field_validator("schema_version")
    @classmethod
    def _version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}, got {v!r}")
        return v

    @field_validator("horizons")
    @classmethod
    def _horizons(cls, v: list[int]) -> list[int]:
        if any(h <= 0 for h in v) or v != sorted(set(v)):
            raise ValueError("horizons must be positive, unique and ascending")
        return v

    @model_validator(mode="after")
    def _shape(self) -> "ScenarioView":
        dates = [b.date for b in self.history]
        if dates != sorted(set(dates)):
            raise ValueError("history bars must be unique and in ascending date order")
        if self.history and self.history[-1].date > self.as_of:
            raise ValueError("history must not run past as_of")
        _sessions_increasing(self.levels_abs, "levels_abs")
        _sessions_increasing(self.levels_rel, "levels_rel")
        _sessions_increasing(self.baseline_band, "baseline_band")
        if self.levels_abs and self.last_close is None:
            raise ValueError("levels_abs needs last_close (leave levels_abs empty when there is no price)")
        if self.n_events_subject > self.n_events:
            raise ValueError("n_events_subject cannot exceed n_events")
        return self

    # -- helpers -------------------------------------------------------------
    def available_bases(self) -> list[Basis]:
        """Bases that have data, so the UI can hide a toggle with nothing behind it."""
        out = []
        if self.levels_abs:
            out.append(Basis.ABSOLUTE)
        if self.levels_rel:
            out.append(Basis.RELATIVE)
        return out

    def level_labels(self) -> dict[str, str]:
        """The three right-axis labels, keyed 'upper', 'median', 'lower'."""
        return {
            "upper": "Illustrative scenario level, upper (p75 of past analogues)",
            "median": "Illustrative scenario level, median (p50 of past analogues)",
            "lower": "Illustrative scenario level, lower (p25 of past analogues)",
        }
