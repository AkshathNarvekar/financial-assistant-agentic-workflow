"""Typed envelopes through which other agents feed MiroFish CONTEXT.

Rule: context is descriptive only. A slice may be shown next to the scenario
levels and quoted in the narration, but it never becomes a trading signal, never
changes a computed number, and never feeds a ranking. A slice that is not
connected stays missing (``None`` in the bundle, ``NOT_CONNECTED`` on the chip);
it is never filled with a default.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

from pydantic import Field, field_validator, model_validator

from mirofish.contracts.base import DataQuality, LabelledEnum, StrictModel, utcnow
from mirofish.contracts.scope import Scope

SCHEMA_VERSION = "1.0"


class ContextSlice(LabelledEnum):
    MACRO = "macro"
    BREADTH = "breadth"
    CYCLE = "cycle"
    PRICE_BAND = "price_band"
    FORENSICS = "forensics"


class SourceKind(LabelledEnum):
    FIXTURE = "fixture"   # canned sample shipped with the repo
    BUILTIN = "builtin"   # computed in-process from local data
    HTTP = "http"         # fetched from another service


class ConnectionStatus(LabelledEnum):
    CONNECTED = "CONNECTED"
    SAMPLE = "SAMPLE"
    NOT_CONNECTED = "NOT_CONNECTED"


class Source(StrictModel):
    kind: SourceKind
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


def _json_native(v: dict[str, Any], what: str) -> dict[str, Any]:
    try:
        json.dumps(v, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must hold JSON-native values only (no dates, NaN or objects): {exc}") from exc
    return v


class Envelope(StrictModel):
    """One slice of context from one producing agent."""

    schema_version: str = SCHEMA_VERSION
    slice: ContextSlice
    status: ConnectionStatus
    source: Source | None = None
    quality: DataQuality
    as_of: date | None = None
    fetched_at: datetime | None = None
    summary: str = Field(default="", max_length=300, description="One plain sentence.")
    tags: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    max_age_days: int | None = Field(
        default=None, ge=0,
        description="Oldest acceptable as_of, in calendar days before the run date; None = no limit.",
    )

    @field_validator("schema_version")
    @classmethod
    def _version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}, got {v!r}")
        return v

    @field_validator("scores")
    @classmethod
    def _scores_finite(cls, v: dict[str, float]) -> dict[str, float]:
        _json_native(v, "scores")
        return v

    @field_validator("payload")
    @classmethod
    def _payload_json(cls, v: dict[str, Any]) -> dict[str, Any]:
        return _json_native(v, "payload")

    @field_validator("summary")
    @classmethod
    def _summary_single_line(cls, v: str) -> str:
        if "\n" in v or "\r" in v:
            raise ValueError("summary must be one plain sentence on one line")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "Envelope":
        if self.status is ConnectionStatus.NOT_CONNECTED:
            if self.quality is not DataQuality.MISSING:
                raise ValueError("a NOT_CONNECTED envelope must have quality MISSING")
            if self.scores or self.payload or self.as_of is not None:
                raise ValueError("a NOT_CONNECTED envelope must not carry scores, payload or as_of")
        else:
            if self.quality is DataQuality.MISSING:
                raise ValueError(f"a {self.status.value} envelope cannot have quality MISSING")
            if self.source is None:
                raise ValueError(f"a {self.status.value} envelope needs a source")
            if not self.summary:
                raise ValueError(f"a {self.status.value} envelope needs a one-sentence summary")
        return self

    def check_point_in_time(self, run_as_of: date) -> list[str]:
        """Problems that make this slice unsafe to use for a run dated ``run_as_of``.

        Returns an empty list when clean; never raises. A NOT_CONNECTED slice has
        no problems (it is simply absent).
        """
        if self.status is ConnectionStatus.NOT_CONNECTED:
            return []
        who = self.slice.value
        problems: list[str] = []
        if self.as_of is None:
            problems.append(f"{who}: no as_of date, so it cannot be shown to be point-in-time")
        elif self.as_of > run_as_of:
            problems.append(f"{who}: as_of {self.as_of} is later than the run date {run_as_of} (look-ahead)")
        elif self.max_age_days is not None and (run_as_of - self.as_of).days > self.max_age_days:
            problems.append(
                f"{who}: as_of {self.as_of} is {(run_as_of - self.as_of).days} days old, "
                f"beyond the {self.max_age_days}-day limit"
            )
        if self.quality is DataQuality.SYNTHETIC:
            problems.append(f"{who}: synthetic data (sample only, not for decisions)")
        return problems


_SLICE_FIELDS = tuple(s.value for s in ContextSlice)


class ContextBundle(StrictModel):
    """All context slices for one scope and one run date. ``None`` = not connected."""

    schema_version: str = SCHEMA_VERSION
    scope: Scope
    as_of: date
    macro: Envelope | None = None
    breadth: Envelope | None = None
    cycle: Envelope | None = None
    price_band: Envelope | None = None
    forensics: Envelope | None = None
    built_at: datetime = Field(default_factory=utcnow)

    @field_validator("schema_version")
    @classmethod
    def _version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}, got {v!r}")
        return v

    @model_validator(mode="after")
    def _slice_matches_field(self) -> "ContextBundle":
        for name in _SLICE_FIELDS:
            env = getattr(self, name)
            if env is not None and env.slice.value != name:
                raise ValueError(f"field {name!r} holds an envelope for slice {env.slice.value!r}")
        return self

    def envelope(self, slice_: ContextSlice) -> Envelope | None:
        return getattr(self, ContextSlice(slice_).value)

    def chips(self) -> list[dict[str, Any]]:
        """One JSON-friendly dict per slice, in ContextSlice order, for the UI chips.

        Keys: slice, status, summary, source, as_of, quality. A missing slice is
        {status: 'NOT_CONNECTED', quality: 'MISSING', source: None, as_of: None}.
        """
        out: list[dict[str, Any]] = []
        for s in ContextSlice:
            env = self.envelope(s)
            if env is None or env.status is ConnectionStatus.NOT_CONNECTED:
                out.append({
                    "slice": s.value, "status": ConnectionStatus.NOT_CONNECTED.value,
                    "summary": "Not connected.", "source": None, "as_of": None,
                    "quality": DataQuality.MISSING.value,
                })
            else:
                out.append({
                    "slice": s.value, "status": env.status.value, "summary": env.summary,
                    "source": env.source.name if env.source else None,
                    "as_of": env.as_of.isoformat() if env.as_of else None,
                    "quality": env.quality.value,
                })
        return out

    def connected_count(self) -> int:
        """Slices with status CONNECTED (SAMPLE and NOT_CONNECTED do not count)."""
        return sum(
            1 for s in ContextSlice
            if (e := self.envelope(s)) is not None and e.status is ConnectionStatus.CONNECTED
        )

    def point_in_time_problems(self) -> dict[str, list[str]]:
        """Per-slice problems against this bundle's own ``as_of``; clean slices are omitted."""
        res: dict[str, list[str]] = {}
        for s in ContextSlice:
            env = self.envelope(s)
            if env is not None:
                probs = env.check_point_in_time(self.as_of)
                if probs:
                    res[s.value] = probs
        return res
