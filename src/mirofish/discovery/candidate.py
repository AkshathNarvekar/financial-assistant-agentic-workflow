"""One screened stock and the evidence behind its score.

Mirrors the discipline of `mirofish.contracts.base.Evidence` - every claim on
a candidate is traceable to a real computation or explicitly flagged as
unavailable, never silently defaulted.
"""

from __future__ import annotations

from mirofish.contracts.base import DataQuality, Evidence, StrictModel
from pydantic import Field


class SignalScore(StrictModel):
    """One of the four brief-defined signals for a single stock."""

    name: str
    available: bool
    score: float | None = None          # -1..+1, None if unavailable
    detail: str = ""
    quality: DataQuality = DataQuality.LOCAL_HISTORY


class Candidate(StrictModel):
    symbol: str
    company_name: str = ""

    fundamentals: SignalScore
    liquidity: SignalScore
    institutional_interest: SignalScore
    hype: SignalScore                    # negative score = hyped, penalised

    composite_score: float = 0.0
    rank: int = 0

    evidence: list[Evidence] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)
