"""Contracts for Agent [3] Macro Data."""

from __future__ import annotations

from datetime import date

from pydantic import Field

from mirofish.contracts.base import AgentOutput, StrictModel


class MacroPoint(StrictModel):
    d: date
    value: float


class MacroSeries(StrictModel):
    series_id: str
    name: str
    unit: str
    freq: str
    points: list[MacroPoint] = Field(default_factory=list)
    source: str = "unknown"

    @property
    def latest(self) -> MacroPoint | None:
        return self.points[-1] if self.points else None

    @property
    def latest_value(self) -> float | None:
        p = self.latest
        return p.value if p else None

    def change(self, periods: int = 1) -> float | None:
        if len(self.points) <= periods:
            return None
        return self.points[-1].value - self.points[-1 - periods].value

    def trend(self, periods: int = 3) -> str | None:
        """RISING | FALLING | STABLE over the last `periods` observations."""
        if len(self.points) <= periods:
            return None
        delta = self.points[-1].value - self.points[-1 - periods].value
        scale = abs(self.points[-1 - periods].value) or 1.0
        rel = delta / scale
        if rel > 0.02:
            return "RISING"
        if rel < -0.02:
            return "FALLING"
        return "STABLE"


class MacroDataOutput(AgentOutput):
    """[3] Macro Data Agent."""

    as_of: date
    series: dict[str, MacroSeries] = Field(default_factory=dict)

    # Convenience snapshot - populated by the agent for fast downstream access
    repo_rate: float | None = None
    cpi_yoy: float | None = None
    gdp_yoy: float | None = None
    usdinr: float | None = None
    gsec_10y: float | None = None
    crude_brent: float | None = None

    rate_cycle: str | None = None        # TIGHTENING | EASING | ON_HOLD
    inflation_regime: str | None = None  # ABOVE_TARGET | IN_BAND | BELOW_TARGET
    currency_pressure: str | None = None # DEPRECIATING | STABLE | APPRECIATING
    yield_curve_note: str | None = None

    def latest(self, series_id: str) -> float | None:
        s = self.series.get(series_id)
        return s.latest_value if s else None
