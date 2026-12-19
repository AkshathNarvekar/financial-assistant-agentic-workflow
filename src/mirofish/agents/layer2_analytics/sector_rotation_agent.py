"""[7] Sector Rotation Agent - relative strength and leadership.

Relative strength is measured against the benchmark over three horizons
(21/63/126 sessions) and blended with decaying weights, so a sector that is
strong today but weak all quarter does not read as "leading".

The momentum_state classification (LEADING / IMPROVING / WEAKENING / LAGGING)
is the standard four-quadrant RRG framing: level of RS on one axis, direction of
RS on the other.
"""

from __future__ import annotations

import statistics
from typing import ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.market import (
    MarketDataOutput,
    SectorRotationOutput,
    SectorStrength,
    SymbolSeries,
)
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register

# Blend weights: recent horizons matter more, but not overwhelmingly.
_HORIZON_WEIGHTS = {21: 0.5, 63: 0.3, 126: 0.2}


@register
class SectorRotationAgent(DeterministicAgent):
    name: ClassVar[str] = "sector_rotation"
    agent_id: ClassVar[int] = 7
    layer: ClassVar[int] = 2
    description: ClassVar[str] = "Sector relative strength, leadership and rotation"
    output_model: ClassVar[type] = SectorRotationOutput

    async def run(self, ctx: RunContext) -> SectorRotationOutput:
        market = ctx.require("market_data", MarketDataOutput, self.name)

        out = SectorRotationOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, quality=market.quality,
        )

        benchmark = market.index_series.get(market.benchmark) or next(
            iter(market.index_series.values()), None
        )
        if benchmark is None:
            out.quality = DataQuality.MISSING
            out.add_warning("no benchmark series; relative strength cannot be computed")
            return out

        lookbacks = [int(x) for x in self.params.get("rs_lookbacks", [21, 63, 126])]

        for sector, meta in self.config.sectors.items():
            strength = self._sector_strength(sector, meta, market, benchmark, lookbacks)
            if strength is not None:
                out.sectors[sector] = strength

        if not out.sectors:
            out.quality = DataQuality.MISSING
            out.add_warning("no sector had sufficient constituent data")
            return out

        self._rank_and_classify(out)
        self._detect_rotation(out)
        self._evidence(out)
        return out

    def degraded_output(self, ctx: RunContext, reason: str) -> SectorRotationOutput:
        return SectorRotationOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, quality=DataQuality.MISSING,
        )

    # -- computation ---------------------------------------------------------
    def _sector_strength(
        self,
        sector: str,
        meta: dict,
        market: MarketDataOutput,
        benchmark: SymbolSeries,
        lookbacks: list[int],
    ) -> SectorStrength | None:
        """Prefer the sector index; fall back to an equal-weight constituent basket."""
        index_key = meta.get("index")
        index_symbol = self.config.universe.get("index_symbols", {}).get(index_key)
        series = market.index_series.get(index_symbol) if index_symbol else None

        returns: dict[int, float] = {}

        if series is not None and len(series.bars) > max(lookbacks):
            for lb in lookbacks:
                r = series.pct_change(lb)
                if r is not None:
                    returns[lb] = r
        else:
            constituents = [
                market.series[s] for s in meta.get("constituents", []) if s in market.series
            ]
            if len(constituents) < 2:
                return None
            for lb in lookbacks:
                vals = [c.pct_change(lb) for c in constituents]
                vals = [v for v in vals if v is not None]
                if vals:
                    returns[lb] = statistics.mean(vals)

        if not returns:
            return None

        rs: dict[int, float] = {}
        for lb, sector_ret in returns.items():
            bench_ret = benchmark.pct_change(lb)
            if bench_ret is None:
                continue
            rs[lb] = round(sector_ret - bench_ret, 3)   # excess return, in pp

        if not rs:
            return None

        weight_sum = sum(_HORIZON_WEIGHTS.get(lb, 0.2) for lb in rs)
        composite = sum(v * _HORIZON_WEIGHTS.get(lb, 0.2) for lb, v in rs.items()) / weight_sum

        return SectorStrength(
            sector=sector,
            rs_21d=rs.get(21),
            rs_63d=rs.get(63),
            rs_126d=rs.get(126),
            composite_rs=round(composite, 3),
        )

    def _rank_and_classify(self, out: SectorRotationOutput) -> None:
        ordered = sorted(
            out.sectors.values(),
            key=lambda s: s.composite_rs if s.composite_rs is not None else -999,
            reverse=True,
        )
        for rank, strength in enumerate(ordered, start=1):
            strength.rank = rank
            level = strength.composite_rs or 0.0
            # Direction of travel: is short-horizon RS better than long-horizon RS?
            momentum = (strength.rs_21d or 0.0) - (strength.rs_126d or 0.0)

            if level > 0 and momentum >= 0:
                strength.momentum_state = "LEADING"
            elif level <= 0 and momentum > 0:
                strength.momentum_state = "IMPROVING"
            elif level > 0 and momentum < 0:
                strength.momentum_state = "WEAKENING"
            else:
                strength.momentum_state = "LAGGING"

        top_n = int(self.params.get("leadership_top_n", 3))
        out.leaders = [s.sector for s in ordered[:top_n]]
        out.laggards = [s.sector for s in ordered[-top_n:]][::-1]

    def _detect_rotation(self, out: SectorRotationOutput) -> None:
        improving = [s.sector for s in out.sectors.values() if s.momentum_state == "IMPROVING"]
        weakening = [s.sector for s in out.sectors.values() if s.momentum_state == "WEAKENING"]
        out.rotation_detected = bool(improving and weakening)

        if out.rotation_detected:
            out.rotation_narrative = (
                f"Capital appears to be rotating out of {', '.join(weakening[:3])} "
                f"and into {', '.join(improving[:3])}. "
                f"Current leadership: {', '.join(out.leaders)}."
            )
        else:
            out.rotation_narrative = (
                f"No clear rotation. Leadership remains with {', '.join(out.leaders)}."
            )

    def _evidence(self, out: SectorRotationOutput) -> None:
        out.evidence.append(
            Evidence(
                source_agent=self.name, claim="Sector leadership (composite RS rank)",
                value=", ".join(out.leaders), as_of=out.as_of, provenance=out.quality,
            )
        )
        out.evidence.append(
            Evidence(
                source_agent=self.name, claim="Weakest sectors",
                value=", ".join(out.laggards), as_of=out.as_of, provenance=out.quality,
            )
        )
        for sector in out.leaders[:2]:
            s = out.sectors[sector]
            if s.composite_rs is not None:
                out.evidence.append(
                    Evidence(
                        source_agent=self.name,
                        claim=f"{sector} relative strength vs benchmark ({s.momentum_state})",
                        value=f"{s.composite_rs:+.2f}pp",
                        as_of=out.as_of, provenance=out.quality,
                    )
                )
