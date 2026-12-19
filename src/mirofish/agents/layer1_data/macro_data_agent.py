"""[3] Macro Data Agent - RBI repo, CPI, GDP, USD/INR, bond yields, crude.

Each series is fetched independently and a failure in one never blocks the
others: a missing CPI print should degrade the Economist's confidence, not kill
the run. Every gap is recorded so the feature vector's coverage number is honest.

Point-in-time: every series is cut at `date <= as_of` (CPI/GDP additionally by
their publication lag) BEFORE any headline value, rate cycle or trend is
derived, so `repo_rate`, `usdinr`, `crude_brent`, `gsec_10y`... are the values
knowable on `as_of`, never the latest value the vendor happens to serve.
"""

from __future__ import annotations

import asyncio
from typing import ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.macro import MacroDataOutput, MacroPoint, MacroSeries
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register
from mirofish.providers import FMPProvider, MOSPIProvider, RBIProvider, synthetic
from mirofish.providers.pit import DEFAULT_RELEASE_LAG_DAYS, filter_series


@register
class MacroDataAgent(DeterministicAgent):
    name: ClassVar[str] = "macro_data"
    agent_id: ClassVar[int] = 3
    layer: ClassVar[int] = 1
    description: ClassVar[str] = "RBI policy, CPI, GDP, USD/INR, G-sec yields, crude"
    output_model: ClassVar[type] = MacroDataOutput

    async def run(self, ctx: RunContext) -> MacroDataOutput:
        out = MacroDataOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of
        )
        wanted = list(self.params.get("series", []))

        if ctx.offline:
            defs = self.config.universe.get("macro_series", {})
            for sid in wanted:
                meta = defs.get(sid, {})
                out.series[sid] = filter_series(
                    synthetic.generate_macro(
                        sid, sid.replace("_", " ").title(),
                        meta.get("unit", "percent"), meta.get("freq", "monthly"), ctx.as_of,
                    ),
                    ctx.as_of,
                )
            out.quality = DataQuality.SYNTHETIC
            out.add_warning("SYNTHETIC macro data - offline mode")
            self._snapshot(out)
            return out

        rbi = RBIProvider(self.config)
        mospi = MOSPIProvider(self.config)
        fmp = FMPProvider(self.config)

        as_of = ctx.as_of
        tasks = {
            "repo_rate": self._safe(rbi.fetch_repo_rate(as_of)),
            "gsec_10y": self._safe(rbi.fetch_gsec_yield("10Y", as_of)),
            "cpi_yoy": self._safe(
                mospi.fetch_cpi(int(self.params.get("lookback_months", 60)), as_of)
            ),
            "gdp_yoy": self._safe(mospi.fetch_gdp(as_of=as_of)),
        }
        if fmp.available:
            tasks["usdinr"] = self._safe(
                self._fx_series(fmp, "USDINR", "USD/INR", "rate", as_of)
            )
            tasks["crude_brent"] = self._safe(
                self._fx_series(fmp, "BZUSD", "Brent Crude", "usd", as_of)
            )

        results = await asyncio.gather(*tasks.values())
        missing: list[str] = []
        for sid, series in zip(tasks.keys(), results, strict=True):
            if sid not in wanted:
                continue
            if isinstance(series, MacroSeries):
                # Final point-in-time gate, independent of what each provider
                # promised: nothing dated after as_of (or not yet published)
                # may reach the output or any value derived from it.
                series = filter_series(series, as_of, DEFAULT_RELEASE_LAG_DAYS.get(sid, 0))
            if isinstance(series, MacroSeries) and series.points:
                out.series[sid] = series
            else:
                missing.append(sid)

        if missing:
            out.add_warning(
                f"macro series unavailable: {', '.join(missing)} "
                f"(India's official macro sources publish HTML/XLS, not JSON APIs - "
                f"see docs/data_sources.md)"
            )
        repo = out.series.get("repo_rate")
        if repo and repo.source == "rbi_static_table":
            gap = (as_of - RBIProvider.static_table_last_date()).days
            if gap > 365:
                out.add_warning(
                    f"repo_rate comes from the hand-maintained static table whose "
                    f"newest decision is {RBIProvider.static_table_last_date()} "
                    f"({gap} days before as_of); later MPC decisions are not in it, "
                    f"so the value may be stale."
                )
        out.quality = DataQuality.LIVE if out.series else DataQuality.MISSING

        self._snapshot(out, rbi=rbi)
        return out

    # -- helpers -------------------------------------------------------------
    async def _safe(self, coro):
        try:
            return await coro
        except Exception as exc:  # noqa: BLE001
            self.log.debug("macro fetch failed: %s", exc)
            return None

    async def _fx_series(
        self, fmp: FMPProvider, pair: str, name: str, unit: str, as_of=None
    ) -> MacroSeries | None:
        rows = await fmp.fetch_fx(pair, as_of)
        if not rows:
            return None
        return MacroSeries(
            series_id=pair.lower(), name=name, unit=unit, freq="daily",
            points=[MacroPoint(d=d, value=v) for d, v in rows], source="fmp",
        )

    def _snapshot(self, out: MacroDataOutput, rbi: RBIProvider | None = None) -> None:
        """Populate the flat convenience fields and the derived regime labels."""
        out.repo_rate = out.latest("repo_rate")
        out.cpi_yoy = out.latest("cpi_yoy")
        out.gdp_yoy = out.latest("gdp_yoy")
        out.usdinr = out.latest("usdinr")
        out.gsec_10y = out.latest("gsec_10y")
        out.crude_brent = out.latest("crude_brent")

        repo = out.series.get("repo_rate")
        # `rbi.rate_cycle` reads the static table as of out.as_of; only valid
        # when that table is the series' source. Otherwise use the (already
        # as_of-filtered) series itself.
        out.rate_cycle = (
            rbi.rate_cycle(out.as_of)
            if rbi and repo is not None and repo.source == "rbi_static_table"
            else _cycle_from_series(repo)
        )

        if out.cpi_yoy is not None:
            # RBI's flexible inflation target: 4% +/- 2%.
            if out.cpi_yoy > 6.0:
                out.inflation_regime = "ABOVE_TARGET"
            elif out.cpi_yoy < 2.0:
                out.inflation_regime = "BELOW_TARGET"
            else:
                out.inflation_regime = "IN_BAND"

        usd = out.series.get("usdinr")
        if usd:
            trend = usd.trend(21)
            out.currency_pressure = {
                "RISING": "DEPRECIATING", "FALLING": "APPRECIATING", "STABLE": "STABLE",
            }.get(trend or "", None)

        if out.gsec_10y is not None and out.repo_rate is not None:
            spread = out.gsec_10y - out.repo_rate
            out.yield_curve_note = (
                f"10Y G-sec at {out.gsec_10y:.2f}% vs repo {out.repo_rate:.2f}% "
                f"(spread {spread:+.2f}pp)"
            )

        for label, value, unit in (
            ("RBI policy repo rate", out.repo_rate, "%"),
            ("CPI inflation YoY", out.cpi_yoy, "%"),
            ("GDP growth YoY", out.gdp_yoy, "%"),
            ("USD/INR", out.usdinr, ""),
            ("10Y G-sec yield", out.gsec_10y, "%"),
        ):
            if value is not None:
                out.evidence.append(
                    Evidence(
                        source_agent=self.name, claim=label,
                        value=f"{value:.2f}{unit}", as_of=out.as_of,
                        provenance=out.quality,
                    )
                )


def _cycle_from_series(series: MacroSeries | None) -> str:
    if not series or len(series.points) < 2:
        return "ON_HOLD"
    delta = series.points[-1].value - series.points[-2].value
    if delta > 0.05:
        return "TIGHTENING"
    if delta < -0.05:
        return "EASING"
    return "ON_HOLD"
