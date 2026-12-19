"""[1] Market Data Agent - OHLCV, NSE indices, sector indices, India VIX.

Source precedence: local 20yr history -> FMP -> synthetic (offline only).
Local first is deliberate. The archive is complete, free, and identical on every
run; the network is none of those things. FMP fills forward-fill gaps and
anything the archive does not cover.

fail_policy is `fail_run`: with no prices there is nothing for the other
seventeen agents to reason about, and a confident-sounding run built on no data
is the worst possible outcome.
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from typing import ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.market import MarketDataOutput, SymbolSeries
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.exceptions import ProviderError
from mirofish.core.registry import register
from mirofish.providers import FMPProvider, LocalHistoryProvider, NSEProvider
from mirofish.providers import synthetic
from mirofish.providers.pit import (
    clip_symbol_series,
    is_live_as_of,
    live_only_reason,
    live_window_days,
)


@register
class MarketDataAgent(DeterministicAgent):
    name: ClassVar[str] = "market_data"
    agent_id: ClassVar[int] = 1
    layer: ClassVar[int] = 1
    description: ClassVar[str] = "OHLCV, NSE indices, sector indices, India VIX"
    output_model: ClassVar[type] = MarketDataOutput

    async def run(self, ctx: RunContext) -> MarketDataOutput:
        lookback = int(self.params.get("lookback_days", 750))
        start = ctx.as_of - timedelta(days=int(lookback * 1.45))  # calendar padding

        out = MarketDataOutput(
            agent_name=self.name, agent_id=self.agent_id,
            as_of=ctx.as_of, benchmark=self.config.benchmark,
        )

        symbols = self.config.all_symbols
        index_symbols = list(self.config.universe.get("index_symbols", {}).values())

        local = LocalHistoryProvider(self.config)
        # FMP needs the internet; local history is a file on disk and works
        # identically whether or not --offline was passed. `offline` used to
        # skip local history entirely and jump straight to synthetic prices,
        # which meant a real 20-year archive sitting on disk was ignored the
        # moment you asked for a demo run. Only the network provider is
        # actually gated on offline now.
        fmp = FMPProvider(self.config) if not ctx.offline else None

        stock_series = await self._gather(symbols, start, ctx.as_of, local, fmp)
        index_series = await self._gather(index_symbols, start, ctx.as_of, local, fmp)

        if not stock_series and not index_series:
            if ctx.offline:
                # No local archive configured/found even in offline mode -
                # this is the one case where synthetic is legitimate: there is
                # truly no real data of any kind to fall back to.
                out.add_warning(
                    "no local history archive found; offline mode has nothing "
                    "real to use, generating synthetic prices as a last resort"
                )
                return self._synthetic(ctx, out, symbols, index_symbols, lookback)
            # Deliberately does NOT fall back to synthetic data here. Silently
            # swapping in fake prices on a live run would mean a demo-quality
            # warning is the only thing standing between a real recommendation
            # and one built on numbers nobody generated on purpose. Fail loudly
            # instead - `mirofish doctor` tells you exactly what to fix.
            raise ProviderError(
                self.name,
                "no real market data available from any provider (local archive, "
                "FMP). Run `mirofish doctor` to see what's misconfigured.",
            )

        out.series = stock_series
        out.index_series = index_series
        out.breadth_universe_size = len(stock_series)
        out.quality = (
            DataQuality.LOCAL_HISTORY if local.available else DataQuality.LIVE
        )

        if not index_series and stock_series:
            self._build_composite_benchmark(out, stock_series)

        await self._attach_vix(out, ctx)
        self._add_evidence(out)

        missing = sorted(set(symbols) - set(stock_series))
        if missing:
            out.add_warning(f"{len(missing)} symbols unavailable: {', '.join(missing[:8])}")
        return out

    # -- fetching ------------------------------------------------------------
    async def _gather(
        self,
        symbols: list[str],
        start: date,
        end: date,
        local: LocalHistoryProvider,
        fmp: FMPProvider | None,
    ) -> dict[str, SymbolSeries]:
        async def one(symbol: str) -> tuple[str, SymbolSeries | None]:
            if local.available:
                series = await asyncio.to_thread(local.fetch_ohlcv, symbol, start, end)
                if series and len(series.bars) > 60:
                    return symbol, series
            if fmp is not None and fmp.available:
                try:
                    return symbol, await fmp.fetch_ohlcv(symbol, start, end)
                except Exception as exc:  # noqa: BLE001
                    self.log.debug("FMP failed for %s: %s", symbol, exc)
            return symbol, None

        results = await asyncio.gather(*(one(s) for s in symbols), return_exceptions=True)
        out: dict[str, SymbolSeries] = {}
        for r in results:
            if isinstance(r, Exception):
                continue
            symbol, series = r
            if series and series.bars:
                # Defence in depth: providers are asked for `end=as_of`, but a
                # vendor `to` filter or a stale cache entry must not be able to
                # smuggle later bars into a historical run.
                series = clip_symbol_series(series, end)
                if series.bars:
                    out[symbol] = series
        return out

    def _build_composite_benchmark(
        self, out: MarketDataOutput, stock_series: dict[str, SymbolSeries]
    ) -> None:
        """Synthesise an equal-weight benchmark when no index series is available.

        Many historical archives ship constituents but no index. Rather than
        degrade risk, rotation and feature engineering - all of which need a
        benchmark - build one by rebasing every constituent to 100 at its first
        observation and averaging.

        Two honest caveats, both surfaced as warnings rather than buried:
          * equal-weight, whereas the NIFTY is free-float market-cap weighted,
            so it will overstate small caps relative to the real index;
          * built from *current* constituents, so it carries survivorship bias -
            companies that were delisted never appear.

        Good enough to measure relative strength and volatility against. Not a
        substitute for the actual index, and labelled COMPOSITE so nobody
        mistakes it for one.
        """
        from mirofish.contracts.market import OHLCVBar

        by_date: dict[date, list[float]] = {}
        for series in stock_series.values():
            if not series.bars:
                continue
            base = series.bars[0].close
            if not base:
                continue
            for bar in series.bars:
                by_date.setdefault(bar.d, []).append(bar.close / base * 100.0)

        # Require a reasonable cross-section so early sparse dates don't create
        # a spiky, meaningless index level.
        min_members = max(5, int(len(stock_series) * 0.5))
        usable = sorted(d for d, vals in by_date.items() if len(vals) >= min_members)
        if len(usable) < 100:
            out.add_warning(
                "no index series available and too few overlapping constituent "
                "observations to build a composite benchmark"
            )
            return

        bars = []
        for d in usable:
            level = sum(by_date[d]) / len(by_date[d])
            bars.append(
                OHLCVBar(
                    symbol=out.benchmark, d=d,
                    open=level, high=level, low=level, close=level, volume=0.0,
                )
            )

        out.index_series[out.benchmark] = SymbolSeries(symbol=out.benchmark, bars=bars)
        out.add_warning(
            f"No index series in the archive. Benchmark '{out.benchmark}' is a "
            f"SYNTHETIC equal-weight composite of {len(stock_series)} current "
            f"constituents ({len(bars)} sessions). Equal-weight, not free-float "
            f"cap-weighted, and survivorship-biased - it is a proxy, not the NIFTY."
        )
        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim="Benchmark is a synthetic equal-weight composite (no index in archive)",
                value=f"{len(stock_series)} constituents, {len(bars)} sessions",
                as_of=out.as_of, provenance=out.quality,
            )
        )
        self.log.warning(
            "built composite benchmark '%s' from %d constituents over %d sessions",
            out.benchmark, len(stock_series), len(bars),
        )

    async def _attach_vix(self, out: MarketDataOutput, ctx: RunContext) -> None:
        # NSE's VIX endpoint (api/allIndices) is a live snapshot only - it has
        # no historical query capability. Calling it for a past --as-of used
        # to silently stamp *today's* real-time VIX onto a historical report
        # (e.g. a 2020-03-23 crash analysis would show today's calm VIX),
        # and the result was cached under a single non-date-scoped key, so it
        # stuck across every subsequent run regardless of date. There is no
        # local historical VIX series in the archive, so for any date other
        # than today, VIX is honestly left unavailable rather than faked.
        window = live_window_days(self.config, self.params)
        if not is_live_as_of(ctx.as_of, window):
            out.add_warning(
                f"India VIX unavailable for historical as_of={ctx.as_of}: "
                + live_only_reason("NSE India VIX", ctx.as_of, window)
                + " No historical VIX series is in the local archive. "
                "Regime/risk logic treats this as missing, not zero."
            )
            return
        if ctx.offline:
            out.add_warning("India VIX skipped (offline mode)")
            return

        nse = NSEProvider(self.config)
        if not nse.available:
            out.add_warning("India VIX unavailable (NSE provider offline)")
            return
        try:
            vix = await nse.fetch_india_vix(ctx.as_of)
        except Exception as exc:  # noqa: BLE001
            self.log.debug("VIX fetch failed: %s", exc)
            vix = None

        if vix:
            out.india_vix = vix.get("last")
            out.india_vix_change_pct = vix.get("change_pct")
        else:
            out.add_warning("India VIX not returned by NSE")

    # -- offline -------------------------------------------------------------
    def _synthetic(
        self,
        ctx: RunContext,
        out: MarketDataOutput,
        symbols: list[str],
        index_symbols: list[str],
        lookback: int,
    ) -> MarketDataOutput:
        for symbol in symbols:
            sector = self.config.sector_of(symbol) or "UNKNOWN"
            profile = synthetic.sector_profile(sector)
            out.series[symbol] = synthetic.generate_series(
                symbol, ctx.as_of, lookback,
                annual_drift=profile["drift"], annual_vol=profile["vol"],
            )
        for symbol in index_symbols:
            out.index_series[symbol] = synthetic.generate_series(
                symbol, ctx.as_of, lookback, start_price=20000.0,
                annual_drift=0.12, annual_vol=0.15,
            )

        vix_series = synthetic.generate_vix(ctx.as_of, lookback)
        out.india_vix = vix_series.last_close
        out.india_vix_change_pct = vix_series.pct_change(1)
        out.breadth_universe_size = len(out.series)
        out.quality = DataQuality.SYNTHETIC
        out.add_warning(
            "SYNTHETIC market data - offline mode. Not usable for any real decision."
        )
        ctx.note("market_data ran in synthetic mode")
        self._add_evidence(out)
        return out

    def _add_evidence(self, out: MarketDataOutput) -> None:
        bench = out.index_series.get(out.benchmark) or next(
            iter(out.index_series.values()), None
        )
        if bench and bench.last_close is not None:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"Benchmark {bench.symbol} last close",
                    value=round(bench.last_close, 2),
                    as_of=out.as_of,
                    provenance=out.quality,
                )
            )
        if out.india_vix is not None:
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim="India VIX",
                    value=round(out.india_vix, 2), as_of=out.as_of,
                    provenance=out.quality,
                )
            )
        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim="Symbols with usable price history",
                value=len(out.series), as_of=out.as_of, provenance=out.quality,
            )
        )
