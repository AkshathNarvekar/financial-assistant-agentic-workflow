"""Core small-cap discovery scan.

Implements the four signals named in the brief - "improving fundamentals,
liquidity expansion, and institutional interest, while avoiding hype" -
against the full local archive (up to 501 symbols), not just the ~64
large-cap names tracked by the macro pipeline.

Design discipline, matching the rest of the codebase:
  * Every signal is computed from real data, or explicitly flagged
    unavailable. Never fabricated to fill a gap.
  * Liquidity and hype are fully computable from local OHLCV alone -
    these always run, offline or online, at zero cost.
  * Fundamentals need FMP's quarterly statements - best-effort, network
    dependent, flagged per-stock if it fails.
  * Institutional interest uses FMP's v4 institutional-ownership-percent
    endpoint (quarter-over-quarter tracked ownership change). This is gated
    on FMP plan tier - on a free/starter key it will typically come back
    empty, in which case the signal is reported UNAVAILABLE for that stock
    rather than approximated or defaulted to zero.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from datetime import date
from typing import Any

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.market import SymbolSeries
from mirofish.discovery.candidate import Candidate, SignalScore
from mirofish.providers.local_history import LocalHistoryProvider

log = logging.getLogger(__name__)


@dataclass
class ScreenerConfig:
    liquidity_recent_days: int = 20
    liquidity_baseline_days: int = 60
    hype_lookback_days: int = 21
    hype_threshold_pct: float = 35.0          # a 21-day run of this size is "already discovered"
    quiet_vol_lookback_days: int = 63
    min_bars_required: int = 90
    top_n: int = 15
    use_fmp_fundamentals: bool = True
    use_fmp_institutional: bool = True
    fmp_concurrency: int = 15
    # How many stocks survive the (fast, local-only) liquidity+hype screen
    # before we spend network calls enriching them with FMP. Without this,
    # every symbol that clears the local screen - which can be hundreds -
    # gets 2 FMP round trips each, which is what makes a full 501-symbol
    # scan slow. Only the most promising candidates need the expensive calls.
    enrich_pool_size: int = 60


class DiscoveryScreener:
    def __init__(self, config: Any = None, screener_config: ScreenerConfig | None = None):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        self.sc = screener_config or ScreenerConfig()
        self.local = LocalHistoryProvider(self.config)

    # -- entry point -----------------------------------------------------
    async def scan(self, as_of: date, symbols: list[str] | None = None) -> list[Candidate]:
        if not self.local.available:
            raise RuntimeError(
                f"local history archive unavailable: {self.local.unavailable_reason()}"
            )

        universe = symbols or self.local.symbols()
        log.info("scanning %d symbols for discovery signals", len(universe))

        candidates: list[Candidate] = []
        for symbol in universe:
            series = self.local.fetch_ohlcv(symbol, end=as_of)
            if not series or len(series.bars) < self.sc.min_bars_required:
                continue
            cand = self._screen_one(symbol, series, as_of)
            if cand is not None:
                candidates.append(cand)

        log.info("%d symbols passed the local liquidity/hype screen", len(candidates))

        # Rank on local-only signals first, then only spend FMP calls on the
        # top slice - this is what keeps a full-archive scan fast.
        needs_enrichment = self.sc.use_fmp_fundamentals or self.sc.use_fmp_institutional
        if needs_enrichment:
            self._rank(candidates)  # provisional, liquidity/hype only
            pool_size = max(self.sc.enrich_pool_size, self.sc.top_n)
            pool = candidates[:pool_size]
            skipped = candidates[pool_size:]
            log.info("enriching top %d of %d candidates via FMP", len(pool), len(candidates))
        else:
            pool, skipped = candidates, []

        if self.sc.use_fmp_fundamentals:
            await self._enrich_fundamentals(pool)
        else:
            for c in candidates:
                c.fundamentals = SignalScore(
                    name="fundamentals", available=False,
                    detail="fundamental enrichment disabled for this run",
                    quality=DataQuality.MISSING,
                )

        if self.sc.use_fmp_institutional:
            await self._enrich_institutional(pool)
        else:
            for c in candidates:
                c.institutional_interest = SignalScore(
                    name="institutional_interest", available=False,
                    detail="institutional enrichment disabled for this run",
                    quality=DataQuality.MISSING,
                )

        for c in skipped:
            c.add_warning(
                f"not in top {pool_size if needs_enrichment else 0} by liquidity/hype - "
                "fundamentals/institutional enrichment skipped for scan speed"
            )

        self._rank(pool + skipped)
        return (pool + skipped)[: self.sc.top_n]

    # -- signals computable from local OHLCV alone ------------------------
    def _screen_one(self, symbol: str, series: SymbolSeries, as_of: date) -> Candidate | None:
        closes = [b.close for b in series.bars]
        volumes = [b.volume for b in series.bars]

        liquidity = self._liquidity_signal(volumes)
        hype = self._hype_signal(closes)
        quiet = self._quiet_accumulation_note(closes, volumes)

        cand = Candidate(
            symbol=symbol,
            fundamentals=SignalScore(name="fundamentals", available=False, quality=DataQuality.MISSING),
            liquidity=liquidity,
            institutional_interest=SignalScore(
                name="institutional_interest", available=False, quality=DataQuality.MISSING
            ),
            hype=hype,
        )
        if quiet:
            cand.add_warning(quiet)

        cand.evidence.append(
            Evidence(
                source_agent="discovery.liquidity", claim="Volume trend (recent vs baseline)",
                value=liquidity.detail, as_of=as_of, provenance=DataQuality.LOCAL_HISTORY,
            )
        )
        cand.evidence.append(
            Evidence(
                source_agent="discovery.hype", claim=f"{self.sc.hype_lookback_days}-day return",
                value=hype.detail, as_of=as_of, provenance=DataQuality.LOCAL_HISTORY,
            )
        )
        return cand

    def _liquidity_signal(self, volumes: list[float]) -> SignalScore:
        recent = volumes[-self.sc.liquidity_recent_days:]
        baseline_window = volumes[
            -(self.sc.liquidity_recent_days + self.sc.liquidity_baseline_days): -self.sc.liquidity_recent_days
        ]
        if not recent or not baseline_window:
            return SignalScore(
                name="liquidity", available=False, detail="insufficient history",
                quality=DataQuality.MISSING,
            )

        recent_avg = statistics.mean(recent)
        baseline_avg = statistics.mean(baseline_window) or 1.0
        ratio = recent_avg / baseline_avg if baseline_avg > 0 else 1.0

        # Map ratio to a -1..+1 score, log-scaled so it stays continuous instead
        # of pinning every stock past a low bar to the same value. Saturates at
        # an 8x ratio (score +1.0) / 0.125x (score -1.0) rather than 2x, which
        # was clamping most "elevated volume" stocks to an identical +1.00 and
        # made the ranking indistinguishable from a pass/fail bar.
        import math

        score = max(-1.0, min(1.0, math.log(max(ratio, 0.01), 2.0) / 3.0))
        return SignalScore(
            name="liquidity", available=True, score=round(score, 3),
            detail=(
                f"{self.sc.liquidity_recent_days}d avg volume {recent_avg:,.0f} vs "
                f"prior {self.sc.liquidity_baseline_days}d avg {baseline_avg:,.0f} "
                f"({ratio:.2f}x)"
            ),
            quality=DataQuality.LOCAL_HISTORY,
        )

    def _hype_signal(self, closes: list[float]) -> SignalScore:
        n = self.sc.hype_lookback_days
        if len(closes) <= n or closes[-1 - n] <= 0:
            return SignalScore(
                name="hype", available=False, detail="insufficient history",
                quality=DataQuality.MISSING,
            )
        move_pct = (closes[-1] / closes[-1 - n] - 1.0) * 100.0

        # Continuous penalty instead of a hard step at hype_threshold_pct - a
        # step function meant every stock below the bar tied at exactly 0.00,
        # which erased any distinction between "flat" and "quietly building."
        # Penalty ramps smoothly from 0 at 0% move to -1.0 at 2x the threshold,
        # in either direction (a big drop is also "already discovered," just
        # in the other direction).
        penalty = -min(1.0, abs(move_pct) / (self.sc.hype_threshold_pct * 2))
        note = "already discovered, not early" if abs(move_pct) >= self.sc.hype_threshold_pct else "no hype penalty"
        return SignalScore(
            name="hype", available=True, score=round(penalty, 3),
            detail=f"{n}d move {move_pct:+.1f}% - {note}",
            quality=DataQuality.LOCAL_HISTORY,
        )

    def _quiet_accumulation_note(self, closes: list[float], volumes: list[float]) -> str | None:
        """Flag the specific pattern the brief is really asking for: rising
        volume without a large price move yet - accumulation before discovery.
        Informational only (folded into the liquidity/hype narrative, not a
        separate scored signal, since it's a combination of the two above).
        """
        n = self.sc.quiet_vol_lookback_days
        if len(closes) <= n:
            return None
        price_move = abs((closes[-1] / closes[-1 - n] - 1.0) * 100.0) if closes[-1 - n] else 0.0
        if price_move < 10.0 and len(volumes) > self.sc.liquidity_recent_days * 2:
            recent_vol = statistics.mean(volumes[-self.sc.liquidity_recent_days:])
            older_vol = statistics.mean(
                volumes[-(self.sc.liquidity_recent_days * 2): -self.sc.liquidity_recent_days]
            ) or 1.0
            if recent_vol > older_vol * 1.3:
                return (
                    f"quiet accumulation pattern: price flat ({price_move:.1f}% over {n}d) "
                    f"while volume rose {recent_vol / older_vol:.2f}x - classic pre-discovery signature"
                )
        return None

    # -- fundamentals (FMP, best-effort) ----------------------------------
    async def _enrich_fundamentals(self, candidates: list[Candidate]) -> None:
        import asyncio

        from mirofish.providers.fmp import FMPProvider

        fmp = FMPProvider(self.config)
        if not fmp.available:
            for c in candidates:
                c.fundamentals = SignalScore(
                    name="fundamentals", available=False,
                    detail=f"FMP unavailable: {fmp.unavailable_reason() if hasattr(fmp, 'unavailable_reason') else 'no API key'}",
                    quality=DataQuality.MISSING,
                )
            return

        sem = asyncio.Semaphore(self.sc.fmp_concurrency)

        async def one(c: Candidate) -> None:
            async with sem:
                try:
                    income = await fmp.fetch_income_statement(c.symbol, limit=6)
                    metrics = await fmp.fetch_key_metrics(c.symbol, limit=6)
                    c.fundamentals = self._fundamental_trend_score(income, metrics)
                except Exception as exc:  # noqa: BLE001
                    c.fundamentals = SignalScore(
                        name="fundamentals", available=False,
                        detail=f"FMP fetch failed: {exc}", quality=DataQuality.MISSING,
                    )

        await asyncio.gather(*(one(c) for c in candidates))

    async def _enrich_institutional(self, candidates: list[Candidate]) -> None:
        import asyncio

        from mirofish.providers.fmp import FMPProvider

        fmp = FMPProvider(self.config)
        if not fmp.available:
            for c in candidates:
                c.institutional_interest = SignalScore(
                    name="institutional_interest", available=False,
                    detail=f"FMP unavailable: {fmp.unavailable_reason() if hasattr(fmp, 'unavailable_reason') else 'no API key'}",
                    quality=DataQuality.MISSING,
                )
            return

        sem = asyncio.Semaphore(self.sc.fmp_concurrency)

        async def one(c: Candidate) -> None:
            async with sem:
                try:
                    rows = await fmp.fetch_institutional_ownership(c.symbol)
                    c.institutional_interest = self._institutional_trend_score(rows)
                except Exception as exc:  # noqa: BLE001
                    c.institutional_interest = SignalScore(
                        name="institutional_interest", available=False,
                        detail=f"FMP institutional ownership fetch failed: {exc}",
                        quality=DataQuality.MISSING,
                    )

        await asyncio.gather(*(one(c) for c in candidates))

        for c in candidates:
            if not c.institutional_interest.available:
                c.add_warning(
                    "institutional_interest: FMP returned no ownership data for this symbol "
                    "(likely requires a higher FMP plan tier, or the symbol has no tracked "
                    "13F-style filers) - reported as unavailable, not zero."
                )

    def _institutional_trend_score(self, rows: list[dict[str, Any]]) -> SignalScore:
        """Score the DIRECTION of institutional ownership change across the
        most recent tracked quarters - rising ownership = growing
        institutional interest, exactly as the brief names it.
        """
        if len(rows) < 2:
            return SignalScore(
                name="institutional_interest", available=False,
                detail="fewer than 2 quarters of ownership data returned by FMP",
                quality=DataQuality.MISSING,
            )

        # rows are oldest-first (see fetch_institutional_ownership).
        pct_values = [
            r.get("ownershipPercent") for r in rows[-4:] if r.get("ownershipPercent") is not None
        ]
        if len(pct_values) < 2:
            return SignalScore(
                name="institutional_interest", available=False,
                detail="ownership percent field missing from FMP response",
                quality=DataQuality.MISSING,
            )

        change = pct_values[-1] - pct_values[0]
        # A +/-5 percentage-point swing in tracked institutional ownership
        # over the window is treated as a saturating move; most real moves
        # are much smaller than this, so this stays sensitive in practice.
        score = max(-1.0, min(1.0, change / 5.0))
        return SignalScore(
            name="institutional_interest", available=True, score=round(score, 3),
            detail=(
                f"tracked institutional ownership {pct_values[0]:.2%} -> "
                f"{pct_values[-1]:.2%} ({change:+.2%} over {len(pct_values)} quarters)"
            ),
            quality=DataQuality.LIVE,
        )

    def _fundamental_trend_score(
        self, income: list[dict[str, Any]], metrics: list[dict[str, Any]]
    ) -> SignalScore:
        """Score the DIRECTION of change across recent quarters, not a
        snapshot - "improving fundamentals" is a trend claim.
        """
        if len(income) < 3:
            return SignalScore(
                name="fundamentals", available=False,
                detail="fewer than 3 quarters of income statement data", quality=DataQuality.MISSING,
            )

        # FMP returns newest-first.
        recent_first = income[:4]
        net_incomes = [q.get("netIncome") for q in recent_first if q.get("netIncome") is not None]
        revenues = [q.get("revenue") for q in recent_first if q.get("revenue") is not None]

        if len(net_incomes) < 3:
            return SignalScore(
                name="fundamentals", available=False,
                detail="insufficient net income history", quality=DataQuality.MISSING,
            )

        # net_incomes is newest-first; chrono is oldest -> newest.
        chrono = list(reversed(net_incomes))

        # Magnitude-aware trend, not a step function - a stock whose net
        # income rose every quarter but only slightly should not score the
        # same +1.00 as one that doubled. Score is the overall % change
        # oldest -> newest, saturating at a +/-50% swing across the window.
        # Sign flips (loss -> profit or vice versa) are treated as maximal
        # moves since a plain % change is undefined/misleading there.
        first, last = chrono[0], chrono[-1]
        if first <= 0 and last > 0:
            ni_score = 1.0
        elif first > 0 and last <= 0:
            ni_score = -1.0
        elif first == 0:
            ni_score = 0.0
        else:
            ni_growth = (last - first) / abs(first)
            ni_score = max(-1.0, min(1.0, ni_growth / 0.5))

        rev_score = 0.0
        if len(revenues) >= 3:
            rev_chrono = list(reversed(revenues))
            r_first, r_last = rev_chrono[0], rev_chrono[-1]
            if r_first > 0:
                rev_growth = (r_last - r_first) / r_first
                rev_score = max(-1.0, min(1.0, rev_growth / 0.3))  # revenue swings less wildly than net income

        # Blend: net income trend carries more weight since "improving
        # fundamentals" in the brief is closer to profitability than top-line.
        trend_score = round(0.65 * ni_score + 0.35 * rev_score, 3)

        roe_trend = ""
        if metrics and len(metrics) >= 2:
            roe_vals = [m.get("roe") for m in metrics[:4] if m.get("roe") is not None]
            if len(roe_vals) >= 2:
                roe_chrono = list(reversed(roe_vals))
                roe_trend = f", ROE {roe_chrono[0]:.1%} -> {roe_chrono[-1]:.1%}"

        rev_trend = ""
        if len(revenues) >= 2:
            rev_chrono = list(reversed(revenues))
            rev_change = (
                (rev_chrono[-1] / rev_chrono[0] - 1.0) * 100.0 if rev_chrono[0] else 0.0
            )
            rev_trend = f", revenue {rev_change:+.1f}% over tracked quarters"

        ni_change_pct = (
            "n/a (loss/profit flip)" if (first <= 0) != (last <= 0) or first == 0
            else f"{(last - first) / abs(first) * 100:+.1f}%"
        )
        return SignalScore(
            name="fundamentals", available=True, score=trend_score,
            detail=(
                f"net income {ni_change_pct} over tracked quarters{rev_trend}{roe_trend}"
            ),
            quality=DataQuality.LIVE,
        )

    # -- ranking -----------------------------------------------------------
    def _rank(self, candidates: list[Candidate]) -> None:
        # Weights: liquidity and hype are always real (local data); fundamentals
        # and institutional_interest only count when available, so a stock
        # isn't penalised for FMP being down - it's just ranked on the signals
        # that could actually be computed for it.
        for c in candidates:
            parts: list[tuple[float, float]] = []  # (score, weight)
            if c.liquidity.available and c.liquidity.score is not None:
                parts.append((c.liquidity.score, 1.0))
            if c.fundamentals.available and c.fundamentals.score is not None:
                parts.append((c.fundamentals.score, 1.2))
            if c.institutional_interest.available and c.institutional_interest.score is not None:
                parts.append((c.institutional_interest.score, 1.1))
            if c.hype.available and c.hype.score is not None:
                parts.append((c.hype.score, 0.8))  # hype is already signed as a penalty

            if not parts:
                c.composite_score = -999.0
                continue
            total_weight = sum(w for _, w in parts)
            c.composite_score = round(sum(s * w for s, w in parts) / total_weight, 4)

        candidates.sort(key=lambda c: c.composite_score, reverse=True)
        for i, c in enumerate(candidates, start=1):
            c.rank = i
