"""[2] Corporate Events Agent - earnings, dividends, splits, buybacks.

Coverage note the panel will ask about: FMP's earnings calendar covers NSE
tickers reasonably; dividends and splits are patchier; buybacks are essentially
absent for India. Rather than silently reporting zero buybacks as "no buyback
activity", this agent distinguishes *no events* from *no coverage* and records
the difference in `warnings`.

Point-in-time: with a historical `as_of` only events dated `<= as_of` are kept
(scheduled future events are only trusted for a live `as_of`), reported figures
on later-dated rows are blanked, `is_upcoming` is `date > as_of` rather than
`date > today`, and the NSE announcements snapshot is not used. EPS surprise is
computed with `pit.robust_eps_surprise_pct` (tiny estimates skipped, per-report
surprise capped) instead of the raw ratio.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import ClassVar

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.events import CorporateEvent, CorporateEventsOutput, EventType
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register
from mirofish.providers import FMPProvider, NSEProvider, synthetic
from mirofish.providers.pit import (
    EPS_MIN_ABS_ESTIMATE,
    EPS_SURPRISE_CAP_PCT,
    is_live_as_of,
    live_only_reason,
    live_window_days,
    robust_eps_surprise_pct,
)


@register
class CorporateEventsAgent(DeterministicAgent):
    name: ClassVar[str] = "corporate_events"
    agent_id: ClassVar[int] = 2
    layer: ClassVar[int] = 1
    description: ClassVar[str] = "Earnings, dividends, splits, buybacks, announcements"
    output_model: ClassVar[type] = CorporateEventsOutput

    async def run(self, ctx: RunContext) -> CorporateEventsOutput:
        out = CorporateEventsOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of
        )

        if ctx.offline:
            out.events = self._point_in_time(
                out, synthetic.generate_events(self.config.all_symbols, ctx.as_of), ctx.as_of
            )
            out.quality = DataQuality.SYNTHETIC
            out.add_warning("SYNTHETIC corporate events - offline mode")
            self._summarise(out)
            return out

        fmp = FMPProvider(self.config)
        if not fmp.available:
            out.quality = DataQuality.MISSING
            out.add_warning(f"FMP unavailable ({fmp.unavailable_reason()}); no events collected")
            return out

        as_of = ctx.as_of
        window = live_window_days(self.config, self.params)
        live = is_live_as_of(as_of, window)
        back = int(self.params.get("backward_window_days", 90))
        fwd = int(self.params.get("forward_window_days", 45))
        if not live:
            # A schedule of future events as it stood on a past date is not
            # recoverable from today's calendar; do not pretend otherwise.
            fwd = 0
            out.add_warning(
                f"historical as_of={as_of}: only events dated on/before as_of are "
                f"used; upcoming-event features are unavailable (forward window 0)."
            )
        wanted = {
            EventType(t) for t in self.params.get("event_types", ["earnings"])
            if t in EventType._value2member_map_
        }

        events: list[CorporateEvent] = []

        if EventType.EARNINGS in wanted:
            try:
                events.extend(
                    await fmp.fetch_earnings_calendar(
                        as_of - timedelta(days=back), as_of + timedelta(days=fwd), as_of
                    )
                )
            except Exception as exc:  # noqa: BLE001
                out.add_warning(f"earnings calendar failed: {exc}")

        symbols = self.config.all_symbols[:40]   # bound the fan-out
        if EventType.DIVIDEND in wanted:
            events.extend(
                await self._fan_out(
                    lambda sym: fmp.fetch_dividends(sym, as_of), symbols, out, "dividends"
                )
            )
        if EventType.SPLIT in wanted:
            events.extend(
                await self._fan_out(
                    lambda sym: fmp.fetch_splits(sym, as_of), symbols, out, "splits"
                )
            )

        if EventType.BUYBACK in wanted and not live:
            out.add_warning(
                "Buybacks not collected: "
                + live_only_reason("NSE corporate announcements", as_of, window)
            )
        elif EventType.BUYBACK in wanted:
            buybacks = await self._buybacks_from_nse(out, as_of)
            events.extend(buybacks)
            if not buybacks:
                out.add_warning(
                    "No buyback coverage: FMP does not serve Indian buybacks and the NSE "
                    "announcements endpoint returned nothing. Absence of data, not absence "
                    "of buybacks."
                )

        cutoff = as_of - timedelta(days=back)
        horizon = as_of + timedelta(days=fwd)
        out.events = self._point_in_time(
            out,
            sorted(
                (e for e in events if cutoff <= e.event_date <= horizon),
                key=lambda e: e.event_date,
            ),
            as_of,
        )
        out.quality = DataQuality.LIVE if out.events else DataQuality.MISSING
        self._summarise(out)
        return out

    # -- helpers -------------------------------------------------------------
    async def _fan_out(self, fn, symbols: list[str], out: CorporateEventsOutput, label: str):
        results = await asyncio.gather(*(fn(s) for s in symbols), return_exceptions=True)
        collected: list[CorporateEvent] = []
        failures = 0
        for r in results:
            if isinstance(r, Exception):
                failures += 1
                continue
            collected.extend(r)
        if failures:
            out.add_warning(f"{label}: {failures}/{len(symbols)} symbol lookups failed")
        return collected

    def _point_in_time(
        self, out: CorporateEventsOutput, events: list[CorporateEvent], as_of
    ) -> list[CorporateEvent]:
        """Normalise events to what was knowable on `as_of`.

        * `is_upcoming` is `event_date > as_of` (providers used to compare
          against today, which labelled 2021 events as "reported" and kept the
          actual EPS of reports that had not happened yet);
        * figures reported after `as_of` are blanked;
        * EPS estimates too close to zero to serve as a base are dropped, so
          neither the aggregate nor any per-event surprise divides by ~0.
        """
        floor = float(self.params.get("eps_min_abs_estimate", EPS_MIN_ABS_ESTIMATE))
        cleaned: list[CorporateEvent] = []
        dropped_estimates = 0
        for e in events:
            update: dict = {"is_upcoming": e.event_date > as_of}
            if e.event_date > as_of:
                update.update(eps_actual=None, revenue_actual=None)
            if e.eps_estimate is not None and abs(e.eps_estimate) < floor:
                update["eps_estimate"] = None
                dropped_estimates += 1
            cleaned.append(e.model_copy(update=update))
        if dropped_estimates:
            out.add_warning(
                f"{dropped_estimates} EPS estimate(s) with |estimate| < {floor:g} ignored "
                f"as a base for surprise % (division by ~0 is not a surprise)."
            )
        return cleaned

    async def _buybacks_from_nse(
        self, out: CorporateEventsOutput, as_of=None
    ) -> list[CorporateEvent]:
        nse = NSEProvider(self.config)
        if not nse.available:
            return []
        try:
            rows = await nse.fetch_corporate_announcements(as_of=as_of)
        except Exception as exc:  # noqa: BLE001
            self.log.debug("NSE announcements failed: %s", exc)
            return []

        from datetime import datetime

        events: list[CorporateEvent] = []
        for row in rows:
            subject = str(row.get("desc") or row.get("subject") or "")
            if "buy" not in subject.lower() and "buyback" not in subject.lower():
                continue
            symbol = str(row.get("symbol", "")).strip()
            raw_date = row.get("an_dt") or row.get("date")
            parsed = None
            for fmt in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%d", "%d-%m-%Y"):
                try:
                    parsed = datetime.strptime(str(raw_date), fmt).date()
                    break
                except (ValueError, TypeError):
                    continue
            if not symbol or parsed is None:
                continue
            events.append(
                CorporateEvent(
                    symbol=symbol, event_type=EventType.BUYBACK,
                    event_date=parsed, headline=subject[:200],
                )
            )
        return events

    def _summarise(self, out: CorporateEventsOutput) -> None:
        earnings = out.by_type(EventType.EARNINGS)
        out.upcoming_earnings_count = sum(1 for e in out.events if e.is_upcoming)

        # Only reports already published on out.as_of; surprise uses the robust
        # definition (tiny estimates skipped, each value capped), never the raw
        # ratio, so one near-zero estimate cannot dominate the mean.
        floor = float(self.params.get("eps_min_abs_estimate", EPS_MIN_ABS_ESTIMATE))
        cap = float(self.params.get("eps_surprise_cap_pct", EPS_SURPRISE_CAP_PCT))
        surprises = [
            s
            for e in earnings
            if e.event_date <= out.as_of
            for s in [robust_eps_surprise_pct(e.eps_actual, e.eps_estimate, floor, cap)]
            if s is not None
        ]
        out.recent_beats = sum(1 for s in surprises if s > 0)
        out.recent_misses = sum(1 for s in surprises if s < 0)
        if surprises:
            out.aggregate_surprise_pct = round(sum(surprises) / len(surprises), 3)

        buybacks = out.by_type(EventType.BUYBACK)
        out.buyback_activity_score = round(min(len(buybacks) / 10.0, 1.0), 3) if buybacks else None

        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim="Corporate events in window",
                value=len(out.events), as_of=out.as_of, provenance=out.quality,
            )
        )
        if out.aggregate_surprise_pct is not None:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=(
                        f"Mean EPS surprise across {len(surprises)} reports "
                        f"(each capped at +/-{cap:g}%)"
                    ),
                    value=f"{out.aggregate_surprise_pct:+.2f}%",
                    as_of=out.as_of, provenance=out.quality,
                )
            )
