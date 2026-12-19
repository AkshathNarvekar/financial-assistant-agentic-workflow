"""[21] Event Impact Agent - how stocks, sectors and the Nifty moved after similar events.

Deterministic, no LLM. Reads the event in ``ctx.event``; picks catalogue events of the
same type that were fully realised by ``as_of`` (the shock itself excluded); measures
Nifty-relative forward returns at 1, 5 and 21 sessions per stock and per sector; shrinks
thin stock estimates toward their sector and the market. Real prices only: with no
local price data the output is MISSING, never synthetic. See docs/impact_engine.md.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import yaml

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.impact import (
    EventImpactOutput,
    MarketHorizon,
    PathEntry,
)
from mirofish.contracts.shock import CatalogueEvent
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register
from mirofish.impact.evidence import (  # noqa: F401  (re-exported: public names of this module)
    THIN_BELOW,
    VALIDATION_REL,
    cap_evidence,
    data_ceiling,
    evidence_level,
    validation_caveat,
    validation_passed,
)
from mirofish.impact.loader import STALE_SESSIONS, PricePanel, load_panel
from mirofish.impact.rows import build_rows, is_replay, overall_evidence
from mirofish.impact.shrinkage import K_PRIOR
from mirofish.impact.study import (
    HORIZONS,
    MIN_SECTOR_MEMBERS,
    ImpactStudy,
    relative_paths,
    run_impact_study,
)

TOP_PATH_STOCKS = 60

LIMITATIONS = [
    "Survivorship: only stocks that still trade are in the price files, so delisted "
    "names and their worst outcomes are absent.",
    "Small samples: most event types have a handful of past events; medians and hit "
    "rates of so few points are descriptive, not forecasts.",
    "Overlapping events: events close together share the same market moves, so the "
    "number of independent observations is lower than the event count.",
    "Index-relative returns: every figure is the stock or sector return minus the "
    "Nifty return, price only (no dividends), not an absolute return.",
    "Sector and phase labels come from the latest Market Cycle snapshot, not from the "
    "event date.",
    "Events can coincide with other news; the figures are associations, not causal effects.",
]


@register
class EventImpactAgent(DeterministicAgent):
    name: ClassVar[str] = "event_impact"
    agent_id: ClassVar[int] = 21
    layer: ClassVar[int] = 3
    description: ClassVar[str] = "Stock, sector and market impact after similar past events"
    output_model: ClassVar[type] = EventImpactOutput

    async def run(self, ctx: RunContext) -> EventImpactOutput:
        horizons = [int(h) for h in self.params.get("horizons", HORIZONS)]
        out = EventImpactOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            horizons=horizons, quality=DataQuality.MISSING,
            limitations=list(LIMITATIONS),
        )
        if ctx.event is None:
            out.add_warning("no event supplied")
            return out
        out.event_type = ctx.event.event_type.value

        panel = await asyncio.to_thread(load_panel, ctx.as_of, self.config)
        if panel.empty:
            out.add_warning(
                "no local price data (archive / panel cache); event impact not computed"
                + ("".join(f"; {n}" for n in panel.notes))
            )
            return out
        out.quality = DataQuality.LOCAL_HISTORY
        for note in panel.notes:
            out.add_warning(note)

        catalogue = self._catalogue()
        study = await asyncio.to_thread(
            run_impact_study, panel, catalogue, ctx.event.event_type.value, ctx.as_of,
            ctx.event.event_date, ctx.event.title, tuple(horizons),
            ctx.event.direction, tuple(ctx.event.tags), tuple(ctx.event.sectors),
        )
        await asyncio.to_thread(self._fill, out, panel, study)
        return out

    # -- assembly ------------------------------------------------------------
    def _fill(self, out: EventImpactOutput, panel: PricePanel, study: ImpactStudy) -> None:
        n_events = study.n_events
        out.n_events_used = n_events
        validated = validation_passed(Path(self.config.root))
        out.evidence_level, cap_note = overall_evidence(study, validated)
        if cap_note:
            out.add_warning(cap_note)

        mi = study.match
        out.n_events_same_direction = mi.n_same_direction
        for w in mi.warnings:
            out.add_warning(w)
        if mi.direction_matched:
            out.add_warning(
                f"analogues narrowed to the {mi.n_same_direction} same-direction event(s)"
            )
        d = study.dropped
        if d.get("not_realised"):
            out.add_warning(
                f"{d['not_realised']} same-type event(s) excluded: forward window not "
                f"complete at {out.as_of} (point-in-time rule)"
            )
        if d.get("no_benchmark_history"):
            out.add_warning(
                f"{d['no_benchmark_history']} same-type event(s) predate the Nifty price "
                f"history and cannot be measured"
            )
        if d.get("no_price_coverage"):
            out.add_warning(
                f"{d['no_price_coverage']} same-type event(s) had too few stocks with "
                f"price history"
            )
        if n_events == 0:
            out.add_warning(
                f"no usable past events of type {out.event_type}; no impact estimate"
            )
            return
        if out.evidence_level == "THIN":
            out.add_warning(
                f"THIN evidence: {n_events} past event(s); read as an illustration, not a forecast"
            )
        elif out.evidence_level == "STRONG":
            out.add_warning(
                "Validation headline passed (see docs/impact_validation.json). "
                + (validation_caveat(Path(self.config.root)) or "")
            )
        elif out.evidence_level == "SOME":
            out.add_warning(
                "SOME evidence: validation does not show these rankings beat simple "
                "baselines (see docs/impact_validation.json)"
            )

        hs = list(study.horizons)
        for h in hs:
            m = study.market.get(h)
            if m:
                out.market[str(h)] = MarketHorizon(
                    median=m["median"], p25=m["p25"], p75=m["p75"],
                    n=int(m["n"]), hit_rate=m["hit_rate"],
                )

        self._staleness(out, panel)
        self._sectors_and_stocks(out, panel, study)
        self._paths(out, panel, study)

        prov = DataQuality.LOCAL_HISTORY
        src = panel.sources
        out.evidence.append(Evidence(
            source_agent=self.name, claim="Price universe",
            value=f"{len(panel.symbols)} stocks, {len(panel.dates)} sessions to {panel.dates[-1]} "
                  f"(archive-only {src.get('symbols_archive_only', 0)}, "
                  f"panel-only {src.get('symbols_panel_only', 0)}, "
                  f"both {src.get('symbols_both', 0)})",
            as_of=out.as_of, provenance=prov))
        for h in hs:
            m = study.market.get(h)
            if m:
                out.evidence.append(Evidence(
                    source_agent=self.name,
                    claim=f"{out.event_type} analogues: Nifty {h}d return median (p25..p75)",
                    value=f"{m['median']:+.2f}% ({m['p25']:+.2f}..{m['p75']:+.2f}), n={m['n']}",
                    as_of=out.as_of, provenance=prov))
        for c in study.coverage:
            out.evidence.append(Evidence(
                source_agent=self.name, claim=f"Event used: {c['event']}",
                value=f"{c['n_stocks']} of {c['n_universe']} stocks with prices; Nifty "
                      + ", ".join(f"{k}d {v:+.1f}%" for k, v in c["nifty_pct"].items()),
                as_of=out.as_of, provenance=prov))
        out.evidence.append(Evidence(
            source_agent=self.name, claim="Shrinkage",
            value=f"stock -> sector -> market, pseudo-count {K_PRIOR:g} events",
            as_of=out.as_of, provenance=prov))

    def _staleness(self, out: EventImpactOutput, panel: PricePanel) -> None:
        stale = panel.stale_symbols(STALE_SESSIONS)
        if stale:
            shown = ", ".join(stale[:5]) + (" ..." if len(stale) > 5 else "")
            out.add_warning(
                f"stale prices: {len(stale)} symbol(s) have a last bar more than "
                f"{STALE_SESSIONS} sessions before {out.as_of} ({shown})"
            )

    def _sectors_and_stocks(
        self, out: EventImpactOutput, panel: PricePanel, study: ImpactStudy
    ) -> None:
        replay = is_replay(panel, out.as_of)
        snap = panel.sources.get("universe_snapshot_date")
        if replay:
            out.add_warning(
                f"historical replay: sector, traded value and Market Cycle phase come from "
                f"the {snap} snapshot, not from {out.as_of}; the phase is hidden"
            )
        sectors, stocks = build_rows(panel, study, hide_phase=replay)
        out.sectors = sectors
        out.stocks = stocks

    def _paths(self, out: EventImpactOutput, panel: PricePanel, study: ImpactStudy) -> None:
        max_h = max(study.horizons)
        col_of = panel.column_map()
        cols = {s.symbol: col_of[s.symbol] for s in out.stocks}
        top = [s.symbol for s in out.stocks[:TOP_PATH_STOCKS]]   # already liquidity-sorted
        per_event: list[tuple[Any, dict[int, list[float]]]] = []
        for w in study.windows:
            rp = relative_paths(panel, w, list(cols.values()), max_h)
            if rp:
                per_event.append((w, rp))

        for sym in top:
            c = cols[sym]
            entries = [
                PathEntry(event=w.label, date=w.event_date, path=rp[c])
                for w, rp in per_event if c in rp
            ]
            if entries:
                out.paths[sym] = entries

        for k, sec in enumerate(panel.sectors):
            members = [cols[s.symbol] for s in out.stocks if s.sector == sec]
            entries = []
            for w, rp in per_event:
                arr = [rp[c] for c in members if c in rp]
                if len(arr) >= MIN_SECTOR_MEMBERS:
                    avg = np.mean(np.asarray(arr), axis=0)
                    entries.append(PathEntry(
                        event=w.label, date=w.event_date,
                        path=[round(float(v), 3) for v in avg],
                    ))
            if entries:
                out.sector_paths[sec] = entries

    # -- helpers -------------------------------------------------------------
    def _catalogue(self) -> list[CatalogueEvent]:
        rel = self.params.get("catalogue_path", "config/events.yaml")
        path = Path(rel)
        if not path.is_absolute():
            path = Path(self.config.root) / path
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return [CatalogueEvent.model_validate(e) for e in raw.get("events", [])]
