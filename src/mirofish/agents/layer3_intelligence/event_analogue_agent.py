"""[19] Event Analogue Agent - point-in-time event study on the benchmark.

Given the event in ``ctx.event``, find catalogue events of the same type that
had completed their 63-session forward window by ``as_of``, and report what the
benchmark did after each (1/5/21/63 sessions) alongside an unconditional
baseline built from the same history. Pure Python, no LLM: the scenario agent
may only place its branches inside the band this agent computes.

Conventions (see docs/event_simulation.md):
  * T0 is the last close BEFORE event_date; after_close events use the last
    close ON/BEFORE event_date. Forward return at horizon h is close[T0+h] /
    close[T0] - 1, in percent.
  * An analogue is eligible only if (first session on/after event_date) + 63
    sessions <= last session on/before as_of. Nothing later is ever read.
  * Fewer than 3 analogues => LOW_SAMPLE (warning + evidence). The numbers are
    still shown, never hidden, but the scenario agent falls back to baseline
    volatility bands instead of trusting them.
"""

from __future__ import annotations

import asyncio
import math
from bisect import bisect_left, bisect_right
from datetime import date
from pathlib import Path
from typing import ClassVar, Sequence

import yaml

from mirofish.contracts.base import DataQuality, Evidence
from mirofish.contracts.shock import (
    DEFAULT_HORIZONS,
    MIN_ANALOGUES,
    AnalogueMatch,
    AnalogueStat,
    CatalogueEvent,
    EventAnalogueOutput,
    EventShock,
)
from mirofish.core.context import RunContext
from mirofish.core.deterministic_agent import DeterministicAgent
from mirofish.core.registry import register
from mirofish.impact.study import apply_matching
from mirofish.providers import LocalHistoryProvider
from mirofish.providers import synthetic

SYNTHETIC_SESSIONS = 5200   # ~20 years of weekdays


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested with a fixed fake price series)
# ---------------------------------------------------------------------------
def load_catalogue(path: Path | str) -> list[CatalogueEvent]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [CatalogueEvent.model_validate(e) for e in raw.get("events", [])]


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted sequence (numpy default)."""
    if not sorted_vals:
        raise ValueError("empty sample")
    pos = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def summarise(values: Sequence[float], horizon: int) -> AnalogueStat:
    if not values:
        return AnalogueStat(horizon_days=horizon, n=0)
    s = sorted(values)
    return AnalogueStat(
        horizon_days=horizon, n=len(s),
        median=round(quantile(s, 0.5), 3),
        p25=round(quantile(s, 0.25), 3),
        p75=round(quantile(s, 0.75), 3),
    )


def base_index(dates: Sequence[date], event_date: date, after_close: bool) -> int | None:
    """Index of the T0 close (see module docstring); None if no earlier history."""
    if after_close:
        idx = bisect_right(dates, event_date) - 1     # last session <= event_date
    else:
        idx = bisect_left(dates, event_date) - 1      # last session <  event_date
    return idx if idx >= 0 else None


def is_realised(dates: Sequence[date], event_date: date, max_h: int) -> bool:
    """Point-in-time rule: first session on/after event_date + max_h sessions
    must exist in the (already as_of-truncated) history."""
    first = bisect_left(dates, event_date)
    return first + max_h <= len(dates) - 1


def forward_returns_pct(
    closes: Sequence[float], idx: int, horizons: Sequence[int]
) -> dict[int, float]:
    out: dict[int, float] = {}
    for h in horizons:
        j = idx + h
        if j < len(closes) and closes[idx] > 0:
            out[h] = (closes[j] / closes[idx] - 1.0) * 100.0
    return out


def baseline_returns_pct(
    closes: Sequence[float], horizons: Sequence[int]
) -> dict[int, list[float]]:
    """Forward returns from every session with a complete window (overlapping)."""
    res: dict[int, list[float]] = {}
    for h in horizons:
        res[h] = [
            (closes[i + h] / closes[i] - 1.0) * 100.0
            for i in range(len(closes) - h) if closes[i] > 0
        ]
    return res


def daily_vol_pct(closes: Sequence[float]) -> float | None:
    rets = [
        math.log(closes[i] / closes[i - 1]) * 100.0
        for i in range(1, len(closes)) if closes[i - 1] > 0 and closes[i] > 0
    ]
    if len(rets) < 30:
        return None
    mean = sum(rets) / len(rets)
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1))


def run_event_study(
    dates: Sequence[date],
    closes: Sequence[float],
    catalogue: Sequence[CatalogueEvent],
    shock: EventShock,
    as_of: date,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> dict:
    """Core study. `dates`/`closes` are sorted ascending; truncated to <= as_of here."""
    cut = bisect_right(dates, as_of)
    dates, closes = list(dates[:cut]), list(closes[:cut])
    max_h = max(horizons)

    eligible: list[tuple[CatalogueEvent, int]] = []
    not_realised = 0
    for ev in catalogue:
        if ev.event_type != shock.event_type:
            continue
        # exclude the shock itself (same date, or same title)
        if ev.event_date == shock.event_date or ev.title.lower() == shock.title.lower():
            continue
        if not is_realised(dates, ev.event_date, max_h):
            not_realised += 1
            continue
        idx = base_index(dates, ev.event_date, ev.after_close)
        if idx is None:
            continue
        eligible.append((ev, idx))

    # Direction / OTHER matching (shared rule with event_impact, see impact.study).
    kept, match = apply_matching(
        [ev for ev, _ in eligible], shock.event_type,
        getattr(shock, "direction", None), getattr(shock, "tags", ()),
        getattr(shock, "sectors", ()),
    )
    keep_ids = {id(ev) for ev in kept}
    analogues: list[AnalogueMatch] = []
    for ev, idx in eligible:
        if id(ev) not in keep_ids:
            continue
        rets = forward_returns_pct(closes, idx, horizons)
        if len(rets) != len(horizons):
            continue
        analogues.append(
            AnalogueMatch(
                event_id=ev.id, name=ev.title, event_date=ev.event_date,
                event_type=ev.event_type, source_url=ev.source_url,
                returns_pct={h: round(v, 3) for h, v in rets.items()},
            )
        )
    analogues.sort(key=lambda a: a.event_date)

    analogue_stats = [
        summarise([a.returns_pct[h] for a in analogues], h) for h in horizons
    ]
    base = baseline_returns_pct(closes, horizons)
    baseline_stats = [summarise(base[h], h) for h in horizons]
    return {
        "analogues": analogues,
        "analogue_stats": analogue_stats,
        "baseline_stats": baseline_stats,
        "baseline_daily_vol_pct": daily_vol_pct(closes),
        "n_not_realised": not_realised,
        "match": match,
        "history_start": dates[0] if dates else None,
        "history_end": dates[-1] if dates else None,
        "history_sessions": len(dates),
    }


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
@register
class EventAnalogueAgent(DeterministicAgent):
    name: ClassVar[str] = "event_analogue"
    agent_id: ClassVar[int] = 19
    layer: ClassVar[int] = 3
    description: ClassVar[str] = "Point-in-time benchmark event study of past analogue events"
    output_model: ClassVar[type] = EventAnalogueOutput

    async def run(self, ctx: RunContext) -> EventAnalogueOutput:
        horizons = [int(h) for h in self.params.get("horizons", DEFAULT_HORIZONS)]
        min_n = int(self.params.get("min_analogues", MIN_ANALOGUES))
        benchmark = self.config.benchmark

        out = EventAnalogueOutput(
            agent_name=self.name, agent_id=self.agent_id, as_of=ctx.as_of,
            event=ctx.event, benchmark=benchmark, horizons=horizons,
            min_analogues=min_n,
        )
        catalogue = self._catalogue()
        out.catalogue_size = len(catalogue)

        dates, closes, quality, note = await asyncio.to_thread(self._load_history, ctx)
        out.quality = quality
        if note:
            out.add_warning(note)

        if not dates:
            out.add_warning("no benchmark history available; event study not computed")
            if ctx.event is None:
                out.add_warning("no event supplied")
            return out

        if ctx.event is None:
            # Still publish the unconditional baseline so downstream agents get
            # honest volatility bands instead of invented ones.
            out.add_warning("no event supplied")
            study = run_event_study(
                dates, closes, [],
                EventShock(title="(none)", event_type="OTHER", event_date=ctx.as_of),
                ctx.as_of, horizons,
            )
            self._apply(out, study)
            out.analogue_stats = [AnalogueStat(horizon_days=h, n=0) for h in horizons]
            self._baseline_evidence(out)
            return out

        study = run_event_study(dates, closes, catalogue, ctx.event, ctx.as_of, horizons)
        self._apply(out, study)
        for w in study["match"].warnings:
            out.add_warning(w)
        out.matched_event_type = ctx.event.event_type
        out.n_analogues = len(out.analogues)
        out.low_sample = out.n_analogues < min_n

        if out.low_sample:
            msg = (
                f"LOW_SAMPLE: {out.n_analogues} analogue(s) of type "
                f"{ctx.event.event_type.value} (minimum {min_n}); quantiles are "
                f"illustrative only and are not used to bound scenarios"
            )
            out.add_warning(msg)
            out.evidence.append(
                Evidence(
                    source_agent=self.name, claim="LOW_SAMPLE event study",
                    value=f"n={out.n_analogues} < {min_n}", as_of=ctx.as_of,
                    provenance=out.quality,
                )
            )
        if out.n_not_yet_realised:
            out.add_warning(
                f"{out.n_not_yet_realised} same-type event(s) excluded: 63-session "
                f"window not complete at {ctx.as_of} (point-in-time rule)"
            )
        if out.quality == DataQuality.SYNTHETIC:
            out.add_warning(
                "benchmark history is SYNTHETIC: analogue returns carry no information"
            )

        for st in out.analogue_stats:
            if st.n:
                out.evidence.append(
                    Evidence(
                        source_agent=self.name,
                        claim=f"{ctx.event.event_type.value} analogues: {st.horizon_days}d "
                              f"{benchmark} return median (p25..p75)",
                        value=f"{st.median:+.2f}% ({st.p25:+.2f}..{st.p75:+.2f}), n={st.n}",
                        as_of=ctx.as_of, provenance=out.quality,
                    )
                )
        for a in out.analogues:
            out.evidence.append(
                Evidence(
                    source_agent=self.name,
                    claim=f"Analogue: {a.name} ({a.event_date})",
                    value=", ".join(f"{h}d {r:+.1f}%" for h, r in sorted(a.returns_pct.items())),
                    as_of=ctx.as_of, provenance=out.quality, url=a.source_url or None,
                )
            )
        self._baseline_evidence(out)
        return out

    # -- helpers -------------------------------------------------------------
    def _apply(self, out: EventAnalogueOutput, study: dict) -> None:
        out.analogues = study["analogues"]
        out.analogue_stats = study["analogue_stats"]
        out.baseline_stats = study["baseline_stats"]
        out.baseline_daily_vol_pct = (
            round(study["baseline_daily_vol_pct"], 4)
            if study["baseline_daily_vol_pct"] is not None else None
        )
        out.n_not_yet_realised = study["n_not_realised"]
        m = study.get("match")
        if m is not None:
            out.n_same_direction = m.n_same_direction
        out.history_start = study["history_start"]
        out.history_end = study["history_end"]
        out.history_sessions = study["history_sessions"]

    def _baseline_evidence(self, out: EventAnalogueOutput) -> None:
        for st in out.baseline_stats:
            if st.n:
                out.evidence.append(
                    Evidence(
                        source_agent=self.name,
                        claim=f"Baseline (all days): {st.horizon_days}d {out.benchmark} "
                              f"return median (p25..p75)",
                        value=f"{st.median:+.2f}% ({st.p25:+.2f}..{st.p75:+.2f}), n={st.n} "
                              f"overlapping windows",
                        as_of=out.as_of, provenance=out.quality,
                    )
                )
        out.evidence.append(
            Evidence(
                source_agent=self.name,
                claim="Event study scope: benchmark only, hand-curated catalogue",
                value=f"{out.catalogue_size} catalogue events, {out.history_sessions} sessions",
                as_of=out.as_of, provenance=out.quality,
            )
        )

    def _catalogue(self) -> list[CatalogueEvent]:
        rel = self.params.get("catalogue_path", "config/events.yaml")
        path = Path(rel)
        if not path.is_absolute():
            path = Path(self.config.root) / path
        return load_catalogue(path)

    def _load_history(
        self, ctx: RunContext
    ) -> tuple[list[date], list[float], DataQuality, str | None]:
        """Benchmark closes up to as_of: local archive, else synthetic when offline."""
        local = LocalHistoryProvider(self.config)
        if local.available:
            series = local.fetch_ohlcv(self.config.benchmark, end=ctx.as_of)
            if series and len(series.bars) > 250:
                return (
                    [b.d for b in series.bars], series.closes,
                    DataQuality.LOCAL_HISTORY, None,
                )
        if ctx.offline:
            series = synthetic.generate_series(
                self.config.benchmark, ctx.as_of, SYNTHETIC_SESSIONS,
                start_price=20000.0, annual_drift=0.12, annual_vol=0.15,
            )
            return (
                [b.d for b in series.bars], series.closes, DataQuality.SYNTHETIC,
                "no local benchmark history; SYNTHETIC series used (offline)",
            )
        return [], [], DataQuality.MISSING, (
            f"no local history for {self.config.benchmark}; refusing to fabricate "
            f"prices on a live run"
        )
