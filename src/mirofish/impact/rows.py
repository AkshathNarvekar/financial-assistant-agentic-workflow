"""Sector and stock rows of ``outputs.event_impact`` from an :class:`ImpactStudy`.

Shared by the ``event_impact`` agent and the scope overview (``impact.views``), so a
view of one scope is literally a filter of the rows the whole-universe run produces.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from mirofish.contracts.impact import (
    RelHorizon,
    SectorImpact,
    StockImpact,
    StockRelHorizon,
)
from mirofish.impact.evidence import cap_evidence, data_ceiling, evidence_level
from mirofish.impact.loader import PricePanel
from mirofish.impact.shrinkage import K_PRIOR, shrink_estimates, shrunk_to
from mirofish.impact.study import ImpactStudy


def _num(x: float) -> float:
    return round(float(x), 4)


def build_rows(
    panel: PricePanel, study: ImpactStudy, hide_phase: bool = False
) -> tuple[list[SectorImpact], list[StockImpact]]:
    """Sector rows (raw medians) and stock rows (shrunk toward sector, then market),
    stocks sorted by traded value. ``hide_phase`` blanks the Market Cycle phase (used for
    historical replays, where the latest snapshot's phase is not the phase back then)."""
    hs = list(study.horizons)
    n_events = study.n_events
    sec_names = panel.sectors
    sec_count = np.bincount(panel.sector_idx[panel.sector_idx >= 0], minlength=len(sec_names))

    shrunk: dict[int, dict[str, np.ndarray]] = {}
    for h in hs:
        ss, sc = study.stock_stats[h], study.sector_stats[h]
        shrunk[h] = shrink_estimates(ss.median, ss.n, panel.sector_idx, sc.median, sc.n, K_PRIOR)

    sectors: list[SectorImpact] = []
    for k, s in enumerate(sec_names):
        rel: dict[str, RelHorizon] = {}
        n_ev = 0
        for h in hs:
            sc = study.sector_stats[h]
            if sc.n[k] > 0 and np.isfinite(sc.median[k]):
                rel[str(h)] = RelHorizon(
                    median=_num(sc.median[k]), p25=_num(sc.p25[k]), p75=_num(sc.p75[k]),
                    hit_rate=_num(sc.hit[k]), n_events=int(sc.n[k]),
                )
                n_ev = max(n_ev, int(sc.n[k]))
        if not rel:
            continue
        level = cap_evidence(evidence_level(n_ev), data_ceiling(n_ev, n_events))
        sectors.append(SectorImpact(
            sector=s, n_stocks=int(sec_count[k]), evidence=level, rel=rel,
        ))

    stocks: list[StockImpact] = []
    for i, sym in enumerate(panel.symbols):
        rel_s: dict[str, StockRelHorizon] = {}
        n_stock = 0
        for h in hs:
            ss = study.stock_stats[h]
            n = int(ss.n[i])
            if n <= 0 or not np.isfinite(ss.median[i]):
                continue
            est = float(shrunk[h]["estimate"][i])
            delta = est - float(ss.median[i])
            rel_s[str(h)] = StockRelHorizon(
                median=_num(est), p25=_num(ss.p25[i] + delta), p75=_num(ss.p75[i] + delta),
                hit_rate=_num(ss.hit[i]), n_events=n,
                shrunk_to=shrunk_to(
                    float(shrunk[h]["w_stock"][i]), float(shrunk[h]["w_sector"][i]),
                    float(shrunk[h]["w_market"][i]),
                ),
            )
            n_stock = max(n_stock, n)
        if not rel_s:
            continue
        m = panel.meta.get(sym)
        stocks.append(StockImpact(
            symbol=sym, name=(m.name if m else ""), sector=(m.sector if m else "Unclassified"),
            phase=(None if hide_phase else (m.phase if m else None)),
            traded_value=(m.traded_value if m else None),
            n_events_stock=n_stock, rel=rel_s,
        ))
    stocks.sort(key=lambda s: (-(s.traded_value or 0.0), s.symbol))
    return sectors, stocks


def is_replay(panel: PricePanel, as_of: date) -> bool:
    """True when ``as_of`` is older than the Market Cycle snapshot behind the sector,
    phase and traded-value labels (a historical replay: those labels are current)."""
    snap = panel.sources.get("universe_snapshot_date")
    if not snap:
        return False
    try:
        return as_of < date.fromisoformat(str(snap))
    except ValueError:
        return False


def overall_evidence(study: ImpactStudy, validated: bool) -> tuple[str, str | None]:
    """Study-level evidence: the event-count rule, capped by how many of the universe's
    stocks had prices at a typical past event. Returns (level, note when capped)."""
    level = evidence_level(study.n_events, validated)
    if not study.coverage:
        return level, None
    present = float(np.median([c["n_stocks"] for c in study.coverage]))
    total = study.coverage[0]["n_universe"]
    capped = cap_evidence(level, data_ceiling(present, total))
    if capped != level:
        return capped, (f"evidence capped at {capped}: only {present:.0f} of {total} "
                        f"stocks have prices at a typical past event")
    return level, None
