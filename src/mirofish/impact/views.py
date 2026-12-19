"""Scenario levels and scope overviews: cheap VIEWS over a once-computed universe study.

``build_scenario_view`` and ``build_scope_overview`` take a :class:`Scope`
(universe, Nifty 50, one sector, one stock) and slice a study that is computed once per
(event type, direction, tags, as_of, price-data stamp) and cached in memory and on disk
(``data/cache/impact``). Switching scope never recomputes the study.

Scenario levels are illustrative price levels read off what happened after past events
of the same type: quartiles, across those events, of the subject's own cumulative return
applied to today's last close. Descriptive only: no forecast, no advice. See
docs/scenario_levels.md.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mirofish.contracts.scenario_view import (
    AnalogueLine,
    BandPoint,
    Bar,
    LevelPoint,
    ScenarioView,
    Subject,
    SubjectKind,
)
from mirofish.contracts.scope import Scope, ScopeKind
from mirofish.impact import loader
from mirofish.impact.coverage import NIFTY_NOTE, Resolved, nifty50_members, panel_symbol, resolve
from mirofish.impact.evidence import (
    THIN_BELOW,
    cap_evidence,
    data_ceiling,
    evidence_level,
    validation_passed,
    validation_summary,
)
from mirofish.impact.loader import PricePanel
from mirofish.impact.rows import build_rows, is_replay, overall_evidence
from mirofish.impact.study import (
    HORIZONS,
    MIN_SECTOR_MEMBERS,
    MIN_STOCKS_PER_EVENT,
    ImpactStudy,
    run_impact_study,
)

log = logging.getLogger(__name__)

CACHE_VERSION = 1
ENV_CACHE_DIR = "MIROFISH_IMPACT_CACHE"
HISTORY_SESSIONS = 120
VOL_SESSIONS = 252
MIN_VOL_OBS = 60
MIN_POOL_ROWS = 15              # stock-event observations a sector / market pool needs
MIN_POOL_EVENTS = 3
FLOOR_FRACTION = 0.25           # own cone is at least this share of the pooled spread
EPS_PCT = 0.01                  # last-resort minimum cone width, percent points x sqrt(session)

#: counters (tests read them to prove a scope switch does not recompute)
STATS: dict[str, int] = {"study_computed": 0, "memory_hits": 0, "disk_hits": 0, "panel_loaded": 0}


@dataclass
class UniverseStudy:
    """The once-computed study: the impact study plus every stock's, sector's and the
    universe basket's cumulative return path per usable event (percent from T0)."""

    study: ImpactStudy
    max_h: int
    own: np.ndarray              # (E, T, N) cumulative own return, NaN = no valid path
    bench: np.ndarray            # (E, T) Nifty cumulative return
    sector_own: np.ndarray       # (E, T, S) equal-weight mean of valid members
    uni_own: np.ndarray          # (E, T) equal-weight mean of all valid stocks
    version: int = CACHE_VERSION
    _rows: Any = field(default=None, repr=False, compare=False)


# ---------------------------------------------------------------------------
# Caches
# ---------------------------------------------------------------------------
_STUDIES: "OrderedDict[tuple, UniverseStudy]" = OrderedDict()
_PANELS: "OrderedDict[tuple, PricePanel]" = OrderedDict()
_CAT: dict[tuple, list[Any]] = {}


def clear_caches() -> None:
    """Forget in-memory studies and panels (the disk cache is left alone)."""
    _STUDIES.clear()
    _PANELS.clear()
    for k in STATS:
        STATS[k] = 0


def _config(config: Any) -> Any:
    if config is not None:
        return config
    from mirofish.core.config import get_config

    return get_config()


def _cache_dir(config: Any, cache_dir: Path | str | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    env = os.environ.get(ENV_CACHE_DIR)
    if env:
        return Path(env)
    return Path(config.root) / "data" / "cache" / "impact"


def _panel_stamp(panel: PricePanel) -> str:
    st = panel.sources.get("stamp")
    if st:
        return str(st)
    h = hashlib.sha1()
    h.update(repr((len(panel.dates), len(panel.symbols), str(panel.dates[-1:]))).encode())
    h.update(repr((float(np.nansum(panel.close)), float(np.nansum(panel.bench)))).encode())
    h.update(repr(panel.symbols).encode())
    return h.hexdigest()[:16]


def _get_panel(as_of: date, config: Any) -> PricePanel:
    a = loader.archive_dir(config)
    p = loader.panel_cache_dir(config)
    x = loader.ext_dir(config, a)
    u = loader.universe_file(config)
    key = (as_of, loader.price_stamp(a, p, x), loader._dir_stamp(u))
    if key in _PANELS:
        _PANELS.move_to_end(key)
        return _PANELS[key]
    panel = loader.load_panel(as_of, config)
    STATS["panel_loaded"] += 1
    _PANELS[key] = panel
    while len(_PANELS) > 3:
        _PANELS.popitem(last=False)
    return panel


def truncate_panel(panel: PricePanel, as_of: date) -> PricePanel:
    """Point-in-time guard: the same panel without any session after ``as_of``."""
    if panel.empty or panel.dates[-1] <= as_of:
        return panel
    k = sum(1 for d in panel.dates if d <= as_of)
    last_bar = {s: d for s, d in panel.last_bar.items() if d <= as_of}
    return replace(
        panel, dates=panel.dates[:k], close=panel.close[:k], bench=panel.bench[:k],
        jump_cum=panel.jump_cum[:k], as_of=as_of, last_bar=last_bar, _col={},
    )


def load_catalogue(config: Any = None, path: Path | str | None = None) -> list[Any]:
    """Catalogue events from config/events.yaml (validated ``CatalogueEvent`` list)."""
    import yaml

    from mirofish.contracts.shock import CatalogueEvent

    cfg = _config(config) if path is None else config
    p = Path(path) if path else Path(cfg.root) / "config" / "events.yaml"
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _CAT:
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        _CAT.clear()
        _CAT[key] = [CatalogueEvent.model_validate(e) for e in raw.get("events", [])]
    return _CAT[key]


# ---------------------------------------------------------------------------
# The universe study
# ---------------------------------------------------------------------------
def _paths(panel: PricePanel, windows: Sequence[Any], max_h: int):
    T, E, N = max_h + 1, len(windows), len(panel.symbols)
    own = np.full((E, T, N), np.nan)
    bench = np.full((E, T), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for e, w in enumerate(windows):
            t0 = w.base_idx
            if t0 + max_h >= len(panel.dates):
                continue
            b = panel.bench[t0: t0 + T]
            if not np.all(np.isfinite(b)) or b[0] <= 0:
                continue
            seg = panel.close[t0: t0 + T]
            c0 = seg[0]
            o = (seg / c0 - 1.0) * 100.0
            ok = (np.isfinite(seg).all(axis=0) & (c0 > 0)
                  & ((panel.jump_cum[t0 + max_h] - panel.jump_cum[t0]) == 0))
            o[:, ~ok] = np.nan
            own[e] = o
            bench[e] = (b / b[0] - 1.0) * 100.0
    S = len(panel.sectors)
    sec = np.full((E, T, S), np.nan)
    for s in range(S):
        cols = np.where(panel.sector_idx == s)[0]
        if not len(cols):
            continue
        block = own[:, :, cols]
        cnt = np.isfinite(block).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = np.nansum(block, axis=2) / cnt
        avg[cnt < MIN_SECTOR_MEMBERS] = np.nan
        sec[:, :, s] = avg
    cnt = np.isfinite(own).sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        uni = np.nansum(own, axis=2) / cnt
    uni[cnt < MIN_STOCKS_PER_EVENT] = np.nan
    return own, bench, sec, uni


def _cat_sig(catalogue: Sequence[Any], event_type: str) -> str:
    rows = sorted(
        (str(getattr(e, "id", "")), str(getattr(e, "event_date", "")),
         str(getattr(e, "direction", "")), ",".join(getattr(e, "tags", []) or []),
         bool(getattr(e, "after_close", False)))
        for e in catalogue if str(getattr(getattr(e, "event_type", ""), "value",
                                          getattr(e, "event_type", ""))) == event_type
    )
    return hashlib.sha1(repr(rows).encode()).hexdigest()[:12]


def get_universe_study(
    panel: PricePanel,
    catalogue: Sequence[Any],
    event_type: str,
    as_of: date,
    event_date: date | None = None,
    direction: str | None = None,
    tags: Sequence[str] = (),
    horizon: int = 21,
    config: Any = None,
    cache_dir: Path | str | None = None,
    use_disk: bool = True,
) -> UniverseStudy:
    """The universe study for these inputs: memory, then disk, then computed (once)."""
    et = str(getattr(event_type, "value", event_type))
    max_h = max(max(HORIZONS), int(horizon))
    key = (CACHE_VERSION, et, direction or "", tuple(sorted(str(t).lower() for t in tags)),
           as_of.isoformat(), event_date.isoformat() if event_date else "", max_h,
           _panel_stamp(panel), _cat_sig(catalogue, et))
    if key in _STUDIES:
        _STUDIES.move_to_end(key)
        STATS["memory_hits"] += 1
        return _STUDIES[key]
    digest = hashlib.sha1(repr(key).encode()).hexdigest()[:20]
    path = None
    if use_disk:
        path = _cache_dir(_config(config) if cache_dir is None else config, cache_dir) / f"study_{digest}.pkl"
        if path.is_file():
            try:
                with path.open("rb") as fh:
                    us = pickle.load(fh)
                if isinstance(us, UniverseStudy) and us.version == CACHE_VERSION:
                    STATS["disk_hits"] += 1
                    _remember(key, us)
                    return us
            except Exception as exc:  # noqa: BLE001 - a bad cache file is just a miss
                log.warning("impact view cache unreadable (%s): %s", path, exc)
    horizons = tuple(sorted(set(HORIZONS) | {max_h}))
    study = run_impact_study(
        panel, catalogue, et, as_of, event_date, None, horizons, direction, tuple(tags), (),
    )
    own, bench, sec, uni = _paths(panel, study.windows, max_h)
    us = UniverseStudy(study, max_h, own, bench, sec, uni)
    STATS["study_computed"] += 1
    _remember(key, us)
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as fh:
                pickle.dump(us, fh, protocol=pickle.HIGHEST_PROTOCOL)
            tmp.replace(path)
        except OSError as exc:
            log.warning("impact view cache not written (%s): %s", path, exc)
    return us


def _remember(key: tuple, us: UniverseStudy) -> None:
    _STUDIES[key] = us
    while len(_STUDIES) > 4:
        _STUDIES.popitem(last=False)


# ---------------------------------------------------------------------------
# Cone arithmetic (percent space)
# ---------------------------------------------------------------------------
def _rows(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    return m[np.isfinite(m).all(axis=1)]


def _quartiles(rows: np.ndarray) -> np.ndarray | None:
    """(3, T): p25, median, p75 over rows; None with no rows."""
    if rows.shape[0] == 0:
        return None
    return np.percentile(rows, [25.0, 50.0, 75.0], axis=0)


def _widen(q: np.ndarray, floor: np.ndarray) -> tuple[np.ndarray, bool]:
    """Make p75 - p25 at least ``floor`` per session (symmetric about the median)."""
    q = q.copy()
    width = q[2] - q[0]
    short = (width < floor) & (floor > 0)
    if not short.any():
        return q, False
    extra = np.where(short, (floor - width) / 2.0, 0.0)
    q[0] = np.minimum(q[0] - extra, q[1])
    q[2] = np.maximum(q[2] + extra, q[1])
    return q, True


def _pool(us: UniverseStudy, cols: np.ndarray, T: int, exclude: int | None = None):
    """Stock-event observations (own, rel) of the given columns, each row a full path."""
    if exclude is not None:
        cols = cols[cols != exclude]
    if not len(cols):
        return np.empty((0, T)), np.empty((0, T)), 0
    block = us.own[:, :T, :][:, :, cols]                     # (E, T, M)
    rel = block - us.bench[:, :T, None]
    E, _, M = block.shape
    flat = np.transpose(block, (0, 2, 1)).reshape(E * M, T)
    flat_rel = np.transpose(rel, (0, 2, 1)).reshape(E * M, T)
    ev = np.repeat(np.arange(E), M)
    ok = np.isfinite(flat).all(axis=1)
    return flat[ok], flat_rel[ok], int(len(np.unique(ev[ok])))


# ---------------------------------------------------------------------------
# Subjects
# ---------------------------------------------------------------------------
@dataclass
class _Subj:
    kind: SubjectKind
    id: str
    name: str
    n_members: int | None
    basket_note: str | None
    own: np.ndarray                  # (E, T)
    rel: np.ndarray | None           # (E, T) or None (the Nifty itself)
    col: int | None = None           # stock column
    sector_k: int | None = None
    closes: np.ndarray | None = None  # price or level series up to as_of (for vol, last close)
    members: list[int] = field(default_factory=list)


def _basket_levels(panel: PricePanel, cols: Sequence[int], n: int) -> np.ndarray:
    """Equal-weight daily-rebalanced level series over the last ``n`` sessions, last = 100.

    Daily return = mean of the members' simple returns that day (members with both
    closes finite; at least ``MIN_SECTOR_MEMBERS``). NaN where there were too few."""
    px = panel.close[-(n + 1):][:, list(cols)]
    prev, cur = px[:-1], px[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cur / prev - 1.0
    r[~np.isfinite(r)] = np.nan
    r[np.abs(r) > loader.JUMP_THRESHOLD] = np.nan          # probable unadjusted split
    cnt = np.isfinite(r).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(r, axis=1) / cnt
    mean[cnt < MIN_SECTOR_MEMBERS] = np.nan
    ret = np.where(np.isfinite(mean), mean, 0.0)
    level = np.concatenate([[1.0], np.cumprod(1.0 + ret)])
    level = level / level[-1] * 100.0
    out = level.copy()
    out[1:][~np.isfinite(mean)] = np.nan                    # keep gaps visible to the vol step
    return out


def _vol(series: np.ndarray) -> float | None:
    s = np.asarray(series, dtype=float)[-(VOL_SESSIONS + 1):]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = s[1:] / s[:-1] - 1.0
    r = r[np.isfinite(r)]
    return float(np.std(r, ddof=1)) if len(r) >= MIN_VOL_OBS else None


def _bars_from_closes(dates: Sequence[date], closes: np.ndarray) -> list[Bar]:
    out: list[Bar] = []
    prev: float | None = None
    for d, c in zip(dates, closes):
        if not np.isfinite(c) or c <= 0:
            continue
        o = float(prev) if prev is not None else float(c)
        out.append(Bar(date=d, open=round(o, 4), high=round(max(o, c), 4),
                       low=round(min(o, c), 4), close=round(float(c), 4)))
        prev = float(c)
    # rounding can break low <= close; rebuild defensively
    return [b for b in out if b.low <= min(b.open, b.close) and max(b.open, b.close) <= b.high]


def _bars_from_ohlc(df: pd.DataFrame) -> list[Bar]:
    out = []
    for ts, r in df.iterrows():
        out.append(Bar(date=ts.date(), open=round(float(r["open"]), 4), high=round(float(r["high"]), 4),
                       low=round(float(r["low"]), 4), close=round(float(r["close"]), 4)))
    return out


# ---------------------------------------------------------------------------
# build_scenario_view
# ---------------------------------------------------------------------------
BASE_LIMITATIONS = [
    "Only stocks that still trade are in the price files (survivorship), so delisted names "
    "and their worst outcomes are missing.",
    "Few past events exist for most event types; the quartiles of so few paths are "
    "illustrative, not a forecast.",
    "Events close together share the same market moves, so there are fewer independent "
    "observations than events.",
    "Levels follow price only (no dividends). Sector labels come from the latest Market "
    "Cycle snapshot, not from the event date.",
]
THIN_LIMITATION = ("Names with fewer than 5 past events of their own borrow their range "
                   "from their sector, then from the market.")
BASKET_LIMITATION = ("The basket is an equal-weight average of the stocks with prices, "
                     "rebased to 100; it differs from a cap-weighted index and is not a "
                     "traded instrument.")


def _title(event_type: str, event_title: str | None) -> str:
    if event_title:
        return event_title
    return event_type.replace("_", " ").title() + " event"


def build_scenario_view(
    scope: Scope,
    event_type: str,
    as_of: date,
    event_date: date | None = None,
    direction: str | None = None,
    tags: Sequence[str] = (),
    horizon: int = 21,
    subject_id: str | None = None,
    *,
    event_title: str | None = None,
    panel: PricePanel | None = None,
    catalogue: Sequence[Any] | None = None,
    config: Any = None,
    cache_dir: Path | str | None = None,
    use_disk: bool = True,
) -> ScenarioView:
    """Scenario levels for one scope. See docs/scenario_levels.md for every rule.

    ``subject_id`` (optional) draws the levels of one member of the scope instead of the
    scope itself: a stock symbol (any scope) or a sector name (universe / Nifty 50
    scope). ``panel``, ``catalogue``, ``config`` and ``cache_dir`` are injection points
    for tests; by default the loader and config/events.yaml are used."""
    if int(horizon) < 1:
        raise ValueError("horizon must be at least 1 session")
    from mirofish.providers import pit
    pit.assert_not_future(as_of)
    horizon = int(horizon)
    et = str(getattr(event_type, "value", event_type))
    cfg = _config(config)
    if panel is None:
        panel = _get_panel(as_of, cfg)
    else:
        panel = truncate_panel(panel, as_of)
    ev_date = event_date or as_of
    title = _title(et, event_title)
    root = Path(cfg.root)
    val = validation_summary(root)
    validated = validation_passed(root)
    base = dict(
        scope=scope, event_type=et, event_title=title, event_date=ev_date,
        direction=direction, as_of=as_of, honesty_strip=val["honesty_strip"],
        validation_label=val["label"], validation_caveat=val["caveat"],
    )
    hs = sorted({h for h in HORIZONS if h <= horizon} | {horizon})

    if panel.empty:
        subj_kind = {ScopeKind.STOCK: SubjectKind.STOCK, ScopeKind.SECTOR: SubjectKind.SECTOR,
                     ScopeKind.NIFTY50: SubjectKind.INDEX}.get(scope.kind, SubjectKind.BASKET)
        sid = scope.symbol or scope.sector or scope.kind.value
        return ScenarioView(
            subject=Subject(kind=subj_kind, id=str(sid), name=scope.label()),
            horizons=hs, evidence_level="NONE",
            warnings=["no local price data; scenario levels not computed"] + list(panel.notes),
            limitations=list(BASE_LIMITATIONS), **base,
        )

    members = nifty50_members(cfg)
    resolved = resolve(scope, panel, cfg, members)
    cat = list(catalogue) if catalogue is not None else load_catalogue(cfg)
    us = get_universe_study(panel, cat, et, as_of, event_date, direction, tags, horizon,
                            cfg, cache_dir, use_disk)
    study = us.study
    T = horizon + 1

    subj = _pick_subject(scope, resolved, panel, us, T, subject_id, members)
    warnings: list[str] = list(study.match.warnings)
    warnings += [n for n in resolved.notes if n != NIFTY_NOTE]
    limitations = list(BASE_LIMITATIONS)
    if scope.kind is ScopeKind.NIFTY50:
        limitations.append(NIFTY_NOTE)
    if subj.kind is not SubjectKind.STOCK:
        limitations.append(BASKET_LIMITATION if subj.kind is not SubjectKind.INDEX else
                           "The index history is the Nifty 50 itself; its past events are "
                           "measured on the index, not on today's constituents.")
    if subj.kind is SubjectKind.STOCK or subj.kind is SubjectKind.SECTOR:
        limitations.append(THIN_LIMITATION)
    d = study.dropped
    if d.get("not_realised"):
        warnings.append(f"{d['not_realised']} same-type event(s) excluded: forward window "
                        f"not complete at {as_of} (point-in-time rule)")
    if study.n_events == 0:
        warnings.append(f"no usable past events of type {et}; no scenario levels")

    # ---- the subject's own analogue paths -------------------------------------
    P, R = subj.own, subj.rel
    valid = np.isfinite(P).all(axis=1) if P.size else np.zeros(0, bool)
    n_subject = int(valid.sum())

    last_close, bars, sigma_series, stale_note = _price_side(subj, panel, as_of, cfg, use_pit=True)
    if stale_note:
        warnings.append(stale_note)
    if last_close is None:
        warnings.append(f"no price history for {subj.name}; no levels")

    # ---- which estimate the cone rests on -------------------------------------
    abs_q = rel_q = None
    shrunk_to: str | None = None
    mode = "own"
    widened = False
    if study.n_events > 0 and not (subj.kind is SubjectKind.STOCK and subj.col is None):
        abs_q, rel_q, shrunk_to, mode, widened, extra = _cone(us, subj, valid, T, panel)
        warnings += extra
    if mode != "own" and abs_q is not None:
        what = "sector" if mode == "sector" else "market"
        warnings.append(
            f"Only {n_subject} past event(s) have this {_what(subj)}'s own data; the range is "
            f"drawn from its {what}."
        )
    if widened:
        warnings.append("The range was widened to a minimum width from sector or market dispersion.")

    # ---- levels ----------------------------------------------------------------
    levels_abs: list[LevelPoint] = []
    levels_rel: list[LevelPoint] = []
    analogues: list[AnalogueLine] = []
    band: list[BandPoint] = []
    lc = float(last_close) if last_close else None
    if lc is not None and abs_q is not None:
        for s in range(T):
            v = lc * (1.0 + abs_q[:, s] / 100.0)
            levels_abs.append(LevelPoint(session=s, p25=round(float(v[0]), 2),
                                         median=round(float(v[1]), 2), p75=round(float(v[2]), 2)))
    if rel_q is not None and R is not None:
        for s in range(T):
            levels_rel.append(LevelPoint(session=s, p25=round(float(rel_q[0, s]), 3),
                                         median=round(float(rel_q[1, s]), 3),
                                         p75=round(float(rel_q[2, s]), 3)))
    for e in np.where(valid)[0]:
        w = study.windows[e]
        pa = ([round(lc * (1.0 + float(x) / 100.0), 2) for x in P[e]] if lc is not None else None)
        pr = ([round(float(x), 3) for x in R[e]] if R is not None else [])
        analogues.append(AnalogueLine(event=w.label, date=w.event_date, path_abs=pa, path_rel=pr))
    if lc is not None and sigma_series is not None:
        sig = _vol(sigma_series)
        if sig is not None:
            for s in range(T):
                spread = sig * np.sqrt(s)
                band.append(BandPoint(session=s, low=round(max(lc * (1 - spread), 0.0), 2),
                                      high=round(lc * (1 + spread), 2)))
        else:
            warnings.append("not enough daily history for the normal-day band")

    # ---- evidence --------------------------------------------------------------
    if abs_q is None:
        lvl = "NONE"
    elif mode == "own":
        lvl = evidence_level(n_subject, validated)
    else:
        lvl = "THIN"
    ceilings = [data_ceiling(n_subject, study.n_events)] if mode == "own" else []
    if subj.kind is not SubjectKind.STOCK:
        ceilings.append(data_ceiling(resolved.with_prices, resolved.requested))
    if stale_note:
        ceilings.append("THIN")
    for c in ceilings:
        capped = cap_evidence(lvl, c)
        if capped != lvl:
            warnings.append(f"evidence capped at {capped} for sparse data")
            lvl = capped
    if lvl == "THIN":
        warnings.append(f"THIN evidence: {n_subject} past event(s) with this "
                        f"{_what(subj)}'s own data; read as an illustration, not a forecast")

    subject = Subject(kind=subj.kind, id=subj.id, name=subj.name, n_members=subj.n_members,
                      basket_note=subj.basket_note)
    return ScenarioView(
        subject=subject, horizons=hs, last_close=(round(lc, 4) if lc is not None else None),
        history=bars, levels_abs=levels_abs, levels_rel=levels_rel, baseline_band=band,
        analogues=analogues, n_events=study.n_events, n_events_subject=min(n_subject, study.n_events),
        evidence_level=lvl, shrunk_to=(shrunk_to if abs_q is not None else None),
        warnings=_dedupe(warnings), limitations=limitations, **base,
    )


def _dedupe(xs: Sequence[str]) -> list[str]:
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _what(subj: _Subj) -> str:
    return {SubjectKind.STOCK: "stock", SubjectKind.SECTOR: "sector"}.get(subj.kind, "subject")


def _pick_subject(
    scope: Scope, resolved: Resolved, panel: PricePanel, us: UniverseStudy, T: int,
    subject_id: str | None, members: Sequence[Any],
) -> _Subj:
    bench = us.bench[:, :T]
    cols = panel.column_map()
    sid = subject_id
    if sid is not None and scope.kind is ScopeKind.STOCK:
        if panel_symbol(sid, panel, members) not in (None, panel_symbol(str(scope.symbol), panel, members)):
            raise ValueError(f"subject {sid!r} is not the scoped stock {scope.symbol!r}")
        sid = None

    if sid is not None:
        sym = panel_symbol(sid, panel, members)
        if sym is not None:
            if sym not in set(resolved.symbols):
                raise ValueError(f"{sid!r} is not in scope {scope.key()}")
            return _stock_subj(panel, us, sym, T)
        sec = str(sid)
        if scope.kind in (ScopeKind.UNIVERSE, ScopeKind.NIFTY50) and sec in panel.sectors:
            return _sector_subj(panel, us, sec, T)
        raise ValueError(f"{sid!r} is not a stock or sector in scope {scope.key()}")

    if scope.kind is ScopeKind.STOCK:
        if not resolved.symbols:
            return _Subj(SubjectKind.STOCK, str(scope.symbol), str(scope.symbol), None, None,
                         np.full((len(bench), T), np.nan), np.full((len(bench), T), np.nan))
        return _stock_subj(panel, us, resolved.symbols[0], T)
    if scope.kind is ScopeKind.SECTOR:
        return _sector_subj(panel, us, str(scope.sector), T, resolved)
    if scope.kind is ScopeKind.NIFTY50:
        return _Subj(SubjectKind.INDEX, "NIFTY50", "Nifty 50", resolved.with_prices, None,
                     bench.copy(), None, closes=panel.bench.copy())
    # UNIVERSE
    uni = us.uni_own[:, :T]
    cols_all = list(range(len(panel.symbols)))
    return _Subj(
        SubjectKind.BASKET, "UNIVERSE", "All stocks with prices", resolved.with_prices,
        f"Equal-weight average of the {resolved.with_prices} stocks with prices, rebased so "
        f"the latest close is 100.",
        uni, uni - bench, members=cols_all,
    )


def _stock_subj(panel: PricePanel, us: UniverseStudy, sym: str, T: int) -> _Subj:
    i = panel.column(sym)
    own = us.own[:, :T, i]
    m = panel.meta.get(sym)
    return _Subj(SubjectKind.STOCK, sym, (m.name if m and m.name else sym), None, None,
                 own, own - us.bench[:, :T], col=i, closes=panel.close[:, i])


def _sector_subj(panel: PricePanel, us: UniverseStudy, sec: str, T: int,
                 resolved: Resolved | None = None) -> _Subj:
    k = panel.sectors.index(sec) if sec in panel.sectors else None
    cols = [int(c) for c in np.where(panel.sector_idx == k)[0]] if k is not None else []
    E = us.bench.shape[0]
    own = us.sector_own[:, :T, k] if k is not None else np.full((E, T), np.nan)
    n = len(cols)
    return _Subj(
        SubjectKind.SECTOR, sec, sec, n,
        f"Equal-weight average of the {n} {sec} stocks with prices, rebased so the latest "
        f"close is 100.",
        own, own - us.bench[:, :T], sector_k=k, members=cols,
    )


def _cone(us: UniverseStudy, subj: _Subj, valid: np.ndarray, T: int, panel: PricePanel):
    """(abs_q, rel_q, shrunk_to, mode, widened, warnings): the (3, T) percent cones."""
    warnings: list[str] = []
    P, R = subj.own, subj.rel
    n_sub = int(valid.sum())
    own_abs = _quartiles(_rows(P))
    own_rel = _quartiles(_rows(R)) if R is not None else None
    kind = subj.kind
    mode = "own"
    abs_q, rel_q = own_abs, own_rel
    shrunk = {SubjectKind.STOCK: "stock", SubjectKind.SECTOR: "sector"}.get(kind, "market")

    if n_sub < THIN_BELOW and kind in (SubjectKind.STOCK, SubjectKind.SECTOR):
        fb = None
        if kind is SubjectKind.STOCK:
            sec_cols = (np.where(panel.sector_idx == panel.sector_idx[subj.col])[0]
                        if panel.sector_idx[subj.col] >= 0 else np.array([], int))
            for label, cols in (("sector", sec_cols), ("market", np.arange(len(panel.symbols)))):
                a, r, ne = _pool(us, cols, T, exclude=subj.col)
                if len(a) >= MIN_POOL_ROWS and ne >= MIN_POOL_EVENTS:
                    fb = (label, _quartiles(a), _quartiles(r))
                    break
        else:                                     # a sector basket falls back to the market basket
            uni = us.uni_own[:, :T]
            if np.isfinite(uni).all(axis=1).sum() >= MIN_POOL_EVENTS:
                fb = ("market", _quartiles(_rows(uni)), _quartiles(_rows(uni - us.bench[:, :T])))
        if fb is not None:
            mode, abs_q, rel_q = fb[0], fb[1], fb[2]
            shrunk = fb[0]
        elif n_sub == 0:
            return None, None, None, "none", False, ["no past event has data for this subject"]

    if abs_q is None:
        return None, None, None, "none", False, warnings

    widened = False
    # minimum width: share of the sector (else market) pooled spread for a stock's own
    # cone, then a tiny last-resort width so no session after 0 is a single point
    if kind is SubjectKind.STOCK and mode == "own":
        sec_k = panel.sector_idx[subj.col]
        cols = np.where(panel.sector_idx == sec_k)[0] if sec_k >= 0 else np.arange(len(panel.symbols))
        a, r, ne = _pool(us, cols, T, exclude=subj.col)
        if len(a) < MIN_POOL_ROWS or ne < MIN_POOL_EVENTS:
            a, r, ne = _pool(us, np.arange(len(panel.symbols)), T, exclude=subj.col)
        qa, qr = _quartiles(a), _quartiles(r)
        if qa is not None:
            abs_q, w1 = _widen(abs_q, FLOOR_FRACTION * (qa[2] - qa[0]))
            widened |= w1
        if qr is not None and rel_q is not None:
            rel_q, w2 = _widen(rel_q, FLOOR_FRACTION * (qr[2] - qr[0]))
            widened |= w2
    eps = EPS_PCT * np.sqrt(np.arange(T, dtype=float))
    abs_q, w3 = _widen(abs_q, eps)
    widened |= w3
    if rel_q is not None:
        rel_q, w4 = _widen(rel_q, eps)
        widened |= w4
    return abs_q, rel_q, shrunk, mode, widened, warnings


def _price_side(subj: _Subj, panel: PricePanel, as_of: date, cfg: Any, use_pit: bool = True):
    """(last_close, bars, series for volatility, stale warning)."""
    dates = panel.dates
    from_loader = bool(panel.sources.get("stamp"))
    note = None
    if subj.kind is SubjectKind.STOCK:
        if subj.col is None or subj.closes is None:
            return None, [], None, None
        closes = subj.closes
        lb = panel.last_bar.get(subj.id)
        stale = None
        if lb is not None:
            gap = len(dates) - 1 - dates.index(lb) if lb in dates else 0
            if gap > loader.STALE_SESSIONS:
                note = (f"stale prices: the last bar for {subj.id} is {lb}, {gap} sessions "
                        f"before {as_of}")
                stale = True
        idx = np.where(np.isfinite(closes))[0]
        if not len(idx):
            return None, [], None, "no usable prices"
        j = int(idx[-1])
        last_close = float(closes[j])
        bars: list[Bar] = []
        if from_loader:
            try:
                df = loader.load_ohlc(subj.id, as_of, HISTORY_SESSIONS, cfg)
                if len(df) and abs(float(df["close"].iloc[-1]) / last_close - 1.0) < 0.005:
                    bars = _bars_from_ohlc(df)
            except Exception as exc:  # noqa: BLE001
                log.warning("ohlc for %s unavailable: %s", subj.id, exc)
        if not bars:
            lo = max(0, j + 1 - HISTORY_SESSIONS)
            bars = _bars_from_closes(dates[lo: j + 1], closes[lo: j + 1])
        return last_close, bars, closes[: j + 1], note

    if subj.kind is SubjectKind.INDEX:
        closes = panel.bench
        last_close = float(closes[-1])
        bars = []
        if from_loader:
            try:
                df = loader.load_ohlc(loader.BENCHMARK, as_of, HISTORY_SESSIONS, cfg)
                if len(df) and abs(float(df["close"].iloc[-1]) / last_close - 1.0) < 0.005:
                    bars = _bars_from_ohlc(df)
            except Exception as exc:  # noqa: BLE001
                log.warning("ohlc for the index unavailable: %s", exc)
        if not bars:
            lo = max(0, len(dates) - HISTORY_SESSIONS)
            bars = _bars_from_closes(dates[lo:], closes[lo:])
        return last_close, bars, closes, note

    # baskets (sector or universe): equal-weight, rebased so the latest close is 100
    cols = subj.members
    if not cols:
        return None, [], None, None
    n = max(HISTORY_SESSIONS, VOL_SESSIONS + 1)
    n = min(n, len(dates) - 1)
    levels = _basket_levels(panel, cols, n)
    lo = len(levels) - HISTORY_SESSIONS
    d_all = dates[-len(levels):]
    bars = _bars_from_closes(d_all[max(lo, 0):], levels[max(lo, 0):])
    return 100.0, bars, levels, note


# ---------------------------------------------------------------------------
# build_scope_overview
# ---------------------------------------------------------------------------
def build_scope_overview(
    scope: Scope,
    event_type: str,
    as_of: date,
    event_date: date | None = None,
    direction: str | None = None,
    tags: Sequence[str] = (),
    horizon: int = 21,
    *,
    panel: PricePanel | None = None,
    catalogue: Sequence[Any] | None = None,
    config: Any = None,
    cache_dir: Path | str | None = None,
    use_disk: bool = True,
) -> dict[str, Any]:
    """What Level 1 and the treemap need for one scope: the market, sector and stock
    rows (the ``outputs.event_impact`` shape, plain dicts) filtered to the scope, plus
    coverage. Rows are the universe study's rows, so a Nifty 50 row equals the same
    stock's universe row."""
    from mirofish.providers import pit
    pit.assert_not_future(as_of)
    et = str(getattr(event_type, "value", event_type))
    cfg = _config(config)
    panel = _get_panel(as_of, cfg) if panel is None else truncate_panel(panel, as_of)
    root = Path(cfg.root)
    validated = validation_passed(root)
    out: dict[str, Any] = {
        "schema": "1.0", "scope": scope.model_dump(mode="json"), "scope_key": scope.key(),
        "label": scope.label(), "event_type": et, "as_of": as_of.isoformat(),
        "event_date": (event_date or as_of).isoformat(), "direction": direction,
        "horizons": [], "n_events": 0, "n_events_same_direction": None,
        "evidence_level": "NONE", "market": {}, "sectors": [], "stocks": [],
        "coverage": {"requested": 0, "with_prices": 0, "with_evidence": 0, "text": "",
                     "nifty_members_missing": []},
        "warnings": [], "notes": [], "limitations": list(BASE_LIMITATIONS),
    }
    if panel.empty:
        out["warnings"] = ["no local price data; overview not computed"] + list(panel.notes)
        return out
    members = nifty50_members(cfg)
    resolved = resolve(scope, panel, cfg, members)
    cat = list(catalogue) if catalogue is not None else load_catalogue(cfg)
    us = get_universe_study(panel, cat, et, as_of, event_date, direction, tags, horizon,
                            cfg, cache_dir, use_disk)
    study = us.study
    replay = is_replay(panel, as_of)
    if us._rows is None:
        us._rows = build_rows(panel, study, hide_phase=replay)
    sectors, stocks = us._rows

    keep = set(resolved.symbols)
    st_rows = [s.model_dump(mode="json") for s in stocks if s.symbol in keep]
    sec_keep = set(resolved.sector_names) | {s["sector"] for s in st_rows}
    if scope.kind is ScopeKind.UNIVERSE:
        sec_keep = set(panel.sectors)
    sec_rows = [s.model_dump(mode="json") for s in sectors if s.sector in sec_keep]

    level, cap_note = overall_evidence(study, validated)
    warns = list(study.match.warnings)
    if cap_note:
        warns.append(cap_note)
    if replay:
        warns.append("historical replay: sector, traded value and Market Cycle phase come "
                     f"from the {panel.sources.get('universe_snapshot_date')} snapshot; "
                     "the phase is hidden")
    d = study.dropped
    if d.get("not_realised"):
        warns.append(f"{d['not_realised']} same-type event(s) excluded: forward window not "
                     f"complete at {as_of} (point-in-time rule)")
    if study.n_events == 0:
        warns.append(f"no usable past events of type {et}; no impact estimate")
    stale = [s for s in panel.stale_symbols() if s in keep]
    if stale:
        warns.append(f"stale prices: {len(stale)} symbol(s) in this view have a last bar "
                     f"more than {loader.STALE_SESSIONS} sessions before {as_of}")

    mk = {}
    for h in study.horizons:
        m = study.market.get(h)
        if m:
            mk[str(h)] = {"median": m["median"], "p25": m["p25"], "p75": m["p75"],
                          "n": int(m["n"]), "hit_rate": m["hit_rate"]}
    out.update(
        horizons=list(study.horizons), n_events=study.n_events,
        n_events_same_direction=study.match.n_same_direction, evidence_level=level,
        market=mk, sectors=sec_rows, stocks=st_rows,
        coverage=resolved.coverage(with_evidence=len(st_rows)),
        warnings=_dedupe(warns), notes=list(resolved.notes),
    )
    if scope.kind is ScopeKind.NIFTY50:
        out["limitations"].append(NIFTY_NOTE)
    return out
