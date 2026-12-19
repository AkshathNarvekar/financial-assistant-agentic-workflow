"""Price loader for the impact engine: merges two local price sources.

Sources (both optional, both read-only, no network):
  * archive    LOCAL_HISTORY_PATH (via config): ``<SYMBOL>.NS.csv`` and ``_NSEI.parquet``
  * panel      parent repo ``data/panel_cache/prices/*.parquet`` (default
               ``<mirofish root>/../data/panel_cache/prices``; override with env
               ``MIROFISH_PANEL_CACHE``). Needed for dates after the archive ends.
  * extension  ``LOCAL_HISTORY_EXT_PATH`` (default: ``history_ext`` next to the archive
               folder, if it exists): same CSV layout as the archive, covering the dates after
               the archive ends. Extension rows REPLACE archive rows on overlapping dates; the
               older rows are rescaled by the median close ratio on the overlap when the two
               files sit on different bases (a split after the archive was cut): a splice on
               returns, so no level jump enters the series.
  * universe   parent repo ``data/universe_cycle/latest.csv`` (override dir with env
               ``MARKET_CYCLE_DATA_DIR``): sector, Market Cycle phase, traded value.
               A missing file is tolerated.
  * aliases    ``config/coverage.yaml`` ``price_aliases`` (renamed tickers, e.g. ETERNAL uses
               ZOMATO history before the rename). The alias series is folded into the canonical
               symbol (older dates only) and the alias is dropped from the universe.

Rules
  * The raw ``Close`` column is used from BOTH sources (never ``Adj Close``) so the two
    series share one basis and splice without a level jump. Returns are therefore
    price returns, dividends excluded.
  * Rows are de-duplicated by (symbol, date); where archive and panel cache both have a
    date the archive row wins (the two agree to rounding where they overlap); an
    extension row beats both.
  * The session calendar is the Nifty (``_NSEI``) calendar. Stock gaps of at most 5
    sessions are forward filled; longer gaps stay missing. Nothing is invented
    before a stock's first bar or after its last bar.
  * Point-in-time: ``load_panel(as_of)`` drops every bar dated after ``as_of``.
"""

from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

BENCHMARK = "_NSEI"
ENV_PANEL_CACHE = "MIROFISH_PANEL_CACHE"
ENV_CYCLE_DIR = "MARKET_CYCLE_DATA_DIR"
ENV_EXT = "LOCAL_HISTORY_EXT_PATH"
SPLICE_TOL = 0.005          # overlap close ratio further than this from 1 = different basis
SPLICE_MIN_OVERLAP = 3      # dates needed to estimate the ratio
STALE_SESSIONS = 10         # a last bar older than this many sessions before as_of is stale
PRICE_COLS = ("open", "high", "low", "close")
FFILL_LIMIT = 5
#: A single-day move beyond this is treated as a probable unadjusted corporate action
#: (split, bonus, reverse split). Any stock-event window containing one is dropped.
JUMP_THRESHOLD = 0.40
CRORE = 1.0e7


@dataclass
class SymbolMeta:
    symbol: str
    name: str = ""
    sector: str = "Unclassified"
    phase: str | None = None
    traded_value: float | None = None     # rupees per day (latest.csv gives crore)


@dataclass
class PricePanel:
    """Aligned close matrix on the Nifty session calendar (<= as_of)."""

    dates: list[date] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    close: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    bench: np.ndarray = field(default_factory=lambda: np.empty(0))
    jump_cum: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=np.int32))
    meta: dict[str, SymbolMeta] = field(default_factory=dict)
    sectors: list[str] = field(default_factory=list)
    sector_idx: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))  # -1 = none
    as_of: date | None = None
    sources: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    #: last real bar (no forward fill) per symbol, <= as_of
    last_bar: dict[str, date] = field(default_factory=dict)
    _col: dict[str, int] = field(default_factory=dict, repr=False, compare=False)

    @property
    def empty(self) -> bool:
        return len(self.dates) == 0 or len(self.symbols) == 0

    def column_map(self) -> dict[str, int]:
        """symbol -> column index (built once; rebuilt if the symbol list changed)."""
        if len(self._col) != len(self.symbols):
            self._col = {s: i for i, s in enumerate(self.symbols)}
        return self._col

    def column(self, symbol: str) -> int:
        try:
            return self.column_map()[symbol]
        except KeyError:
            raise ValueError(f"{symbol!r} is not in the panel") from None

    def stale_symbols(self, sessions: int = STALE_SESSIONS) -> list[str]:
        """Symbols whose last real bar is more than ``sessions`` sessions before the
        panel's last date (the point-in-time as_of session)."""
        if self.empty:
            return []
        idx = {d: i for i, d in enumerate(self.dates)}
        last = len(self.dates) - 1
        out = []
        for sym in self.symbols:
            lb = self.last_bar.get(sym)
            if lb is None:
                continue
            i = idx.get(lb)
            if i is None or last - i > sessions:
                out.append(sym)
        return out

    def coverage(self, t0: int, horizon: int) -> int:
        """Stocks with a usable close at both t0 and t0+horizon."""
        j = t0 + horizon
        if t0 < 0 or j >= len(self.dates):
            return 0
        return int((np.isfinite(self.close[t0]) & np.isfinite(self.close[j])).sum())


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def _root(config: Any) -> Path:
    root = getattr(config, "root", None)
    return Path(root) if root else Path(__file__).resolve().parents[3]


def archive_dir(config: Any = None) -> Path:
    if config is None:
        from mirofish.core.config import get_config

        config = get_config()
    return config.path("providers.local_history.path", "./data/raw/history")


def panel_cache_dir(config: Any = None) -> Path:
    env = os.environ.get(ENV_PANEL_CACHE)
    if env:
        return Path(env)
    return (_root(config) / ".." / "data" / "panel_cache" / "prices").resolve()


def ext_dir(config: Any = None, archive: Path | str | None = None) -> Path | None:
    """Extension price directory: env ``LOCAL_HISTORY_EXT_PATH`` if set; otherwise the
    ``history_ext`` folder next to the archive folder when it exists; otherwise None."""
    env = os.environ.get(ENV_EXT)
    if env:
        return Path(env)
    a = Path(archive) if archive is not None else archive_dir(config)
    cand = a.parent / "history_ext"
    return cand if cand.is_dir() else None


def universe_file(config: Any = None) -> Path:
    env = os.environ.get(ENV_CYCLE_DIR)
    if env:
        return Path(env) / "latest.csv"
    return (_root(config) / ".." / "data" / "universe_cycle" / "latest.csv").resolve()


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------
def norm_symbol(stem: str) -> str:
    s = stem.strip().upper()
    return s[:-3] if s.endswith(".NS") else s


def _read_close(path: Path) -> pd.Series | None:
    """One file -> Series of raw closes indexed by normalised date, or None."""
    try:
        if path.suffix.lower() in {".parquet", ".pq"}:
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop the load
        log.warning("impact loader: cannot read %s (%s)", path, exc)
        return None
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "date" not in cols or "close" not in cols:
        log.warning("impact loader: %s lacks date/close", path)
        return None
    d = pd.to_datetime(df[cols["date"]], errors="coerce")
    c = pd.to_numeric(df[cols["close"]], errors="coerce")
    s = pd.Series(c.to_numpy(dtype=float), index=d.dt.normalize())
    s = s[(~s.index.isna()) & np.isfinite(s.to_numpy()) & (s.to_numpy() > 0)]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s if len(s) else None


def _scan_dir(directory: Path | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if directory is None or not Path(directory).is_dir():
        return out
    for p in sorted(Path(directory).iterdir()):
        if p.suffix.lower() in {".csv", ".parquet", ".pq"} and p.is_file():
            out.setdefault(norm_symbol(p.stem), p)
    return out


def _read_ohlc(path: Path) -> pd.DataFrame | None:
    """One file -> DataFrame (index: normalised date; columns open/high/low/close),
    or None. Rows with a non-positive or missing price are dropped."""
    try:
        if path.suffix.lower() in {".parquet", ".pq"}:
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        log.warning("impact loader: cannot read %s (%s)", path, exc)
        return None
    cols = {str(c).strip().lower(): c for c in df.columns}
    if "date" not in cols or "close" not in cols:
        return None
    d = pd.to_datetime(df[cols["date"]], errors="coerce").dt.normalize()
    out = pd.DataFrame(index=d)
    for k in PRICE_COLS:
        src = cols.get(k, cols["close"])          # a missing O/H/L falls back to the close
        out[k] = pd.to_numeric(df[src], errors="coerce").to_numpy(dtype=float)
    ok = (~out.index.isna()) & np.isfinite(out.to_numpy()).all(axis=1) & (out.to_numpy() > 0).all(axis=1)
    out = out[ok]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out if len(out) else None


def _close_of(x: pd.Series | pd.DataFrame) -> pd.Series:
    return x["close"] if isinstance(x, pd.DataFrame) else x


def level_ratio(newer: pd.Series | pd.DataFrame, older: pd.Series | pd.DataFrame) -> float | None:
    """Median newer/older close on the dates both have; None with fewer than
    ``SPLICE_MIN_OVERLAP`` common dates."""
    n, o = _close_of(newer), _close_of(older)
    common = n.index.intersection(o.index)
    if len(common) < SPLICE_MIN_OVERLAP:
        return None
    r = (n.loc[common] / o.loc[common]).to_numpy(dtype=float)
    r = r[np.isfinite(r) & (r > 0)]
    return float(np.median(r)) if len(r) >= SPLICE_MIN_OVERLAP else None


def splice(
    newer: pd.Series | pd.DataFrame,
    older: pd.Series | pd.DataFrame,
    ratio: float | None = None,
) -> tuple[pd.Series | pd.DataFrame, float]:
    """Combine two histories of one symbol. ``newer`` wins on overlapping dates; the
    ``older`` rows it does not replace are rescaled by the overlap close ratio when it
    differs from 1 by more than ``SPLICE_TOL`` (a split or bonus between the two cuts),
    so the join carries the newer series' return, not a level jump. A known ``ratio``
    (newer / older, e.g. from the extension manifest) is used as given instead of the
    estimate. Returns the merged object and the ratio applied (1.0 when none)."""
    r = ratio if (ratio is not None and ratio > 0) else level_ratio(newer, older)
    ratio = r if (r is not None and abs(r - 1.0) > SPLICE_TOL) else 1.0
    if ratio != 1.0:
        older = older * ratio if isinstance(older, pd.Series) else older.assign(
            **{k: older[k] * ratio for k in PRICE_COLS}
        )
    merged = pd.concat([newer, older])
    merged = merged[~merged.index.duplicated(keep="first")].sort_index()
    return merged, ratio


def read_universe(path: Path | None) -> dict[str, SymbolMeta]:
    """Sector / phase / traded value per symbol from latest.csv. {} when absent."""
    meta: dict[str, SymbolMeta] = {}
    if path is None or not Path(path).is_file():
        return meta
    try:
        with Path(path).open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                tick = (row.get("ticker") or "").strip()
                if not tick:
                    continue
                sym = norm_symbol(tick)
                try:
                    tv = float(row.get("avg_traded_value_cr") or "")
                    tv = tv * CRORE if np.isfinite(tv) else None
                except ValueError:
                    tv = None
                phase = (row.get("cycle_phase") or "").strip()
                meta[sym] = SymbolMeta(
                    symbol=sym,
                    name=(row.get("company_name") or "").strip(),
                    sector=(row.get("sector") or "").strip() or "Unclassified",
                    phase=phase.title() if phase else None,
                    traded_value=tv,
                )
    except Exception as exc:  # noqa: BLE001
        log.warning("impact loader: cannot read %s (%s)", path, exc)
        return {}
    return meta


def read_snapshot_date(path: Path | None) -> date | None:
    """Latest ``as_of_date`` in latest.csv (the Market Cycle snapshot date), or None."""
    if path is None or not Path(path).is_file():
        return None
    best: date | None = None
    try:
        with Path(path).open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                raw = (row.get("as_of_date") or "").strip()[:10]
                if not raw:
                    continue
                try:
                    d = date.fromisoformat(raw)
                except ValueError:
                    continue
                if best is None or d > best:
                    best = d
    except Exception:  # noqa: BLE001
        return None
    return best


def read_sector_counts(path: Path | None) -> dict[str, int]:
    """Classified stocks per sector in latest.csv (priced or not). {} when absent."""
    out: dict[str, int] = {}
    if path is None or not Path(path).is_file():
        return out
    try:
        with Path(path).open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if not (row.get("ticker") or "").strip():
                    continue
                sec = (row.get("sector") or "").strip() or "Unclassified"
                out[sec] = out.get(sec, 0) + 1
    except Exception:  # noqa: BLE001
        return {}
    return out


def read_ext_ratios(ext: Path | None) -> dict[str, float]:
    """symbol -> level_ratio (extension / archive close) from ``_manifest.json`` for the
    symbols flagged as a basis shift (split, bonus, demerger after the archive was cut).
    The archive rows of those symbols must be multiplied by it before merging."""
    if ext is None or not (Path(ext) / "_manifest.json").is_file():
        return {}
    try:
        import json

        raw = json.loads((Path(ext) / "_manifest.json").read_text(encoding="utf-8"))
        syms = raw.get("symbols") or {}
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, float] = {}
    for name, rec in syms.items():
        ov = (rec or {}).get("overlap") or {}
        r = ov.get("level_ratio")
        try:
            r = float(r)
        except (TypeError, ValueError):
            continue
        if ov.get("basis_shift") and r > 0 and abs(r - 1.0) > SPLICE_TOL:
            out[norm_symbol(str(name))] = r
    return out


# ---------------------------------------------------------------------------
# Price aliases (renamed tickers), from config/coverage.yaml
# ---------------------------------------------------------------------------
def load_aliases(config: Any = None) -> dict[str, list[str]]:
    """canonical symbol -> [older symbols whose history belongs to it]. {} if the file
    is absent or unreadable (aliases are optional)."""
    path = _root(config) / "config" / "coverage.yaml"
    try:
        import yaml

        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, list[str]] = {}
    for c in (raw.get("nifty50") or {}).get("constituents") or []:
        sym = norm_symbol(str(c.get("symbol", "")))
        al = [norm_symbol(str(a)) for a in (c.get("price_aliases") or [])]
        al = [a for a in al if a and a != sym]
        if sym and al:
            out[sym] = al
    return out


# ---------------------------------------------------------------------------
# Assembly (pure; unit-tested with synthetic frames)
# ---------------------------------------------------------------------------
def merge_series(first: pd.Series | None, second: pd.Series | None) -> pd.Series | None:
    """De-duplicate by date; `first` wins where both have a date."""
    parts = [s for s in (first, second) if s is not None and len(s)]
    if not parts:
        return None
    merged = pd.concat(parts)
    merged = merged[~merged.index.duplicated(keep="first")].sort_index()
    return merged


def build_panel(
    stock_series: dict[str, pd.Series],
    bench: pd.Series | None,
    meta: dict[str, SymbolMeta] | None = None,
    as_of: date | None = None,
    sources: dict[str, Any] | None = None,
) -> PricePanel:
    """Assemble the aligned panel. Every bar after `as_of` is dropped first."""
    meta = meta or {}
    panel = PricePanel(meta={}, as_of=as_of, sources=dict(sources or {}))
    if bench is None or not len(bench):
        panel.notes.append("no benchmark (_NSEI) history found")
        return panel

    cut = pd.Timestamp(as_of) if as_of is not None else None
    b = bench if cut is None else bench[bench.index <= cut]
    if not len(b):
        panel.notes.append("benchmark has no bars on or before as_of")
        return panel
    calendar = b.index

    cols: dict[str, pd.Series] = {}
    for sym, s in stock_series.items():
        if s is None or not len(s):
            continue
        if cut is not None:
            s = s[s.index <= cut]
        if len(s):
            cols[sym] = s
    if not cols:
        panel.notes.append("no stock history found")
        return panel

    raw = pd.concat(cols, axis=1, sort=True).reindex(calendar)
    last_valid = raw.apply(pd.Series.last_valid_index)
    frame = raw.ffill(limit=FFILL_LIMIT)
    frame = frame.dropna(axis=1, how="all")
    close = frame.to_numpy(dtype=float)
    prev = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        jump = np.abs(close / prev - 1.0) > JUMP_THRESHOLD
    jump &= np.isfinite(close) & np.isfinite(prev)

    panel.dates = [d.date() for d in calendar]
    panel.symbols = [str(c) for c in frame.columns]
    panel.close = close
    panel.bench = b.to_numpy(dtype=float)
    panel.jump_cum = np.cumsum(jump, axis=0).astype(np.int32)
    panel.last_bar = {
        str(c): last_valid[c].date() for c in frame.columns if last_valid[c] is not None
    }
    panel.meta = {
        s: meta.get(s, SymbolMeta(symbol=s)) for s in panel.symbols
    }
    panel.sectors = sorted(
        {m.sector for m in panel.meta.values() if m.sector != "Unclassified"}
    )
    s_index = {s: i for i, s in enumerate(panel.sectors)}
    panel.sector_idx = np.array(
        [s_index.get(panel.meta[s].sector, -1) for s in panel.symbols], dtype=int
    )
    return panel


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
_CACHE: dict[tuple, tuple[dict[str, pd.Series], pd.Series | None, dict[str, Any]]] = {}


def _dir_stamp(path: Path | None) -> tuple:
    """Changes when a file is added, removed or rewritten (count, newest mtime, bytes)."""
    if path is None or not Path(path).exists():
        return (str(path), None)
    p = Path(path)
    try:
        if not p.is_dir():
            return (str(p), p.stat().st_mtime_ns, 0)
        n = size = newest = 0
        with os.scandir(p) as it:
            for e in it:
                if e.is_file():
                    st = e.stat()
                    n += 1
                    size += st.st_size
                    newest = max(newest, st.st_mtime_ns)
        return (str(p), newest, n, size)
    except OSError:
        return (str(p), None)


def price_stamp(
    archive: Path | None, panel_dir: Path | None, ext: Path | None = None
) -> str:
    """Short text identifying the price data on disk (used as a cache key)."""
    import hashlib

    raw = repr((_dir_stamp(archive), _dir_stamp(panel_dir), _dir_stamp(ext)))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _load_series(
    archive: Path | None,
    panel_dir: Path | None,
    ext: Path | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> tuple[dict[str, pd.Series], pd.Series | None, dict[str, Any]]:
    aliases = aliases or {}
    key = (
        _dir_stamp(archive), _dir_stamp(panel_dir), _dir_stamp(ext),
        tuple(sorted((k, tuple(v)) for k, v in aliases.items())),
    )
    if key in _CACHE:
        return _CACHE[key]

    a_files, p_files, e_files = _scan_dir(archive), _scan_dir(panel_dir), _scan_dir(ext)
    manifest_ratio = read_ext_ratios(ext)
    series: dict[str, pd.Series] = {}
    only_a = only_p = both = 0
    n_ext = ext_only = 0
    rescaled: dict[str, float] = {}
    tags: dict[str, str] = {}
    bench: pd.Series | None = None
    for sym in sorted(set(a_files) | set(p_files) | set(e_files)):
        sa = _read_close(a_files[sym]) if sym in a_files else None
        sp = _read_close(p_files[sym]) if sym in p_files else None
        se = _read_close(e_files[sym]) if sym in e_files else None
        if se is None:
            merged = merge_series(sa, sp)           # archive first: it wins duplicates
        else:                                       # extension replaces older rows
            merged = se
            for older, known in ((sa, manifest_ratio.get(sym)), (sp, None)):
                if older is not None:
                    merged, ratio = splice(merged, older, known)
                    if ratio != 1.0:
                        rescaled[sym] = ratio
        if merged is None:
            continue
        if sym == BENCHMARK:
            bench = merged
            continue
        series[sym] = merged
        tags[sym] = "+".join(
            n for n, x in (("archive", sa), ("panel", sp), ("ext", se)) if x is not None
        )
        if se is not None:
            n_ext += 1
            ext_only += int(sa is None and sp is None)
        if sa is not None and sp is not None:
            both += 1
        elif sa is not None:
            only_a += 1
        elif sp is not None:
            only_p += 1

    folded: dict[str, list[str]] = {}
    for canon, olds in aliases.items():
        for old in olds:
            s_old = series.pop(old, None)
            if s_old is None:
                continue
            tags.pop(old, None)
            cur = series.get(canon)
            if cur is None:
                series[canon] = s_old
                tags[canon] = f"alias:{old}"
            else:
                series[canon], ratio = splice(cur, s_old)
                tags[canon] = f"{tags.get(canon, '')}+alias:{old}"
                if ratio != 1.0:
                    rescaled[canon] = ratio
            folded.setdefault(canon, []).append(old)

    info = {
        "archive_dir": str(archive) if archive else None,
        "panel_cache_dir": str(panel_dir) if panel_dir else None,
        "ext_dir": str(ext) if ext else None,
        "archive_files": len(a_files),
        "panel_files": len(p_files),
        "ext_files": len(e_files),
        "symbols_archive_only": only_a,
        "symbols_panel_only": only_p,
        "symbols_both": both,
        "symbols_ext": n_ext,
        "symbols_ext_only": ext_only,
        "symbols_rescaled": dict(sorted(rescaled.items())),
        "aliases_applied": folded,
        "symbol_sources": tags,
        "stamp": price_stamp(archive, panel_dir, ext),
    }
    _CACHE[key] = (series, bench, info)
    if len(_CACHE) > 4:
        _CACHE.pop(next(iter(_CACHE)))
    return _CACHE[key]


def load_panel(
    as_of: date | None = None,
    config: Any = None,
    archive: Path | str | None = None,
    panel_dir: Path | str | None = None,
    universe_csv: Path | str | None = None,
    ext: Path | str | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> PricePanel:
    """Merged, point-in-time price panel. Never raises on missing data: returns an
    empty panel with notes instead.

    ``ext`` overrides the extension directory (default: env ``LOCAL_HISTORY_EXT_PATH``,
    else ``history_ext`` beside the archive); ``aliases`` overrides the price aliases read
    from config/coverage.yaml."""
    if config is None:
        from mirofish.core.config import get_config

        config = get_config()
    a = Path(archive) if archive is not None else archive_dir(config)
    p = Path(panel_dir) if panel_dir is not None else panel_cache_dir(config)
    u = Path(universe_csv) if universe_csv is not None else universe_file(config)
    x = Path(ext) if ext is not None else ext_dir(config, a)
    al = aliases if aliases is not None else load_aliases(config)

    series, bench, info = _load_series(a, p, x, al)
    meta = read_universe(u)
    snap = read_snapshot_date(u)
    info = {
        **info, "universe_file": str(u), "universe_rows": len(meta),
        "universe_snapshot_date": snap.isoformat() if snap else None,
        "classified_by_sector": read_sector_counts(u),
    }
    panel = build_panel(series, bench, meta, as_of=as_of, sources=info)
    if not meta:
        panel.notes.append(
            "universe file (latest.csv) missing or empty: no sector or phase labels"
        )
    _record_sources(panel)
    return panel


def _record_sources(panel: PricePanel) -> None:
    """Per-symbol last bar and source counts into panel.sources / panel.notes."""
    if panel.empty:
        return
    src = panel.sources
    src["last_bar"] = {s: d.isoformat() for s, d in panel.last_bar.items()}
    stale = panel.stale_symbols()
    src["stale_symbols"] = len(stale)
    tags = src.get("symbol_sources", {})
    present = {s: tags.get(s, "") for s in panel.symbols}
    src["symbol_sources"] = present
    n_ext = sum("ext" in t for t in present.values())
    if src.get("ext_dir"):
        panel.notes.append(
            f"extension prices: {n_ext} of {len(panel.symbols)} symbols use rows from "
            f"{src['ext_dir']} ({src.get('ext_files', 0)} files)"
        )
    if src.get("symbols_rescaled"):
        panel.notes.append(
            f"older rows rescaled to the newer basis for {len(src['symbols_rescaled'])} symbol(s)"
        )
    if src.get("aliases_applied"):
        panel.notes.append(
            "renamed tickers joined: "
            + ", ".join(f"{k} <- {'+'.join(v)}" for k, v in src["aliases_applied"].items())
        )
    if stale:
        panel.notes.append(
            f"{len(stale)} symbol(s) have no bar in the last {STALE_SESSIONS} sessions "
            f"before {panel.dates[-1]}"
        )


# ---------------------------------------------------------------------------
# OHLC for one symbol (chart history)
# ---------------------------------------------------------------------------
def load_ohlc(
    symbol: str,
    as_of: date | None = None,
    n: int = 120,
    config: Any = None,
    archive: Path | str | None = None,
    panel_dir: Path | str | None = None,
    ext: Path | str | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Last ``n`` daily bars (open, high, low, close; index = date) on or before
    ``as_of``, merged with the same precedence and splice as the panel (extension, then
    archive, then panel cache, then renamed-ticker history). Empty frame if none."""
    if config is None:
        from mirofish.core.config import get_config

        config = get_config()
    a = Path(archive) if archive is not None else archive_dir(config)
    p = Path(panel_dir) if panel_dir is not None else panel_cache_dir(config)
    x = Path(ext) if ext is not None else ext_dir(config, a)
    al = aliases if aliases is not None else load_aliases(config)
    sym = norm_symbol(symbol)
    names = [sym] + list(al.get(sym, []))
    cut = pd.Timestamp(as_of) if as_of is not None else None
    maps = [_scan_dir(d) for d in (x, a, p)]      # newest source first
    ratios = read_ext_ratios(x)
    cur: pd.DataFrame | None = None
    for name in names:
        part: pd.DataFrame | None = None
        for k, files in enumerate(maps):
            path = files.get(name)
            if path is None:
                continue
            df = _read_ohlc(path)
            if df is None:
                continue
            known = ratios.get(name) if k == 1 else None   # the archive rows
            part = df if part is None else splice(part, df, known)[0]
        if part is not None:
            cur = part if cur is None else splice(cur, part)[0]
    if cur is None:
        return pd.DataFrame(columns=list(PRICE_COLS))
    if cut is not None:
        cur = cur[cur.index <= cut]
    cur = cur.tail(n).copy()
    # repair rounding so every bar is a valid candle
    hi = cur[["open", "high", "low", "close"]].max(axis=1)
    lo = cur[["open", "high", "low", "close"]].min(axis=1)
    cur["high"], cur["low"] = hi, lo
    return cur
