"""Build the price EXTENSION directory (history_ext) from public Yahoo data.

Why: the stock archive (LOCAL_HISTORY_PATH) ends 2024-02-23 and the panel cache covers
only a few Nifty 50 names after that, so events after 2024-02 have no stock prices.
This script fetches daily bars with yfinance (public, keyless) and writes one CSV per
symbol, named and shaped like the archive files (``TCS.NS.csv``; columns
Date,Open,High,Low,Close,Adj Close,Volume). The archive itself is never touched.

Symbols
  1. every Nifty 50 symbol in config/coverage.yaml (full history when the symbol has no
     archive file of its own, e.g. JIOFIN, ETERNAL, TMPV; otherwise from 2024-02-01)
  2. every stock in the archive, from 2024-02-01 to today (plus ^NSEI as ``_NSEI``)
  3. with --universe: stocks in the Market Cycle snapshot's top N by traded value that
     are in neither the archive, the panel cache nor the lists above (full history)

Splice check: for every symbol with an archive file, daily Close returns on the overlap
window (2024-02-01..2024-02-23) are compared; any day differing by more than 0.5% is
flagged. The level ratio (extension / archive Close) is also recorded: a ratio far from 1
means a split or bonus happened after the archive was cut, so the two files sit on
different bases and the older archive rows must be rescaled by that ratio.

Outputs
  <ext dir>/<SYMBOL>.NS.csv, <ext dir>/_NSEI.csv, <ext dir>/_manifest.json
  docs/price_refresh_report.md

Run (from the mirofish folder):
  python scripts/refresh_prices.py                 # everything incl. top-800 extras
  python scripts/refresh_prices.py --no-universe   # skip the optional third group
  python scripts/refresh_prices.py --resume        # keep files already written
  python scripts/refresh_prices.py --limit 20      # smoke test
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
DEFAULT_ARCHIVE = Path.home() / "mirofish_data" / "history"
DEFAULT_EXT = Path.home() / "mirofish_data" / "history_ext"
ENV_EXT = "LOCAL_HISTORY_EXT_PATH"
OVERLAP_START = "2024-02-01"
OVERLAP_END = "2024-02-23"
RET_TOL = 0.005          # 0.5% daily-return disagreement
BASIS_TOL = 0.005        # level ratio further than this from 1 = different basis
FULL_START = "1990-01-01"
BENCH_YAHOO, BENCH_STEM = "^NSEI", "_NSEI"

log = logging.getLogger("refresh_prices")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested offline)
# ---------------------------------------------------------------------------
def chunked(items: Sequence[Any], size: int) -> list[list[Any]]:
    """Split into consecutive batches of at most `size` (size >= 1)."""
    if size < 1:
        raise ValueError("batch size must be >= 1")
    items = list(items)
    return [items[i:i + size] for i in range(0, len(items), size)]


def stem_to_yahoo(stem: str) -> str:
    """Archive file stem -> Yahoo ticker. ``_NSEI`` is the index, everything else is
    used as is."""
    return BENCH_YAHOO if stem == BENCH_STEM else stem


def yahoo_to_stem(ticker: str) -> str:
    return BENCH_STEM if ticker == BENCH_YAHOO else ticker


def normalise_frame(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Bring a raw Yahoo frame to the archive layout.

    Date becomes a tz-naive calendar date, columns are exactly COLUMNS, rows without a
    positive Close are dropped, duplicate dates keep the last, sorted ascending.
    ``Adj Close`` falls back to Close when absent. Returns None when nothing usable.
    """
    if df is None or len(df) == 0:
        return None
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    lower = {str(c).strip().lower(): c for c in df.columns}
    if "date" in lower:
        idx = pd.to_datetime(df[lower["date"]], errors="coerce")
    else:
        idx = pd.to_datetime(df.index, errors="coerce")
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()

    out = pd.DataFrame(index=idx)
    for col in COLUMNS[1:]:
        key = col.lower()
        if key in lower:
            out[col] = pd.to_numeric(df[lower[key]], errors="coerce").to_numpy()
        elif col == "Adj Close" and "close" in lower:
            out[col] = pd.to_numeric(df[lower["close"]], errors="coerce").to_numpy()
        else:
            out[col] = np.nan
    out = out[~out.index.isna()]
    out = out[np.isfinite(out["Close"].to_numpy()) & (out["Close"].to_numpy() > 0)]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if out.empty:
        return None
    out["Volume"] = out["Volume"].fillna(0)
    out.index.name = "Date"
    return out.reset_index()[COLUMNS]


def extract_symbol(batch: pd.DataFrame | None, ticker: str, n_requested: int) -> pd.DataFrame | None:
    """Pull one ticker out of a `yf.download` result (multi-level or flat) and normalise."""
    if batch is None or len(batch) == 0:
        return None
    if isinstance(batch.columns, pd.MultiIndex):
        for level in range(batch.columns.nlevels):
            if ticker in set(batch.columns.get_level_values(level)):
                try:
                    return normalise_frame(batch.xs(ticker, axis=1, level=level))
                except KeyError:
                    return None
        return None
    return normalise_frame(batch) if n_requested == 1 else None


def _closes(frame: pd.DataFrame | None) -> pd.Series:
    if frame is None or len(frame) == 0:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    cols = {str(c).strip().lower(): c for c in frame.columns}
    d = pd.to_datetime(frame[cols["date"]] if "date" in cols else frame.index, errors="coerce")
    s = pd.Series(pd.to_numeric(frame[cols["close"]], errors="coerce").to_numpy(dtype=float),
                  index=pd.DatetimeIndex(d).normalize())
    s = s[~s.index.isna() & np.isfinite(s.to_numpy()) & (s.to_numpy() > 0)]
    return s[~s.index.duplicated(keep="last")].sort_index()


def overlap_check(
    archive: pd.DataFrame | None,
    ext: pd.DataFrame | None,
    start: str = OVERLAP_START,
    end: str = OVERLAP_END,
    ret_tol: float = RET_TOL,
    basis_tol: float = BASIS_TOL,
) -> dict[str, Any]:
    """Compare Close on the overlap window between the archive and the extension.

    Daily returns are formed on the dates BOTH files have inside [start, end]; levels may
    sit on different adjustment bases, returns must agree. Returns a dict:
      status          'ok' | 'mismatch' | 'no_overlap'
      n_common        common dates in the window
      n_returns       returns compared (n_common - 1)
      max_abs_diff    largest |ret_archive - ret_ext| (None when no returns)
      bad_dates       ISO dates where the difference exceeds ret_tol
      level_ratio     median(ext Close / archive Close) on common dates (None if none)
      basis_shift     True when level_ratio differs from 1 by more than basis_tol
    """
    a, e = _closes(archive), _closes(ext)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    a = a[(a.index >= lo) & (a.index <= hi)]
    e = e[(e.index >= lo) & (e.index <= hi)]
    common = a.index.intersection(e.index)
    res: dict[str, Any] = {
        "status": "no_overlap", "n_common": int(len(common)), "n_returns": 0,
        "max_abs_diff": None, "bad_dates": [], "level_ratio": None, "basis_shift": False,
    }
    if len(common) < 1:
        return res
    ratio = float(np.median((e.loc[common] / a.loc[common]).to_numpy()))
    res["level_ratio"] = ratio
    res["basis_shift"] = bool(abs(ratio - 1.0) > basis_tol)
    if len(common) < 2:
        return res
    ra = a.loc[common].pct_change().iloc[1:]
    re_ = e.loc[common].pct_change().iloc[1:]
    diff = (ra - re_).abs()
    res["n_returns"] = int(len(diff))
    res["max_abs_diff"] = float(diff.max())
    res["bad_dates"] = [d.strftime("%Y-%m-%d") for d in diff.index[diff > ret_tol]]
    res["status"] = "mismatch" if res["bad_dates"] else "ok"
    return res


def last_date_buckets(last_dates: dict[str, str], today: date, stale_days: int = 10) -> dict[str, Any]:
    """Summarise per-symbol last dates: counts per date, current vs stale lists."""
    counts: dict[str, int] = {}
    stale: list[tuple[str, str]] = []
    for sym, d in last_dates.items():
        counts[d] = counts.get(d, 0) + 1
        if (today - datetime.strptime(d, "%Y-%m-%d").date()).days > stale_days:
            stale.append((sym, d))
    return {"counts": dict(sorted(counts.items(), reverse=True)), "stale": sorted(stale, key=lambda t: t[1])}


def plan_symbols(
    nifty: Sequence[dict],
    archive_stems: Iterable[str],
    universe_rows: Sequence[tuple[str, float]] = (),
    covered_extra: Iterable[str] = (),
    top_n: int = 800,
) -> dict[str, list[str]]:
    """Decide what to fetch, as Yahoo tickers.

    recent : archive stocks (and Nifty 50 names that have their own archive file), from
             OVERLAP_START (the index is added here as ``^NSEI``)
    full   : Nifty 50 names with no archive file under their own symbol (new or renamed)
             and, from `universe_rows` ((ticker, traded value)), top-`top_n` names covered
             by neither archive, `covered_extra` nor the Nifty list
    """
    arch = {s for s in archive_stems}
    recent: list[str] = []
    full: list[str] = []
    seen: set[str] = set()
    for stem in sorted(arch):
        recent.append(stem_to_yahoo(stem))
        seen.add(stem)
    for e in nifty:
        sym = e["symbol"]
        if sym in seen:
            continue
        full.append(sym)
        seen.add(sym)
    covered = seen | set(covered_extra)
    ranked = sorted(universe_rows, key=lambda t: -t[1])[:top_n]
    for tick, _tv in ranked:
        if tick not in covered:
            full.append(tick)
            covered.add(tick)
    return {"recent": recent, "full": full}


# ---------------------------------------------------------------------------
# Fetching (network)
# ---------------------------------------------------------------------------
def _download(tickers: list[str], start: str, end: str | None) -> pd.DataFrame | None:
    import yfinance as yf

    return yf.download(
        tickers, start=start, end=end, auto_adjust=False, progress=False,
        group_by="ticker", threads=False, actions=False, timeout=30,
    )


def fetch_batch(
    tickers: list[str],
    start: str,
    end: str | None,
    retries: int = 3,
    backoff: float = 4.0,
    downloader: Callable[[list[str], str, str | None], pd.DataFrame | None] = _download,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Download one batch with retries and exponential back-off.

    Returns (frames by ticker, failures by ticker with a short reason). A ticker missing
    from a good batch response is retried on its own once before being logged as failed.
    """
    frames: dict[str, pd.DataFrame] = {}
    reason: dict[str, str] = {}
    pending = list(tickers)
    for attempt in range(retries):
        try:
            raw = downloader(pending, start, end)
        except Exception as exc:  # noqa: BLE001 - network / rate limit: back off and retry
            reason = {t: f"{type(exc).__name__}: {str(exc)[:80]}" for t in pending}
            wait = backoff * (2 ** attempt) * (3 if "RateLimit" in type(exc).__name__ else 1)
            log.warning("batch of %d failed (%s); retry in %.0fs", len(pending), exc, wait)
            sleep(wait)
            continue
        for t in list(pending):
            f = extract_symbol(raw, t, len(pending))
            if f is not None:
                frames[t] = f
                pending.remove(t)
        break
    # Missing from a good response: one individual try each (not for outright failures).
    if pending and len(tickers) > 1 and not reason:
        for t in list(pending):
            sleep(1.0)
            try:
                f = extract_symbol(downloader([t], start, end), t, 1)
            except Exception as exc:  # noqa: BLE001
                reason[t] = f"{type(exc).__name__}: {str(exc)[:80]}"
                continue
            if f is not None:
                frames[t] = f
                pending.remove(t)
    failures = {t: reason.get(t, "no data returned") for t in pending}
    return frames, failures


# ---------------------------------------------------------------------------
# Paths, IO
# ---------------------------------------------------------------------------
def ext_dir(arg: str | None) -> Path:
    return Path(arg or os.environ.get(ENV_EXT) or DEFAULT_EXT)


def read_archive_frame(archive: Path, stem: str) -> pd.DataFrame | None:
    p = archive / f"{stem}.csv"
    if not p.is_file():
        return None
    try:
        return pd.read_csv(p)
    except Exception:  # noqa: BLE001
        return None


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".csv.tmp")
    out = frame.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_universe(csv_path: Path) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    if not csv_path.is_file():
        return rows
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            t = (r.get("ticker") or "").strip()
            try:
                tv = float(r.get("avg_traded_value_cr") or "nan")
            except ValueError:
                continue
            if t and np.isfinite(tv):
                rows.append((t, tv))
    return rows


def panel_stems(panel: Path) -> set[str]:
    if not panel.is_dir():
        return set()
    return {p.stem for p in panel.iterdir() if p.suffix.lower() in {".parquet", ".pq", ".csv"}}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def render_report(info: dict[str, Any]) -> str:
    L: list[str] = []
    a = L.append
    a("# Price refresh report")
    a("")
    a(f"Generated {info['generated']} by `scripts/refresh_prices.py` (yfinance, public Yahoo "
      "data, no key). The original archive is untouched.")
    a("")
    a("## Folder layout and splice rule")
    a("")
    a(f"- Archive (unchanged): `{info['archive']}`, `<SYMBOL>.NS.csv` plus `_NSEI.parquet`, "
      "ends 2024-02-23.")
    a(f"- Extension (new): `{info['ext']}` (env hint `LOCAL_HISTORY_EXT_PATH`), same file "
      "naming and columns (`Date,Open,High,Low,Close,Adj Close,Volume`), one CSV per symbol, "
      "plus `_NSEI.csv` (Nifty 50 index, the session calendar) and `_manifest.json` "
      "(per-symbol first/last date, rows, overlap result).")
    a("- `Close` is Yahoo's raw close (split-adjusted, dividends not applied), the same "
      "basis as the archive `Close` column.")
    a("- **Rule: extension rows replace archive rows on overlapping dates.** Merge by "
      "(symbol, date), extension first, archive fills earlier dates.")
    a("- Where the overlap check shows a basis shift (level ratio not 1, see below), the "
      "archive rows must be multiplied by `level_ratio` from `_manifest.json` before "
      "merging, otherwise the splice has a level jump. Returns agree either way.")
    a("- Symbols with no archive file under their own name (JIOFIN, ETERNAL, TMPV, "
      "extras) hold full history in the extension; the old-name archive files "
      "(ZOMATO, TATAMOTORS) are separate series and are not merged here.")
    a("")
    a("## Counts")
    a("")
    a("| Group | Requested | Written | Failed |")
    a("|---|---:|---:|---:|")
    for g in info["groups"]:
        a(f"| {g['name']} | {g['requested']} | {g['written']} | {g['failed']} |")
    a(f"| **Total** | {info['requested']} | {info['written']} | {info['failed']} |")
    a("")
    a(f"Optional third group (top {info['top_n']} by traded value not otherwise covered): "
      f"{'done' if info['universe_done'] else 'not run'}"
      + (f", {info['universe_requested']} symbols requested." if info["universe_done"] else "."))
    a("")
    a("## Last date available")
    a("")
    a("| Last date | Symbols |")
    a("|---|---:|")
    for d, n in list(info["last"]["counts"].items())[:12]:
        a(f"| {d} | {n} |")
    stale = info["last"]["stale"]
    a("")
    a(f"Stale symbols (last bar more than 10 days before the run, likely delisted, merged or "
      f"suspended): {len(stale)}.")
    if stale:
        a("")
        a(", ".join(f"{s} ({d})" for s, d in stale[:60]) + (" ..." if len(stale) > 60 else ""))
    a("")
    a("## Nifty 50")
    a("")
    a("| Symbol | Archive history | Archive last | Extension history | Ext first | Ext last |")
    a("|---|---|---|---|---|---|")
    for r in info["nifty"]:
        a(f"| {r['symbol']} | {r['archive']} | {r['archive_last']} | "
          f"{'yes' if r['ext_last'] != '-' else 'no'} | {r['ext_first']} | {r['ext_last']} |")
    a("")
    a(f"Nifty 50 with extension history: {info['nifty_ext']}/50. With any history "
      f"(archive, alias or extension): {info['nifty_any']}/50.")
    a("")
    a(f"## Splice check ({OVERLAP_START} to {OVERLAP_END})")
    a("")
    oc = info["overlap"]
    a(f"Symbols checked: {oc['checked']} (archive and extension both have bars in the "
      f"window). No overlap: {oc['no_overlap']}. Return agreement: {oc['ok']} ok, "
      f"{len(oc['mismatch'])} flagged (a daily return differing by more than "
      f"{RET_TOL:.1%}). Basis shift (level ratio off 1 by more than {BASIS_TOL:.1%}, "
      f"a split or bonus after the archive was cut): {len(oc['basis'])}.")
    a("")
    if oc["mismatch"]:
        a("### Return mismatches (corporate-action or data differences)")
        a("")
        a("| Symbol | Max abs diff | Bad dates | Level ratio |")
        a("|---|---:|---|---:|")
        for m in oc["mismatch"]:
            a(f"| {m['symbol']} | {m['max_abs_diff']:.2%} | {', '.join(m['bad_dates'][:4])} | "
              f"{m['level_ratio']:.4f} |")
        a("")
    if oc["basis"]:
        a("### Basis shifts (rescale archive by the ratio before merging)")
        a("")
        a("| Symbol | Level ratio (ext / archive) |")
        a("|---|---:|")
        for m in oc["basis"][:80]:
            a(f"| {m['symbol']} | {m['level_ratio']:.4f} |")
        if len(oc["basis"]) > 80:
            a(f"| ... | {len(oc['basis']) - 80} more in `_manifest.json` |")
        a("")
    a("## Failures and what remains uncovered")
    a("")
    fails = info["failures"]
    a(f"Failed symbols: {len(fails)}. These returned no data (typically delisted, merged or "
      "renamed) or kept erroring after retries.")
    if fails:
        a("")
        a(", ".join(f"{s}" for s in sorted(fails)[:120]) + (" ..." if len(fails) > 120 else ""))
    a("")
    a("Still without prices after this refresh:")
    a("")
    for line in info["uncovered"]:
        a(f"- {line}")
    a("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def load_delisted(path: Path) -> dict[str, str]:
    """Archive symbols Yahoo no longer has (config/delisted_symbols.yaml): stem -> note. Missing file means none."""
    import yaml

    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(k): str(v) for k, v in (data.get("symbols") or {}).items()}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default=os.environ.get("LOCAL_HISTORY_PATH") or str(DEFAULT_ARCHIVE))
    ap.add_argument("--ext", default=None, help=f"output dir (env {ENV_EXT}; default {DEFAULT_EXT})")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--pause", type=float, default=1.5, help="seconds between batches")
    ap.add_argument("--no-universe", action="store_true", help="skip the optional top-N group")
    ap.add_argument("--top-n", type=int, default=800)
    ap.add_argument("--resume", action="store_true", help="keep symbols already written")
    ap.add_argument("--limit", type=int, default=0, help="cap symbols per group (smoke test)")
    ap.add_argument("--report", default=str(ROOT / "docs" / "price_refresh_report.md"))
    ap.add_argument("--recheck-delisted", action="store_true",
                    help="also ask Yahoo for the symbols in config/delisted_symbols.yaml, to see if any came back")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)      # its per-symbol "possibly delisted" lines; our own summary reports failures

    import yaml

    archive = Path(args.archive)
    out_dir = ext_dir(args.ext)
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.resolve() == archive.resolve():
        raise SystemExit("refusing to write into the archive directory")
    today = date.today()

    cfg = yaml.safe_load((ROOT / "config" / "coverage.yaml").read_text(encoding="utf-8"))
    nifty = cfg["nifty50"]["constituents"]
    archive_stems = sorted({p.stem for p in archive.glob("*.csv")}) if archive.is_dir() else []
    archive_stems += ["_NSEI"] if (archive / "_NSEI.parquet").is_file() else []
    cycle = Path(os.environ.get("MARKET_CYCLE_DATA_DIR") or ROOT.parent / "data" / "universe_cycle") / "latest.csv"
    panel = Path(os.environ.get("MIROFISH_PANEL_CACHE") or ROOT.parent / "data" / "panel_cache" / "prices")
    universe = [] if args.no_universe else load_universe(cycle)
    plan = plan_symbols(nifty, archive_stems, universe, panel_stems(panel), args.top_n)
    # Nifty 50 names that do have an archive file are already in "recent"; the rest in "full".
    n_universe = len(plan["full"]) - sum(1 for e in nifty if e["symbol"] in plan["full"])
    delisted = load_delisted(ROOT / "config" / "delisted_symbols.yaml")
    skipped = [] if args.recheck_delisted else [t for t in plan["recent"] if yahoo_to_stem(t) in delisted]
    groups = {"recent": [t for t in plan["recent"] if t not in set(skipped)], "full": plan["full"]}
    if skipped:
        log.info("skipping %d archive symbols Yahoo no longer has (config/delisted_symbols.yaml; --recheck-delisted to try them)", len(skipped))
    if args.limit:
        groups = {k: v[: args.limit] for k, v in groups.items()}

    nifty_syms = {e["symbol"] for e in nifty}
    log.info("plan: %d recent (from %s), %d full-history (%d Nifty 50 new/renamed, %d extras)",
             len(groups["recent"]), OVERLAP_START, len(groups["full"]),
             sum(1 for s in groups["full"] if s in nifty_syms), n_universe)

    manifest: dict[str, dict[str, Any]] = {}
    failures: dict[str, str] = {}
    gstats: list[dict[str, Any]] = []
    t_start = time.time()

    for gname, label, start in (
        ("full", "Full history (new/renamed Nifty 50 and extras)", FULL_START),
        ("recent", f"Archive stocks from {OVERLAP_START}", OVERLAP_START),
    ):
        tickers = groups[gname]
        written = failed = 0
        for bi, batch in enumerate(chunked(tickers, args.batch)):
            todo = []
            for t in batch:
                stem = yahoo_to_stem(t)
                f = out_dir / f"{stem}.csv"
                if args.resume and f.is_file():
                    fr = pd.read_csv(f)
                    manifest[stem] = {"first": str(fr["Date"].iloc[0]), "last": str(fr["Date"].iloc[-1]),
                                      "rows": int(len(fr)), "group": gname}
                    written += 1
                else:
                    todo.append(t)
            if todo:
                frames, bad = fetch_batch(todo, start, None)
                for t, fr in frames.items():
                    stem = yahoo_to_stem(t)
                    write_csv(fr, out_dir / f"{stem}.csv")
                    d = pd.to_datetime(fr["Date"])
                    manifest[stem] = {"first": d.iloc[0].strftime("%Y-%m-%d"),
                                      "last": d.iloc[-1].strftime("%Y-%m-%d"),
                                      "rows": int(len(fr)), "group": gname}
                    written += 1
                for t, why in bad.items():
                    failures[yahoo_to_stem(t)] = why
                    failed += 1
                time.sleep(args.pause)
            if (bi + 1) % 5 == 0 or bi == 0:
                log.info("%s: batch %d/%d, written %d, failed %d (%.0fs)", gname, bi + 1,
                         len(chunked(tickers, args.batch)), written, failed, time.time() - t_start)
        gstats.append({"name": label, "requested": len(tickers), "written": written, "failed": failed})

    # ---- splice check -----------------------------------------------------------
    overlap_rows: list[dict[str, Any]] = []
    no_overlap = ok = 0
    alias_of = {e["symbol"]: (e.get("price_aliases") or [None])[0] for e in nifty}
    for stem, m in sorted(manifest.items()):
        a_stem = stem
        a_frame = read_archive_frame(archive, a_stem)
        if a_frame is None and alias_of.get(stem):
            a_frame = read_archive_frame(archive, alias_of[stem])   # renamed: info only
            if a_frame is not None:
                m["overlap_vs_alias"] = alias_of[stem]
        if a_frame is None:
            continue
        e_frame = pd.read_csv(out_dir / f"{stem}.csv")
        res = overlap_check(a_frame, e_frame)
        m["overlap"] = {k: res[k] for k in ("status", "n_common", "max_abs_diff", "level_ratio", "basis_shift")}
        if res["status"] == "no_overlap":
            no_overlap += 1
        elif res["status"] == "ok":
            ok += 1
        overlap_rows.append({"symbol": stem, **res})
    mismatch = sorted((r for r in overlap_rows if r["status"] == "mismatch"),
                      key=lambda r: -(r["max_abs_diff"] or 0))
    basis = sorted((r for r in overlap_rows if r["basis_shift"]), key=lambda r: r["symbol"])
    checked = len(overlap_rows) - no_overlap

    (out_dir / "_manifest.json").write_text(
        json.dumps({"generated": datetime.now().isoformat(timespec="seconds"),
                    "overlap_window": [OVERLAP_START, OVERLAP_END],
                    "rule": "extension rows replace archive rows on overlapping dates",
                    "symbols": manifest, "failures": failures}, indent=1), encoding="utf-8")

    # ---- Nifty 50 table ---------------------------------------------------------
    def last_of(frame: pd.DataFrame | None) -> str:
        return "-" if frame is None else str(frame["Date"].iloc[-1])[:10]

    nrows = []
    n_ext = n_any = 0
    for e in nifty:
        s = e["symbol"]
        own = read_archive_frame(archive, s)
        alias = next((x for x in (e.get("price_aliases") or []) if read_archive_frame(archive, x) is not None), None)
        a_text = "yes" if own is not None else (f"alias {alias}" if alias else "no")
        a_last = last_of(own if own is not None else (read_archive_frame(archive, alias) if alias else None))
        m = manifest.get(s)
        n_ext += bool(m)
        n_any += bool(m or own is not None or alias)
        nrows.append({"symbol": s, "archive": a_text, "archive_last": a_last,
                      "ext_first": m["first"] if m else "-", "ext_last": m["last"] if m else "-"})

    # ---- uncovered --------------------------------------------------------------
    arch_set = {s for s in archive_stems}
    panel_set = panel_stems(panel)
    unc: list[str] = []
    no_ext_arch = sorted(s for s in arch_set if s not in manifest and s != "_NSEI")
    if no_ext_arch:
        unc.append(f"{len(no_ext_arch)} archive stocks got no extension data (history ends "
                   f"2024-02-23 unless the panel cache has them): "
                   f"{', '.join(no_ext_arch[:40])}{' ...' if len(no_ext_arch) > 40 else ''}.")
    nifty_missing = [e["symbol"] for e in nifty if e["symbol"] not in manifest]
    unc.append(f"Nifty 50 without extension data: {', '.join(nifty_missing) or 'none'}.")
    if universe:
        uni_syms = {t for t, _ in universe}
        have = set(manifest) | arch_set | panel_set
        uni_missing = sorted(t for t in uni_syms if t not in have)
        unc.append(f"{len(uni_missing)} of {len(uni_syms)} classified stocks in latest.csv still have "
                   f"no price file anywhere (archive, panel cache or extension); those outside the "
                   f"top {args.top_n} by traded value were not requested.")
    else:
        unc.append("Classified stocks in latest.csv outside the archive and panel cache were not "
                   "requested (optional group skipped).")
    unc.append("Delisted and merged names are absent from Yahoo as well: survivorship bias remains.")

    info = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "archive": str(archive), "ext": str(out_dir),
        "groups": gstats, "requested": sum(g["requested"] for g in gstats),
        "written": sum(g["written"] for g in gstats), "failed": sum(g["failed"] for g in gstats),
        "top_n": args.top_n, "universe_done": bool(universe), "universe_requested": n_universe,
        "last": last_date_buckets({s: m["last"] for s, m in manifest.items()}, today),
        "nifty": nrows, "nifty_ext": n_ext, "nifty_any": n_any,
        "overlap": {"checked": checked, "no_overlap": no_overlap, "ok": ok,
                    "mismatch": mismatch, "basis": basis},
        "failures": failures, "uncovered": unc,
    }
    if args.recheck_delisted:
        back = sorted(s_ for s_ in delisted if s_ in manifest)
        log.info("recheck: %d of %d listed symbols returned data again%s", len(back), len(delisted), (": " + ", ".join(back)) if back else "")
    if failures:
        new = sorted(s_ for s_ in failures if s_ not in delisted)
        log.info("failed: %s%s", ", ".join(sorted(failures)),
                 f" ({len(new)} not on the delisted list; add them to config/delisted_symbols.yaml if they stay missing)" if new else "")
    Path(args.report).write_text(render_report(info), encoding="utf-8")
    log.info("done: written %d, failed %d, mismatches %d, basis shifts %d; report %s",
             info["written"], info["failed"], len(mismatch), len(basis), args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
