"""Fill price history from Financial Modeling Prep for symbols that have NO prices anywhere.

Who is missing: every classified stock in ../data/universe_cycle/latest.csv minus the
symbols that already have a price file in the archive (LOCAL_HISTORY_PATH), the extension
folder (history_ext, written by refresh_prices.py and by this script) or the panel cache.
About 1,126 stocks as of the last refresh (docs/price_refresh_report.md).

What it does: one request per symbol to FMP's stable `historical-price-eod/full`
(split-adjusted daily bars, NSE symbols carry the `.NS` suffix) and writes
``<SYMBOL>.NS.csv`` into the extension folder in the archive layout
(Date,Open,High,Low,Close,Adj Close,Volume; Adj Close = Close, same basis as the other
extension files). The archive is never touched.

Safety: needs FMP_API_KEY (environment or mirofish/.env, loaded by the project config; the
value is never printed). Resumable (symbols already written, or answered "no data", are
skipped; --retry-empty re-asks the empty ones). --max-requests caps the spend of the run
(default 300). Stops cleanly, with a message, on a plan or quota limit ("limit reached",
"upgrade", HTTP 402/429). Symbols the plan does not cover are skipped; five in a row stop
the run. Writes docs/fmp_fill_report.md.

Run (from the mirofish folder):
  python scripts/refresh_prices_fmp.py --dry-run             # plan only, no key, no network
  python scripts/refresh_prices_fmp.py --max-requests 50     # small live test
  python scripts/refresh_prices_fmp.py --max-requests 1200   # once the plan is known
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from refresh_prices import (  # noqa: E402
    COLUMNS, DEFAULT_ARCHIVE, FULL_START, ext_dir, load_universe, panel_stems, write_csv,
)

STATE_NAME = "_fmp_manifest.json"
DEFAULT_MAX_REQUESTS = 300
MAX_CONSECUTIVE_RESTRICTED = 5
MAX_CONSECUTIVE_ERRORS = 8

log = logging.getLogger("refresh_prices_fmp")


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested offline)
# ---------------------------------------------------------------------------
def csv_stems(folder: Path) -> set[str]:
    return {p.stem for p in folder.glob("*.csv")} if folder.is_dir() else set()


def plan_missing(
    universe: Sequence[tuple[str, float]],
    have: Iterable[str],
) -> list[str]:
    """Universe tickers with no price file anywhere, most liquid first."""
    covered = set(have)
    ranked = sorted(universe, key=lambda t: -t[1])
    out: list[str] = []
    seen: set[str] = set()
    for tick, _tv in ranked:
        if tick in covered or tick in seen:
            continue
        seen.add(tick)
        out.append(tick)
    return out


def rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame | None:
    """FMP rows (date, open, high, low, close, volume) -> archive layout frame."""
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["date"])
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low",
                            "close": "Close", "volume": "Volume"})
    df["Adj Close"] = df["Close"]
    df = df[df["Close"] > 0].drop_duplicates("Date", keep="last").sort_values("Date")
    if df.empty:
        return None
    return df[COLUMNS].reset_index(drop=True)


def load_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"symbols": {}}


def save_state(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# The fill loop
# ---------------------------------------------------------------------------
async def run_fill(
    provider: Any,
    symbols: Sequence[str],
    out_dir: Path,
    state: dict[str, Any],
    max_requests: int,
    start: date | None = None,
    retry_empty: bool = False,
    save: Callable[[], None] = lambda: None,
) -> dict[str, Any]:
    """Fetch and write symbols until done, the request cap, or a plan limit.

    `provider` needs `fetch_eod_rows(symbol, start, end)` and, optionally, a
    `requests_made` counter. Returns a result dict with the stop reason.
    """
    from mirofish.core.exceptions import ProviderError
    from mirofish.providers.fmp import FMPAuthError, FMPPlanLimit

    syms = state.setdefault("symbols", {})
    res: dict[str, Any] = {
        "attempted": 0, "written": 0, "empty": 0, "restricted": 0, "errors": 0,
        "skipped_done": 0, "stop_reason": "completed", "message": "",
    }
    base = getattr(provider, "requests_made", 0)
    own = 0
    consec_restricted = consec_errors = 0

    def used() -> int:
        return (getattr(provider, "requests_made", base) - base) if hasattr(provider, "requests_made") else own

    for sym in symbols:
        prev = syms.get(sym, {}).get("status")
        if prev == "ok" and (out_dir / f"{sym}.csv").is_file():
            res["skipped_done"] += 1
            continue
        if prev == "empty" and not retry_empty:
            res["skipped_done"] += 1
            continue
        if used() >= max_requests:
            res["stop_reason"] = "max_requests"
            res["message"] = f"request cap reached ({max_requests}); rerun to continue (resumable)"
            break
        res["attempted"] += 1
        own += 1
        try:
            rows = await provider.fetch_eod_rows(sym, start, None)
        except FMPPlanLimit as exc:
            if exc.scope == "quota":
                res["stop_reason"] = "plan_limit"
                res["message"] = str(exc)
                break
            syms[sym] = {"status": "restricted", "detail": str(exc)[:160]}
            res["restricted"] += 1
            consec_restricted += 1
            save()
            if consec_restricted >= MAX_CONSECUTIVE_RESTRICTED:
                res["stop_reason"] = "plan_restricted"
                res["message"] = (
                    f"{MAX_CONSECUTIVE_RESTRICTED} symbols in a row are outside the FMP plan "
                    f"(last: {exc}); stopping"
                )
                break
            continue
        except FMPAuthError as exc:
            res["stop_reason"] = "auth"
            res["message"] = str(exc)
            break
        except ProviderError as exc:
            syms[sym] = {"status": "error", "detail": str(exc)[:160]}
            res["errors"] += 1
            consec_errors += 1
            save()
            if consec_errors >= MAX_CONSECUTIVE_ERRORS:
                res["stop_reason"] = "errors"
                res["message"] = f"{MAX_CONSECUTIVE_ERRORS} consecutive errors (last: {exc}); stopping"
                break
            continue

        consec_restricted = consec_errors = 0
        frame = rows_to_frame(rows)
        if frame is None:
            syms[sym] = {"status": "empty"}
            res["empty"] += 1
        else:
            write_csv(frame, out_dir / f"{sym}.csv")
            d = pd.to_datetime(frame["Date"])
            syms[sym] = {
                "status": "ok", "rows": int(len(frame)),
                "first": d.iloc[0].strftime("%Y-%m-%d"), "last": d.iloc[-1].strftime("%Y-%m-%d"),
            }
            res["written"] += 1
        save()
    res["requests_used"] = used()
    return res


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def render_report(info: dict[str, Any]) -> str:
    L: list[str] = []
    a = L.append
    a("# FMP price fill report")
    a("")
    a(f"Generated {info['generated']} by `scripts/refresh_prices_fmp.py`. "
      f"Mode: {'dry run (no requests made)' if info['dry_run'] else 'live'}.")
    a("")
    a("## Scope")
    a("")
    a(f"- Classified stocks in latest.csv: {info['universe']}.")
    a(f"- Already have prices (archive, extension, panel cache): {info['covered']}.")
    a(f"- Missing prices, candidates for this fill: {info['missing']}.")
    a(f"- Output folder: `{info['ext']}` (same CSV layout as the archive; Adj Close = Close; "
      "split-adjusted, dividends not applied). Archive untouched.")
    a(f"- Request cap this run: {info['max_requests']}.")
    a("")
    if info["dry_run"]:
        a(f"Next {min(len(info['plan']), 40)} symbols by traded value: "
          + ", ".join(info["plan"][:40]) + (" ..." if len(info["plan"]) > 40 else ""))
        a("")
        a(f"A live run at this cap would request {min(info['max_requests'], info['to_fetch'])} "
          f"of {info['to_fetch']} remaining symbols.")
        a("")
        return "\n".join(L) + "\n"
    r = info["result"]
    a("## Result")
    a("")
    a("| Item | Count |")
    a("|---|---:|")
    a(f"| Requests used | {r.get('requests_used', 0)} |")
    a(f"| Symbols written | {r['written']} |")
    a(f"| No data at FMP | {r['empty']} |")
    a(f"| Outside plan (restricted) | {r['restricted']} |")
    a(f"| Errors (retry next run) | {r['errors']} |")
    a(f"| Already done (skipped) | {r['skipped_done']} |")
    a("")
    a(f"Stop reason: **{r['stop_reason']}**" + (f" - {r['message']}" if r["message"] else "."))
    a("")
    a("## Progress overall (all runs)")
    a("")
    st = info["status_counts"]
    a(f"ok {st.get('ok', 0)}, empty {st.get('empty', 0)}, restricted {st.get('restricted', 0)}, "
      f"error {st.get('error', 0)}; still to fetch {info['remaining']}.")
    a("")
    for label, key in (("No data at FMP", "empty"), ("Outside plan", "restricted"), ("Errors", "error")):
        names = sorted(s for s, v in info["state"].items() if v.get("status") == key)
        if names:
            a(f"{label} ({len(names)}): " + ", ".join(names[:80]) + (" ..." if len(names) > 80 else ""))
            a("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default=os.environ.get("LOCAL_HISTORY_PATH") or str(DEFAULT_ARCHIVE))
    ap.add_argument("--ext", default=None, help="output dir (env LOCAL_HISTORY_EXT_PATH)")
    ap.add_argument("--dry-run", action="store_true", help="plan only: no key needed, no requests")
    ap.add_argument("--max-requests", type=int, default=DEFAULT_MAX_REQUESTS)
    ap.add_argument("--limit", type=int, default=0, help="only the first N missing symbols")
    ap.add_argument("--rpm", type=int, default=0, help="requests per minute (default: settings)")
    ap.add_argument("--start", default=FULL_START, help="first date to request")
    ap.add_argument("--retry-empty", action="store_true", help="re-ask symbols FMP had no data for")
    ap.add_argument("--report", default=str(ROOT / "docs" / "fmp_fill_report.md"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    archive = Path(args.archive)
    out_dir = ext_dir(args.ext)
    if out_dir.resolve() == archive.resolve():
        print("refusing to write into the archive directory", file=sys.stderr)
        return 2
    cycle = Path(os.environ.get("MARKET_CYCLE_DATA_DIR") or ROOT.parent / "data" / "universe_cycle") / "latest.csv"
    panel = Path(os.environ.get("MIROFISH_PANEL_CACHE") or ROOT.parent / "data" / "panel_cache" / "prices")

    universe = load_universe(cycle)
    if not universe:
        print(f"no universe rows found in {cycle}", file=sys.stderr)
        return 2
    have = csv_stems(archive) | csv_stems(out_dir) | panel_stems(panel)
    missing = plan_missing(universe, have)
    state_path = out_dir / STATE_NAME
    state = load_state(state_path)
    st_syms = state.setdefault("symbols", {})
    # `have` already excludes written symbols; also skip answered-empty ones unless retrying.
    plan = [s for s in missing
            if args.retry_empty or st_syms.get(s, {}).get("status") != "empty"]
    if args.limit:
        plan = plan[: args.limit]

    info: dict[str, Any] = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "dry_run": args.dry_run,
        "universe": len({t for t, _ in universe}), "covered": len({t for t, _ in universe} & have),
        "missing": len(missing), "to_fetch": len(plan), "plan": plan, "ext": str(out_dir),
        "max_requests": args.max_requests,
    }
    print(f"universe {info['universe']}, with prices {info['covered']}, missing {info['missing']}, "
          f"to fetch now {info['to_fetch']} (cap {args.max_requests} requests)")

    report = Path(args.report)
    if args.dry_run:
        print("dry run: first symbols " + ", ".join(plan[:15]) + (" ..." if len(plan) > 15 else ""))
        existing = report.read_text(encoding="utf-8") if report.is_file() else ""
        if "Mode: live" not in existing:      # never overwrite a real run's report
            report.write_text(render_report(info), encoding="utf-8")
        return 0

    from mirofish.providers.fmp import FMPProvider
    from mirofish.providers.base import RateLimiter

    provider = FMPProvider()
    if not provider.api_key:
        print("FMP_API_KEY is not set. Add it to mirofish/.env (FMP_API_KEY=<your key>) and rerun.",
              file=sys.stderr)
        return 2
    if args.rpm:
        provider.limiter = RateLimiter(args.rpm)
    out_dir.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        save_state(state_path, state)

    start = datetime.strptime(args.start, "%Y-%m-%d").date()
    result = asyncio.run(run_fill(provider, plan, out_dir, state, args.max_requests, start,
                                  args.retry_empty, save))
    save()
    counts: dict[str, int] = {}
    for v in st_syms.values():
        counts[v.get("status", "?")] = counts.get(v.get("status", "?"), 0) + 1
    done_ok = csv_stems(out_dir)
    info.update({
        "result": result, "status_counts": counts, "state": st_syms,
        "remaining": len([s for s in missing if s not in done_ok
                          and st_syms.get(s, {}).get("status") not in ("empty", "restricted")]),
    })
    report.write_text(render_report(info), encoding="utf-8")
    print(f"stop: {result['stop_reason']}" + (f" - {result['message']}" if result["message"] else ""))
    print(f"written {result['written']}, empty {result['empty']}, restricted {result['restricted']}, "
          f"errors {result['errors']}; report {report}")
    return 0 if result["stop_reason"] in ("completed", "max_requests") else 3


if __name__ == "__main__":
    sys.exit(main())
