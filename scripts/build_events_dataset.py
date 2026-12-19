"""Build data/events/events.parquet (+ CSV and an audit JSON) from the FMP economic calendar and the upcoming list.

    python scripts/build_events_dataset.py                 # 2018-01-01 to 150 days ahead; closed quarters come from the raw cache
    python scripts/build_events_dataset.py --refresh       # ignore the raw cache (about 37 requests)
    python scripts/build_events_dataset.py --offline       # rebuild from the raw cache only, no requests

Needs FMP_API_KEY in mirofish/.env (never printed). Stops cleanly at a plan limit and keeps what it has.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.events import build, fmp_fetch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--ahead-days", type=int, default=150)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--countries", default="US,IN")
    args = ap.parse_args()

    start, end = date.fromisoformat(args.start), date.today() + timedelta(days=args.ahead_days)
    raw_dir = ROOT / "data" / "events" / "raw"
    if args.offline:
        rows, rep_note = [], "offline: raw cache only"
        for p in sorted(raw_dir.glob("fmp_calendar_*.json")):
            rows.extend(json.loads(p.read_text(encoding="utf-8")))
        fetched = None
    else:
        rep = fmp_fetch.fetch_calendar(start, end, raw_dir, refresh=args.refresh)
        rows = rep.rows
        rep_note = f"{rep.requests} request(s), {rep.from_cache} cached chunk(s)"
        if rep.missing:
            print("missing chunks:", "; ".join(rep.missing))
        if rep.stopped:
            print("stopped early:", rep.stopped)
        fetched = None
    print(f"calendar rows: {len(rows):,} ({rep_note})")

    sessions = build.nse_sessions()
    print("NSE sessions:", f"{len(sessions):,} (to {sessions.max().date()})" if sessions is not None else "not found, weekday approximation")
    manual = build.load_manual(ROOT / "config" / "events_upcoming_manual.csv")
    df, audit = build.build_dataset(rows, manual, sessions, tuple(c.strip() for c in args.countries.split(",")), fetched)
    paths = build.save_dataset(df, audit, ROOT / "data" / "events")
    print(f"wrote {len(df):,} rows -> {paths['parquet']}")
    print(json.dumps({k: audit[k] for k in ("rows", "star3_rows", "date_from", "date_to", "star3_past_with_actual_pct",
                                            "star3_released_with_forecast_pct", "other_family_share_star3_pct")}, indent=1))
    m = audit.get("manual") or {}
    if m:
        print(f"upcoming list: {m['matched']} matched in FMP, {m['added']} added; forecast agree {m['forecast_agree']}/{m['forecast_compared']}, "
              f"previous agree {m['previous_agree']}/{m['previous_compared']}")
        for u in m["unmatched"]:
            print("  not in FMP:", u)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
