"""Build data/forecast/ (the pack the app reads). Needs the local price archive; the deployed app only reads the result.

    python scripts/build_forecast_pack.py                      # index, sectors, Nifty 50 and 250 liquid stocks, plus replays
    python scripts/build_forecast_pack.py --stocks 100 --no-replays
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.events import build  # noqa: E402
from mirofish.forecast import pack as fp  # noqa: E402
from mirofish.forecast.engine import ForecastEngine  # noqa: E402
from mirofish.impact import coverage  # noqa: E402

OUT = ROOT / "data" / "forecast"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stocks", type=int, default=250, help="stocks in all, Nifty 50 first then the most traded")
    ap.add_argument("--horizon", type=int, default=63)
    ap.add_argument("--no-replays", action="store_true")
    ap.add_argument("--replay-events", type=int, default=14)
    args = ap.parse_args()

    t0 = time.time()
    eng = ForecastEngine.from_disk()
    panel = eng.panel
    events = build.load_events(ROOT / "data" / "events" / "events.parquet")
    members = [(m.symbol, m.name) for m in coverage.nifty50_members()]
    subjects = fp.choose_subjects(panel, members, args.stocks)
    print(f"engine ready ({time.time() - t0:.0f}s); {len(subjects)} subjects; last session {eng.last_session.date()}", flush=True)

    rev, rsub = None, None
    if not args.no_replays:
        rev = fp.pick_replay_events(eng, max_events=args.replay_events, catalogue=ROOT / "config" / "events.yaml",
                                    extra_catalogue=("budget_2025",))
        rsub = [s for s in subjects if s.kind in ("index", "sector") or s.nifty50]
        print(f"{len(rev)} replay events x {len(rsub)} subjects", flush=True)
        for e in rev:
            print(f"   {e.event_date.date()}  as of {e.as_of.date()}  {e.title}", flush=True)

    pack = fp.build_pack(eng, subjects, args.horizon, events=events, replay_events=rev, replay_subjects=rsub, root=ROOT,
                         progress=lambda m: print("  ", m, flush=True))
    paths = fp.save_pack(pack, OUT)
    total = sum(p.stat().st_size for p in paths.values())
    print(f"\nwrote {len(paths)} files, {total / 1e6:.1f} MB -> {OUT} ({time.time() - t0:.0f}s)")
    print("subjects:", len(pack["subjects"]), "| events in window:", len(pack["events"]), "| calendar rows:", len(pack["calendar"]),
          "| replay fans:", len(pack["replay_fans"]))
    print("replay hit rates:", pack["meta"]["replay_hit_rates"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
