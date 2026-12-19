"""Print scenario fans for the index, a sector and a few stocks as of the last price session.

    python scripts/forecast_demo.py                       # Nifty, Financial Services, HDFCBANK, RELIANCE
    python scripts/forecast_demo.py --stock TCS --sector Technology --horizon 63
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.forecast.engine import ForecastEngine  # noqa: E402


def show(fan) -> None:
    pct = lambda x: f"{x * 100:+.1f}%"  # noqa: E731
    r = fan.result
    print(f"\n{fan.kind.upper()} {fan.key}  as of {fan.as_of.date()}  last close {r.last_close:,.1f}   "
          + (f"beta {r.meta['beta']:.2f}  own (non-market) daily vol today {r.sigma[0] * 100:.2f}%" if "beta" in r.meta
             else f"daily vol today {r.sigma[0] * 100:.2f}%"))
    for h, row in fan.summary().iterrows():
        line = f"  {h:>2} sessions: p05 {pct(row.p05)}  p25 {pct(row.p25)}  median {pct(row.p50)}  p75 {pct(row.p75)}  p95 {pct(row.p95)}   up {row.prob_up * 100:.0f}%"
        if "rel_p50" in row:
            line += f"   vs Nifty p25..p75 {pct(row.rel_p25)}..{pct(row.rel_p75)}"
        print(line)
    for n in fan.notes:
        print("  note:", n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stock", action="append", default=None)
    ap.add_argument("--sector", action="append", default=None)
    ap.add_argument("--horizon", type=int, default=63)
    args = ap.parse_args()
    t0 = time.time()
    eng = ForecastEngine.from_disk()
    print(f"engine ready in {time.time() - t0:.1f}s; last session {eng.last_session.date()}")
    found, ordinary = eng.events(eng.last_session, args.horizon)
    print(f"scheduled situations in the next {args.horizon} sessions: {len(found)} (days with no event scaled by {ordinary:.2f})")
    for off, v in list(found.items())[:12]:
        print(f"  +{off:>2}  x{v['mult']:.2f}  {v['families'][:80]}")
    t1 = time.time()
    show(eng.fan("index", horizon=args.horizon))
    print(f"  (index fan {time.time() - t1:.2f}s)")
    for sector in args.sector or ["Financial Services"]:
        t = time.time(); fan = eng.fan("sector", sector, args.horizon); show(fan); print(f"  ({time.time() - t:.1f}s incl. panel load if first)")
    for sym in args.stock or ["HDFCBANK", "RELIANCE"]:
        t = time.time(); fan = eng.fan("stock", sym, args.horizon); show(fan); print(f"  ({time.time() - t:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
