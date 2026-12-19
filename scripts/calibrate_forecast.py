"""Walk-forward calibration of the index fan, with and without event widening.

    python scripts/calibrate_forecast.py                     # every 5th session from 2019, two periods
    python scripts/calibrate_forecast.py --step 10 --paths 500
Writes data/events/calibration_index.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.events import build, situations as sit  # noqa: E402
from mirofish.forecast import calibration, events as fev, overnight, simulate as sm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--paths", type=int, default=1000)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--split", default="2023-01-01")
    ap.add_argument("--drift-shrink", type=float, default=None, help="override drift_shrink; writes calibration_index_drift<value>.json")
    ap.add_argument("--svol", action="store_true", help="stochastic volatility on; writes calibration_index_svol.json instead")
    args = ap.parse_args()

    nifty = build.nifty_close()
    if nifty is None:
        print("Nifty history not found.")
        return 1
    situations = sit.load_situations(ROOT / "data" / "events" / "situations.parquet")
    idx = sit.SituationIndex(situations)
    base = fev.BaseRatio(nifty, pd.DatetimeIndex(idx.df["date"]))
    regime_at = fev.regime_lookup(nifty)

    def event_fn(as_of, horizon):
        found = fev.events_in_horizon(idx, nifty, as_of, horizon, base, regime_at)
        return {off: v["mult"] for off, v in found.items()}, base.ordinary_multiplier(as_of)

    spx = overnight.series_of(overnight.load_global())
    shift_fn = (lambda as_of: overnight.us_overnight_shift(nifty, spx, as_of)) if spx is not None else None
    print("overnight cue:", "on (S&P 500 data found)" if shift_fn else "off (no global_markets.parquet)")
    params = replace(sm.SimParams(), n_paths=args.paths, stoch_vol=args.svol, **({"drift_shrink": args.drift_shrink} if args.drift_shrink is not None else {}))
    dates = nifty.index[nifty.index >= pd.Timestamp(args.start)][:: args.step]
    out = {"params": params.__dict__, "step_sessions": args.step, "periods": {}}
    for name, sel in (("all", dates), (f"{args.start[:4]}-{int(args.split[:4]) - 1}", dates[dates < pd.Timestamp(args.split)]),
                      (f"{args.split[:4]}-now", dates[dates >= pd.Timestamp(args.split)])):
        res = calibration.calibrate_index(nifty, sel, params=params, event_fn=event_fn, shift_fn=shift_fn)
        out["periods"][name] = res
        print(f"\n=== {name}: {res['n_dates']} dates")
        for h, row in res["horizons"].items():
            f, g = row.get("fan", {}), row.get("fan_no_events", {})
            print(f" h={h:>2}  n={f.get('n')}  cov50={f.get('coverage_50')} cov90={f.get('coverage_90')}  <p05={f.get('below_p05')} >p95={f.get('above_p95')}  "
                  f"median_above={f.get('median_above')} pit_ks={f.get('pit_ks')}  skill vs normal={f.get('skill_vs_normal')} vs history={f.get('skill_vs_history')}"
                  f"  | event gain={row.get('event_widening_gain')} overnight gain={row.get('overnight_gain')} sign hit={f.get('sign_hit')} vs always-up {f.get('always_up_hit')}")
    (ROOT / "data" / "events" / (f"calibration_index_drift{args.drift_shrink:g}.json" if args.drift_shrink is not None else ("calibration_index_svol.json" if args.svol else "calibration_index.json"))).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
