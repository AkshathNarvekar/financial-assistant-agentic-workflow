"""Compare the index fan with stronger baselines (plan: docs/baselines_plan.md).

    python scripts/compare_baselines.py                  # every 5th session from 2019, two periods
    python scripts/compare_baselines.py --step 10 --paths 500
Writes data/events/baselines_index.json.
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
from mirofish.forecast import baselines, events as fev, overnight, simulate as sm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--paths", type=int, default=1000)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--split", default="2023-01-01")
    args = ap.parse_args()

    nifty = build.nifty_close()
    g = overnight.load_global()
    if nifty is None or g is None:
        print("Nifty history or global_markets.parquet not found.")
        return 1
    vix = overnight.series_of(g, "^INDIAVIX")
    if vix is None:
        print("No India VIX series.")
        return 1
    idx = sit.SituationIndex(sit.load_situations(ROOT / "data" / "events" / "situations.parquet"))
    base = fev.BaseRatio(nifty, pd.DatetimeIndex(idx.df["date"]))
    regime_at = fev.regime_lookup(nifty)

    def event_fn(as_of, horizon):
        found = fev.events_in_horizon(idx, nifty, as_of, horizon, base, regime_at)
        return {off: v["mult"] for off, v in found.items()}, base.ordinary_multiplier(as_of)

    spx = overnight.series_of(g)
    shift_fn = (lambda as_of: overnight.us_overnight_shift(nifty, spx, as_of)) if spx is not None else None
    params = replace(sm.SimParams(), n_paths=args.paths)
    dates = nifty.index[nifty.index >= pd.Timestamp(args.start)][:: args.step]

    def progress(i, n):
        if i % 20 == 0:
            print(f"  date {i}/{n}", flush=True)

    res = baselines.compare(nifty, dates, vix, params=params, event_fn=event_fn, shift_fn=shift_fn, step=args.step, progress=progress)
    out = baselines.summarise(res, args.split)
    out["params"] = {"paths": args.paths, "step_sessions": args.step, "start": args.start, "split": args.split, "plan": "docs/baselines_plan.md"}
    (ROOT / "data" / "events" / "baselines_index.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    for per, hs in out.items():
        if not isinstance(hs, dict) or per in ("params", "verdict_rule_fan_beats_in_both_periods"):
            continue
        print(f"\n=== {per}")
        for h, blk in hs.items():
            line = " ".join(f"{k}:{v['skill']:+.3f}(p={v['dm_p_fan_better']})" for k, v in blk["fan_vs"].items())
            print(f" h={h:>2} crps_fan={blk['methods']['fan']['crps_approx']}  fan skill vs  {line}")
    print("\nVerdict (skill > 0 and DM p < 0.05 in both periods):")
    for h, v in out["verdict_rule_fan_beats_in_both_periods"].items():
        print(f" h={h}: " + ", ".join(f"{k}={x}" for k, x in v.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
