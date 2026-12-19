"""Walk-forward test of the conformal adjustment (plan: docs/conformal_plan.md). Writes data/events/conformal_index.json.

    python scripts/evaluate_conformal.py            # every 5th session from 2019, 1,000 paths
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
from mirofish.forecast import conformal, events as fev, overnight, simulate as sm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--paths", type=int, default=1000)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--split", default="2023-01-01")
    a = ap.parse_args()
    nifty = build.nifty_close()
    idx = sit.SituationIndex(sit.load_situations(ROOT / "data" / "events" / "situations.parquet"))
    base = fev.BaseRatio(nifty, pd.DatetimeIndex(idx.df["date"]))
    regime_at = fev.regime_lookup(nifty)

    def event_fn(as_of, horizon):
        found = fev.events_in_horizon(idx, nifty, as_of, horizon, base, regime_at)
        return {off: v["mult"] for off, v in found.items()}, base.ordinary_multiplier(as_of)

    spx = overnight.series_of(overnight.load_global())
    shift_fn = (lambda d: overnight.us_overnight_shift(nifty, spx, d)) if spx is not None else None
    dates = nifty.index[nifty.index >= pd.Timestamp(a.start)][:: a.step]
    rec = conformal.record_fans(nifty, dates, (1, 5, 21, 63), replace(sm.SimParams(), n_paths=a.paths), event_fn, shift_fn)
    out = conformal.evaluate(rec, a.split)
    (ROOT / "data" / "events" / "conformal_index.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for per, hs in out["periods"].items():
        print(f"\n=== {per}")
        for h, c in hs.items():
            r, j = c["raw"], c["adjusted"]
            print(f" h={h:>2} n={c['n']:>3} cov50 {r['coverage_50']}->{j['coverage_50']} cov90 {r['coverage_90']}->{j['coverage_90']} "
                  f"median_above {r['median_above']}->{j['median_above']} pinball {c['pinball_change_pct']:+.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
