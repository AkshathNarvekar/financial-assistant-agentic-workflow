"""Phase 3 validation (criteria: docs/validation_plan.md). Writes data/events/validation_phase3.json.

    python scripts/validate_forecast.py                  # both parts (about 10 minutes)
    python scripts/validate_forecast.py --part event     # only the event-effect test
    python scripts/validate_forecast.py --part calib     # only the stock/sector calibration
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.forecast import validation as val  # noqa: E402
from mirofish.forecast.engine import ForecastEngine  # noqa: E402

OUT = ROOT / "data" / "events" / "validation_phase3.json"


def pick_symbols(panel, n: int, seed: int = 3) -> list[str]:
    """About `n` liquid stocks spread over the sectors (fixed seed): the top 300 by traded value, sampled evenly per sector."""
    rng = np.random.default_rng(seed)
    liquid = sorted(panel.symbols, key=lambda s: -(panel.meta[s].traded_value or 0.0))[:300]
    by_sec: dict[str, list[str]] = {}
    for s in liquid:
        by_sec.setdefault(panel.meta[s].sector, []).append(s)
    per = max(1, n // max(1, len(by_sec)))
    picked: list[str] = []
    for sec in sorted(by_sec):
        names = by_sec[sec]
        picked += list(rng.choice(names, size=min(per, len(names)), replace=False))
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["event", "calib", "both"], default="both")
    ap.add_argument("--stocks", type=int, default=66)
    ap.add_argument("--step", type=int, default=21)
    args = ap.parse_args()

    t0 = time.time()
    eng = ForecastEngine.from_disk()
    panel = eng.panel
    print(f"panel: {len(panel.symbols)} stocks, {len(panel.dates)} sessions ({time.time() - t0:.0f}s)")
    result = json.loads(OUT.read_text()) if OUT.exists() else {}
    result["criteria"] = {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in val.CRITERIA.items()}
    result["biases"] = ["survivorship (stocks that exist now)", "overlapping windows", "forward-filled prices"]

    if args.part in ("event", "both"):
        sit_df = eng.idx.df
        rrs, p0 = val.relative_returns(panel, sit_df)
        mom = val.momentum_scores(panel, p0)
        sessions = pd.DatetimeIndex(pd.to_datetime(panel.dates))
        ev: dict = {}
        for h in (5, 21, 63):
            fr = val.event_effect_frame(eng.idx, rrs[h], h, mom)
            summ = val.summarize_effect(fr, sessions, h)
            ev[str(h)] = {"summary": summ, "families": val.family_effects(fr, sessions, h)}
            if h == val.PRIMARY_HORIZON:
                ev["verdict"] = val.verdict(summ)
            print(f"\nevent effect, horizon {h}:")
            for name, p in summ["periods"].items():
                print(f"  {name:10} situations {p['situations']:>4} (non-overlapping {p['non_overlapping']:>3})  IC event {p['ic_event']:+.4f}  base {p['ic_base']:+.4f}  "
                      f"momentum {p['ic_momentum']:+.4f}  | diff {p['d_ic_mean']:+.4f}  t(non-overlap) {p['d_ic_t_non_overlapping']:+.2f}  spread diff {p['d_spread_mean_pct']:+.2f}%")
            f = ev[str(h)]["families"]
            print(f"  families tested {f['tested']}: significant {f['significant_uncorrected']} uncorrected, {f['significant_holm']} after Holm")
        print("\nVERDICT:", ev["verdict"]["text"], ev["verdict"]["per_period"])
        result["event_effect"] = ev
        print(f"({time.time() - t0:.0f}s)")

    if args.part in ("calib", "both"):
        symbols = pick_symbols(panel, args.stocks)
        group_of = {s: panel.meta[s].sector for s in symbols}
        bench_dates = pd.DatetimeIndex(pd.to_datetime(panel.dates))
        as_ofs = bench_dates[bench_dates >= pd.Timestamp("2020-01-01")][:: args.step]

        def events_fn(as_of, hmax):
            found, ordinary = eng.events(as_of, hmax)
            return {off: v["mult"] for off, v in found.items()}, ordinary

        print(f"\ncalibration: {len(symbols)} stocks, {len(panel.sectors)} sectors, {len(as_ofs)} dates")
        out = val.calibrate_members(panel, eng.nifty, as_ofs, symbols, list(panel.sectors), events_fn=events_fn, group_of=group_of)
        out["n_stocks"], out["n_sectors"] = len(symbols), len(panel.sectors)
        result["calibration"] = out
        for h, kinds in out["by_horizon"].items():
            for kind, st in kinds.items():
                print(f"  h={h:>2} {kind:6} n={st['n']:>5}  cov50 {st['coverage_50']}  cov90 {st['coverage_90']}  skill vs normal {st.get('skill_vs_normal')}  "
                      f"vs history {st.get('skill_vs_history')}  -> {'PASS' if st['pass'] else 'FAIL'}")
        bad = [g for g, st in out["by_group"].items() if not st["pass"]]
        print(f"  by sector at h=21: {len(out['by_group']) - len(bad)} pass, {len(bad)} fail {bad}")
        print(f"({time.time() - t0:.0f}s)")

    OUT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
