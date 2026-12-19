"""Build data/events/situations.parquet (one row per reacting NSE session) and run the similarity diagnostic.

    python scripts/build_situations.py              # build, then print the audit and the diagnostic
    python scripts/build_situations.py --no-diag    # build only

Needs data/events/events.parquet (scripts/build_events_dataset.py) and the Nifty history in the price archive.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.events import build, situations as sit  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-diag", action="store_true")
    args = ap.parse_args()

    events = build.load_events(ROOT / "data" / "events" / "events.parquet")
    nifty = build.nifty_close()
    if nifty is None:
        print("Nifty history not found (LOCAL_HISTORY_PATH / LOCAL_HISTORY_EXT_PATH).")
        return 1
    df = sit.build_situations(events, nifty, ROOT / "config" / "events.yaml")
    path = sit.save_situations(df, ROOT / "data" / "events" / "situations.parquet")
    past = df[~df["future"]]
    audit = {
        "situations": int(len(df)), "past": int(len(past)), "future": int(df["future"].sum()),
        "date_from": str(df["date"].min().date()), "date_to": str(df["date"].max().date()),
        "median_families_per_situation": float(df["n_families"].median()),
        "share_with_two_or_more_families": round(float((df["n_families"] >= 2).mean()), 3),
        "share_major_weight_ge_6": round(float((df["weight_sum"] >= 6).mean()), 3),
        "with_catalogue_shock": int((df["n_shock"] > 0).sum()),
        "regime_missing": int(df[list(sit.REGIME_COLS)].isna().any(axis=1).sum()),
        "with_ret_21": int(df["ret_21"].notna().sum()), "with_ret_63": int(df["ret_63"].notna().sum()),
    }
    print(f"wrote {len(df):,} situations -> {path}")
    print(json.dumps(audit, indent=1))
    if not args.no_diag:
        diag = {"event_day_effect": sit.event_day_effect(past, nifty),
                "walk_forward": {str(h): sit.walk_forward(past, horizon=h) for h in (1, 5, 21)}}
        audit["diagnostic"] = diag
        e = diag["event_day_effect"]["all"]
        print(f"\nevent-day effect: mean |1-day move| {e['mean_abs_event_pct']}% on reacting days vs {e['mean_abs_other_pct']}% on others "
              f"(ratio {e['ratio']}, t={e['welch_t']})")
        print("largest by family:", {k: (v['ratio'], v['welch_t']) for k, v in list(diag["event_day_effect"]["by_family"].items())[:8]})
        for h, w in diag["walk_forward"].items():
            if w.get("n"):
                print(f"\nwalk-forward {h}-session, n={w['n']}: size {w['size']}")
                print("  direction:", w["direction"])
    (ROOT / "data" / "events" / "situations_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
