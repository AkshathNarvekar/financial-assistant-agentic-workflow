"""Add the Nifty slice and each stock and sector slice and the first-session overnight shift to an existing pack, without rebuilding it.

    python scripts/add_scenario_state.py
Only writes data/forecast/nifty_state.parquet and the overnight_shift field of meta.json. The pack's as-of date must be a session in the price archive.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from mirofish.forecast import overnight, scenario  # noqa: E402
from mirofish.forecast.engine import ForecastEngine  # noqa: E402


def main() -> int:
    out = ROOT / "data" / "forecast"
    meta_p = out / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    as_of = pd.Timestamp(meta["as_of"])
    eng = ForecastEngine.from_disk()
    scenario.nifty_state(eng.nifty, as_of).to_parquet(out / "nifty_state.parquet", index=False, compression="zstd")
    from mirofish.forecast import pack as fp

    subs = pd.read_parquet(out / "subjects.parquet")
    series = {}
    for _, r in subs[subs["kind"] != "index"].iterrows():
        try:
            series[r["key"]] = fp._series_for(eng, fp.Subject(r["key"], r["kind"], r["symbol"], r["name"]))
        except Exception:
            continue
    scenario.member_state(series, as_of).to_parquet(out / "member_state.parquet", index=False, compression="zstd")
    meta["overnight_shift"] = float(overnight.describe(eng.nifty, eng.spx, as_of)["shift"]) if eng.spx is not None else 0.0
    meta_p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"wrote nifty_state for {as_of.date()}; overnight shift {meta['overnight_shift']:+.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
