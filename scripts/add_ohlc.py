"""Add open, high and low columns to an existing pack's price tables, without rebuilding it.

    python scripts/add_ohlc.py
Rewrites only history, replay_history, nifty_state and member_state in data/forecast (the forecast numbers are untouched).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.forecast import ohlc  # noqa: E402
from mirofish.forecast import pack as fp  # noqa: E402


def main() -> int:
    out = ROOT / "data" / "forecast"
    pack = fp.load_pack(out)
    if pack is None:
        print("no pack found; build it first")
        return 1
    dirs = ohlc.price_dirs()
    ohlc.add_to_pack(pack, dirs)
    for name in ("history", "replay_history", "nifty_state", "member_state"):
        t = pack.get(name)
        if t is not None and len(t):
            t.to_parquet(out / f"{name}.parquet", index=False, compression="zstd")
            share = float(t["open"].notna().mean()) if "open" in t else 0.0
            print(f"{name}: {len(t):,} rows, {share:.0%} with open/high/low")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
