"""Download global market context to data/events/global_markets.parquet (keyless Yahoo via yfinance).

    python scripts/refresh_global.py

Series: S&P 500 (^GSPC) for the previous-US-session cue on the next Indian session, India VIX (^INDIAVIX) and US VIX (^VIX) as context.
A small file (a few thousand rows) that ships with the app.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "events" / "global_markets.parquet"
SYMBOLS = {"^GSPC": "S&P 500", "^INDIAVIX": "India VIX", "^VIX": "US VIX"}


def main() -> int:
    import yfinance as yf

    frames = []
    for sym, name in SYMBOLS.items():
        df = yf.download(sym, start="2016-12-01", auto_adjust=False, progress=False)
        if df is None or df.empty:
            print(f"no data for {sym}")
            continue
        close = df["Close"]
        if isinstance(close, pd.DataFrame):          # newer yfinance returns one column per ticker
            close = close.iloc[:, 0]
        s = close.dropna()
        frames.append(pd.DataFrame({"date": pd.DatetimeIndex(s.index).tz_localize(None).normalize(), "symbol": sym, "name": name, "close": s.to_numpy(dtype=float)}))
        print(f"{sym}: {len(s):,} rows to {s.index[-1].date()}")
    if not frames:
        return 1
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"wrote {len(out):,} rows -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
