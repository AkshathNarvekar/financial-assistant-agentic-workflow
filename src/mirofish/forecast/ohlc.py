"""Open, high and low prices for the pack's price tables, so the app can draw candlesticks.

The forecast uses closes only. For drawing, each (date, close) row of an index or stock gets the day's open, high and low from the
raw price files (the extension folder first, the archive for older dates). They are scaled by the ratio of the pack's close to the
file's close on the same day, so they sit on the same basis as the close even where the archive was rescaled for a split or bonus.
Sector baskets have no open, high or low; their rows stay NaN and the app draws a line for them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COLS = ("open", "high", "low")


def _read(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    except Exception:  # noqa: BLE001 - an unreadable file just means no candles for that subject
        return None
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    if not {"date", "open", "high", "low", "close"} <= set(df.columns):
        return None
    out = pd.DataFrame({"date": pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None).dt.normalize()})
    for c in ("open", "high", "low", "close"):
        out[c] = pd.to_numeric(df[c], errors="coerce")
    return out.dropna(subset=["date", "close"]).drop_duplicates("date", keep="last")


def raw_ohlc(key: str, dirs: list[Path]) -> pd.DataFrame | None:
    """The raw daily rows for a pack key ("index:NIFTY" or "stock:SYMBOL"), earlier folders winning on shared dates."""
    kind, _, sym = key.partition(":")
    if kind == "index":
        names = ["_NSEI.csv", "_NSEI.parquet"]
    elif kind == "stock":
        names = [f"{sym}.NS.csv", f"{sym}.NS.parquet"]
    else:
        return None
    parts = []
    for d in dirs:
        for n in names:
            f = _read(Path(d) / n)
            if f is not None and len(f):
                parts.append(f)
                break
    if not parts:
        return None
    merged = pd.concat(parts, ignore_index=True).drop_duplicates("date", keep="first")
    return merged.sort_values("date").reset_index(drop=True)


def attach(table: pd.DataFrame, dirs: list[Path], key_col: str | None = "key", fixed_key: str | None = None) -> pd.DataFrame:
    """Add open, high and low columns to a table with date and close (and a key column, or one `fixed_key` for the whole table)."""
    out = table.copy()
    for c in COLS:
        out[c] = np.nan
    keys = [fixed_key] if fixed_key else list(dict.fromkeys(out[key_col]))
    for k in keys:
        raw = raw_ohlc(str(k), dirs)
        if raw is None:
            continue
        idx = out.index if fixed_key else out.index[out[key_col] == k]
        d = pd.to_datetime(out.loc[idx, "date"]).dt.normalize()
        r = raw.set_index("date").reindex(d.to_numpy())
        ratio = out.loc[idx, "close"].to_numpy(dtype="float64") / r["close"].to_numpy(dtype="float64")
        for c in COLS:
            v = r[c].to_numpy(dtype="float64") * ratio
            out.loc[idx, c] = v
    for c in COLS:
        out[c] = out[c].astype("float32") if out["close"].dtype == np.float32 else out[c].astype("float64")
    return out


def price_dirs(config: Any = None) -> list[Path]:
    """Extension folder first (recent rows win), then the archive."""
    from mirofish.impact import loader

    arch = loader.archive_dir(config)
    ext = loader.ext_dir(config, arch)
    return [p for p in (ext, arch) if p is not None]


def add_to_pack(pack: dict[str, Any], dirs: list[Path]) -> dict[str, Any]:
    """Candlestick columns for the price tables the app draws: history, replay_history, nifty_state and member_state."""
    for name in ("history", "replay_history", "member_state"):
        t = pack.get(name)
        if t is not None and len(t) and "key" in t:
            pack[name] = attach(t, dirs)
    t = pack.get("nifty_state")
    if t is not None and len(t):
        pack["nifty_state"] = attach(t, dirs, None, "index:NIFTY")
    return pack
