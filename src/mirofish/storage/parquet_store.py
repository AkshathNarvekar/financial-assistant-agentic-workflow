"""Parquet helpers for the feature store.

Features are appended one row per run and partitioned by year, which keeps the
backtester's scan cheap and makes the archive trivially portable.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class ParquetStore:
    def __init__(self, config: Any = None, root: Path | None = None):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        self.root = root or self.config.path("storage.feature_dir", "./data/features")
        self.root.mkdir(parents=True, exist_ok=True)

    def write_features(self, as_of: date, run_id: str, payload: dict[str, Any]) -> Path:
        import pandas as pd

        folder = self.root / f"year={as_of.year}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{as_of:%Y%m%d}_{run_id}.parquet"
        row = {"as_of": str(as_of), "run_id": run_id, **payload}
        pd.DataFrame([row]).to_parquet(path, index=False)
        return path

    def load_all(self):
        """Every feature row ever written, as one DataFrame."""
        import pandas as pd

        files = sorted(self.root.rglob("*.parquet"))
        if not files:
            return pd.DataFrame()
        frames = []
        for f in files:
            try:
                frames.append(pd.read_parquet(f))
            except Exception as exc:  # noqa: BLE001
                log.warning("skipping unreadable parquet %s: %s", f, exc)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def write_ohlcv(self, symbol: str, bars: list[Any]) -> Path | None:
        import pandas as pd

        if not bars:
            return None
        folder = self.root.parent / "raw" / "ohlcv"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{symbol.replace('^', 'IDX_')}.parquet"
        pd.DataFrame(
            [
                {
                    "symbol": b.symbol, "date": str(b.d), "open": b.open, "high": b.high,
                    "low": b.low, "close": b.close, "volume": b.volume,
                }
                for b in bars
            ]
        ).to_parquet(path, index=False)
        return path

    def stats(self) -> dict[str, Any]:
        files = list(self.root.rglob("*.parquet"))
        return {
            "root": str(self.root),
            "files": len(files),
            "total_bytes": sum(f.stat().st_size for f in files),
        }
