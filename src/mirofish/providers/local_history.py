"""Loader for the local 20-year dataset.

Written to be forgiving about layout because real historical archives never
arrive tidy. Supports:

  * one file per symbol      data/raw/history/RELIANCE.csv
  * one combined file        data/raw/history/all.parquet  (with a symbol column)
  * csv, tsv, parquet
  * common column spellings  Date/date/DATE/timestamp, Close/close/Adj Close, ...

This is the provider that makes the whole system work offline, and the one the
backtester reads from exclusively (never the network - no lookahead, no
survivorship surprises from a live API).
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

from mirofish.contracts.market import OHLCVBar, SymbolSeries

log = logging.getLogger(__name__)

_COLUMN_ALIASES: dict[str, set[str]] = {
    "date": {"date", "timestamp", "datetime", "time", "dt", "trade_date"},
    "open": {"open", "o", "open_price", "opening"},
    "high": {"high", "h", "high_price"},
    "low": {"low", "l", "low_price"},
    "close": {"close", "c", "close_price", "closing", "last"},
    # Kept SEPARATE from `close`. Yahoo-style exports carry both columns; folding
    # them into one canonical name makes the rename collide and silently picks
    # whichever happens to come last.
    "adj_close": {
        "adj close", "adj_close", "adjclose",
        "adjusted close", "adjusted_close", "adjusted",
    },
    "volume": {"volume", "v", "vol", "qty", "quantity", "traded_qty"},
    "symbol": {"symbol", "ticker", "scrip", "name", "instrument", "series_symbol"},
}

_DATE_FORMATS = (
    "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y",
    "%Y/%m/%d", "%d-%b-%Y", "%d-%B-%Y", "%Y%m%d",
)


def _normalise_columns(columns: list[str]) -> dict[str, str]:
    """Map actual column names -> canonical names."""
    mapping: dict[str, str] = {}
    for col in columns:
        key = str(col).strip().lower().replace(" ", "_")
        plain = key.replace("_", " ")
        for canonical, aliases in _COLUMN_ALIASES.items():
            if key in aliases or plain in aliases:
                mapping[col] = canonical
                break
    return mapping


def _parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if not s:
        return None
    if " " in s:
        s = s.split(" ")[0]
    if "T" in s:
        s = s.split("T")[0]
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


class LocalHistoryProvider:
    """Reads the on-disk historical archive. No network, no key, always available."""

    name = "local_history"

    def __init__(self, config: Any = None):
        from mirofish.core.config import get_config

        self.config = config or get_config()
        self.root = self.config.path("providers.local_history.path", "./data/raw/history")
        self.enabled = bool(self.config.get("providers.local_history.enabled", True))
        self._index: dict[str, list[Path]] | None = None
        self.log = logging.getLogger("mirofish.providers.local_history")

    @property
    def available(self) -> bool:
        return self.enabled and self.root.exists() and bool(self._files())

    def unavailable_reason(self) -> str:
        if not self.enabled:
            return "disabled in settings.yaml"
        if not self.root.exists():
            return f"path does not exist: {self.root}"
        if not self._files():
            return f"no csv/tsv/parquet files under {self.root}"
        return "available"

    def _files(self) -> list[Path]:
        if not self.root.exists():
            return []
        out: list[Path] = []
        for ext in ("*.csv", "*.tsv", "*.parquet", "*.pq"):
            out.extend(self.root.rglob(ext))
        return sorted(out)

    # -- reading -------------------------------------------------------------
    def _read_frame(self, path: Path):
        import pandas as pd

        if path.suffix.lower() in {".parquet", ".pq"}:
            return pd.read_parquet(path)
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        return pd.read_csv(path, sep=sep)

    def _index_symbols(self) -> dict[str, list[Path]]:
        """Build symbol -> files. Uses filename first, then a symbol column."""
        if self._index is not None:
            return self._index

        index: dict[str, list[Path]] = {}
        for path in self._files():
            stem = path.stem.upper().replace(".NS", "")
            index.setdefault(stem, []).append(path)
            # Index files are saved without the caret (Windows-safe): _NSEI -> ^NSEI.
            if stem.startswith("_") and len(stem) > 1:
                index.setdefault("^" + stem[1:], []).append(path)

            # A combined file (all.csv, master.parquet) needs a column scan.
            if stem in {"ALL", "MASTER", "COMBINED", "HISTORY", "DATA"}:
                try:
                    df = self._read_frame(path)
                    colmap = _normalise_columns(list(df.columns))
                    sym_col = next(
                        (c for c, canon in colmap.items() if canon == "symbol"), None
                    )
                    if sym_col:
                        for sym in df[sym_col].dropna().astype(str).unique():
                            index.setdefault(
                                sym.strip().upper().replace(".NS", ""), []
                            ).append(path)
                except Exception as exc:  # noqa: BLE001
                    self.log.debug("could not index %s: %s", path, exc)

        self._index = index
        self.log.info("indexed %d symbols from %s", len(index), self.root)
        return index

    def symbols(self) -> list[str]:
        return sorted(self._index_symbols())

    def fetch_ohlcv(
        self, symbol: str, start: date | None = None, end: date | None = None
    ) -> SymbolSeries | None:
        key = symbol.upper().replace(".NS", "")
        paths = self._index_symbols().get(key)
        if not paths:
            return None

        bars: list[OHLCVBar] = []
        for path in paths:
            try:
                df = self._read_frame(path)
            except Exception as exc:  # noqa: BLE001
                self.log.warning("failed reading %s: %s", path, exc)
                continue

            colmap = _normalise_columns(list(df.columns))
            df = df.rename(columns=colmap)
            if "date" not in df.columns or "close" not in df.columns:
                self.log.warning("%s lacks date/close columns; skipping", path)
                continue

            if "symbol" in df.columns:
                mask = df["symbol"].astype(str).str.upper().str.replace(".NS", "", regex=False) == key
                df = df[mask]

            use_adjusted = "adj_close" in df.columns

            for row in df.to_dict("records"):
                d = _parse_date(row.get("date"))
                if d is None:
                    continue
                if start and d < start:
                    continue
                if end and d > end:
                    continue
                try:
                    raw_close = float(row["close"])
                except (TypeError, ValueError, KeyError):
                    continue
                if raw_close <= 0:
                    continue

                # Prefer adjusted close - it is the only series that gives correct
                # returns across splits and dividends, which is what every
                # indicator and the whole backtest depend on.
                #
                # But adjusting close alone would leave OHLC inconsistent: a 2002
                # bar with adjusted close 444 and unadjusted high 459 is not a
                # real bar, and it corrupts ATR and any range-based measure. So
                # scale the entire bar by the same factor.
                close = raw_close
                factor = 1.0
                if use_adjusted:
                    adj = _num(row.get("adj_close"), raw_close)
                    if adj > 0:
                        close = adj
                        factor = adj / raw_close

                o = _num(row.get("open"), raw_close) * factor
                h = _num(row.get("high"), raw_close) * factor
                low_v = _num(row.get("low"), raw_close) * factor

                bars.append(
                    OHLCVBar(
                        symbol=key,
                        d=d,
                        open=o,
                        high=max(h, low_v, o, close),
                        low=min(low_v, h, o, close),
                        close=close,
                        volume=_num(row.get("volume"), 0.0),
                    )
                )

        if not bars:
            return None

        # de-duplicate by date, keep last, sort ascending
        by_date: dict[date, OHLCVBar] = {b.d: b for b in bars}
        ordered = [by_date[d] for d in sorted(by_date)]
        return SymbolSeries(symbol=key, bars=ordered)

    def coverage_report(self) -> dict[str, Any]:
        """Printed by `mirofish doctor` so you know what you actually have."""
        index = self._index_symbols()
        report: dict[str, Any] = {
            "root": str(self.root),
            "files": len(self._files()),
            "symbols": len(index),
        }
        sample = sorted(index)[:5]
        spans: dict[str, str] = {}
        for sym in sample:
            series = self.fetch_ohlcv(sym)
            if series and series.bars:
                spans[sym] = f"{series.bars[0].d} -> {series.bars[-1].d} ({len(series.bars)} bars)"
        report["sample_coverage"] = spans
        return report


def _num(value: Any, default: float) -> float:
    try:
        f = float(value)
        return default if f != f else f      # NaN check
    except (TypeError, ValueError):
        return default
