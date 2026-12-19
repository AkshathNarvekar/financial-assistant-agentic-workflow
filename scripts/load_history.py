#!/usr/bin/env python3
"""Index the local 20-year archive and load it into DuckDB.

    python scripts/load_history.py /path/to/history

Accepts a directory of per-symbol CSV/parquet, or a single combined file with a
symbol column. Column names are normalised automatically - see
providers/local_history.py for the aliases handled.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1

    archive = Path(sys.argv[1]).expanduser().resolve()
    if not archive.exists():
        print(f"Path does not exist: {archive}")
        return 1

    from mirofish.core.config import get_config
    from mirofish.core.telemetry import setup_logging
    from mirofish.providers.local_history import LocalHistoryProvider
    from mirofish.storage import DuckDBStore

    config = get_config()
    setup_logging(config, "INFO")

    provider = LocalHistoryProvider(config)
    provider.root = archive

    if not provider.available:
        print(f"Archive unusable: {provider.unavailable_reason()}")
        return 1

    report = provider.coverage_report()
    print(f"Files   : {report['files']}")
    print(f"Symbols : {report['symbols']}")
    for symbol, span in report.get("sample_coverage", {}).items():
        print(f"  {symbol:<14} {span}")

    print("\nLoading into DuckDB (vectorized bulk insert)...")
    all_rows: list[tuple] = []
    with DuckDBStore(config) as store:
        for symbol in provider.symbols():
            series = provider.fetch_ohlcv(symbol)
            if series and series.bars:
                all_rows.extend(
                    (symbol, b.d, b.open, b.high, b.low, b.close, b.volume, "local_history")
                    for b in series.bars
                )
        total = store.bulk_upsert_ohlcv(all_rows)
        print(f"\nLoaded {total} bars")
        print(json.dumps(store.stats(), indent=2))

    print(
        f"\nAdd this to your .env so the pipeline finds it:\n"
        f"  LOCAL_HISTORY_PATH={archive}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
