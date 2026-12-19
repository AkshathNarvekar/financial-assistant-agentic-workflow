#!/usr/bin/env python3
"""Create the DuckDB database and apply the schema.

    python scripts/setup_db.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    from mirofish.core.config import get_config
    from mirofish.storage import DuckDBStore

    config = get_config()
    with DuckDBStore(config) as store:
        _ = store.conn          # triggers connect + migrate
        print(f"Database ready at {store.path}")
        print(json.dumps(store.stats(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
