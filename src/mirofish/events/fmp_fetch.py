"""Download the FMP economic calendar in quarterly chunks, with a raw cache.

A chunk that ended more than ``FREEZE_DAYS`` ago is final and is read from disk on later runs, so a rebuild
costs requests only for the recent and future quarters. Stops cleanly at a plan limit (the chunks already
fetched are kept and the caller is told which were missing).
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

FREEZE_DAYS = 14
ENDPOINT = "stable/economic-calendar"


@dataclass
class FetchReport:
    rows: list[dict[str, Any]] = field(default_factory=list)
    requests: int = 0
    from_cache: int = 0
    missing: list[str] = field(default_factory=list)   # chunks that could not be fetched, with the reason
    stopped: str = ""                                    # plan-limit or auth message, empty when everything ran


def quarter_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Calendar quarters covering [start, end], each clipped to the range."""
    out: list[tuple[date, date]] = []
    year, q = start.year, (start.month - 1) // 3
    while True:
        a = date(year, q * 3 + 1, 1)
        nxt = date(year + (q == 3), (q + 1) % 4 * 3 + 1, 1)
        b = nxt - timedelta(days=1)
        if a > end:
            break
        out.append((max(a, start), min(b, end)))
        year, q = (year + 1, 0) if q == 3 else (year, q + 1)
    return out


def _cache_path(raw_dir: Path, a: date, b: date) -> Path:
    return raw_dir / f"fmp_calendar_{a.isoformat()}_{b.isoformat()}.json"


def fetch_calendar(start: date, end: date, raw_dir: Path, *, today: date | None = None, refresh: bool = False,
                   provider: Any = None) -> FetchReport:
    """Rows for [start, end]. `provider` is injectable for tests (an object with an async `_get(path, params)`)."""
    today = today or date.today()
    raw_dir.mkdir(parents=True, exist_ok=True)
    report = FetchReport()
    chunks = quarter_chunks(start, end)

    def cached(a: date, b: date) -> list[dict[str, Any]] | None:
        path = _cache_path(raw_dir, a, b)
        if refresh or (today - b).days < FREEZE_DAYS or not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else None
        except (OSError, ValueError):
            return None

    pending = []
    for a, b in chunks:
        hit = cached(a, b)
        if hit is not None:
            report.rows.extend(hit)
            report.from_cache += 1
        else:
            pending.append((a, b))
    if not pending:
        return report

    if provider is None:
        from mirofish.core.config import get_config
        from mirofish.providers.fmp import FMPProvider
        provider = FMPProvider(get_config())

    async def run() -> None:
        from mirofish.providers.fmp import FMPAuthError, FMPPlanLimit

        for a, b in pending:
            try:
                data = await provider._get(ENDPOINT, {"from": a.isoformat(), "to": b.isoformat()})
            except (FMPPlanLimit, FMPAuthError) as exc:
                report.stopped = str(exc)[:200]
                report.missing.extend(f"{x.isoformat()}..{y.isoformat()}" for x, y in pending[pending.index((a, b)):])
                return
            except Exception as exc:  # noqa: BLE001 - one bad chunk must not lose the others
                report.missing.append(f"{a.isoformat()}..{b.isoformat()} ({type(exc).__name__})")
                continue
            report.requests += 1
            if not isinstance(data, list):
                report.missing.append(f"{a.isoformat()}..{b.isoformat()} (unexpected response)")
                continue
            report.rows.extend(data)
            _cache_path(raw_dir, a, b).write_text(json.dumps(data), encoding="utf-8")

    asyncio.run(run())
    return report
