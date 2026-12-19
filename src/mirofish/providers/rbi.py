"""RBI adapter - policy repo rate and G-sec yields.

RBI's DBIE portal serves HTML/XLS rather than a clean JSON API. Rather than
pretend otherwise, this provider does two things:

  1. tries a configured JSON endpoint (your own scraper/proxy, if you run one)
  2. falls back to a curated, dated table of published policy decisions

The fallback table is versioned in this file and must be updated when the MPC
meets. That is deliberately visible rather than hidden behind a stale cache -
a wrong repo rate should be obvious, not silent.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from mirofish.contracts.macro import MacroPoint, MacroSeries
from mirofish.providers.base import BaseProvider
from mirofish.providers.pit import filter_points, today

# Published RBI policy repo rate changes (effective date -> rate %).
# Source: RBI Monetary Policy statements. UPDATE AFTER EACH MPC MEETING.
_REPO_HISTORY: list[tuple[date, float]] = [
    (date(2020, 5, 22), 4.00),
    (date(2022, 5, 4), 4.40),
    (date(2022, 6, 8), 4.90),
    (date(2022, 8, 5), 5.40),
    (date(2022, 9, 30), 5.90),
    (date(2022, 12, 7), 6.25),
    (date(2023, 2, 8), 6.50),
]


class RBIProvider(BaseProvider):
    name = "rbi"
    requires_key = False

    def __init__(self, config: Any = None):
        super().__init__(config)
        self.base_url = (
            self.config.secret("RBI_BASE_URL") or "https://data.rbi.org.in"
        ).rstrip("/")

    async def fetch_repo_rate(self, as_of: date | None = None) -> MacroSeries:
        """Repo-rate history knowable at `as_of` (default: today).

        Both the static table and any API payload are cut at `date <= as_of`,
        so `latest_value` is the rate in force on `as_of`, not today's.
        """
        as_of = as_of or today()
        points = filter_points(
            (MacroPoint(d=d, value=v) for d, v in _REPO_HISTORY), as_of
        )
        series = MacroSeries(
            series_id="repo_rate", name="RBI Policy Repo Rate",
            unit="percent", freq="irregular", points=points, source="rbi_static_table",
        )
        try:
            payload = await self.get_json(f"{self.base_url}/api/repo-rate")
            fetched = _parse_points(payload)
            fetched = filter_points(fetched, as_of)
            if fetched:
                series.points = fetched
                series.source = "rbi_api"
        except Exception as exc:  # noqa: BLE001 - static table is the contract
            self.log.debug("RBI repo endpoint unavailable (%s); using static table", exc)
        return series

    async def fetch_gsec_yield(
        self, tenor: str = "10Y", as_of: date | None = None
    ) -> MacroSeries | None:
        as_of = as_of or today()
        try:
            payload = await self.get_json(
                f"{self.base_url}/api/gsec-yield", params={"tenor": tenor}
            )
        except Exception as exc:  # noqa: BLE001
            self.log.debug("RBI g-sec endpoint unavailable: %s", exc)
            return None

        points = filter_points(_parse_points(payload), as_of)
        if not points:
            return None
        return MacroSeries(
            series_id=f"gsec_{tenor.lower()}", name=f"India G-Sec {tenor} Yield",
            unit="percent", freq="daily", points=points, source="rbi_api",
        )

    @staticmethod
    def static_table_last_date() -> date:
        """Date of the newest decision in the hand-maintained table."""
        return _REPO_HISTORY[-1][0]

    def repo_rate_as_of(self, as_of: date) -> float | None:
        applicable = [v for d, v in _REPO_HISTORY if d <= as_of]
        return applicable[-1] if applicable else None

    def rate_cycle(self, as_of: date | None = None) -> str:
        """TIGHTENING / EASING / ON_HOLD from the last two published changes."""
        as_of = as_of or today()
        hist = [(d, v) for d, v in _REPO_HISTORY if d <= as_of]
        if len(hist) < 2:
            return "ON_HOLD"
        last_change, prev = hist[-1], hist[-2]
        days_since = (as_of - last_change[0]).days
        if days_since > 270:
            return "ON_HOLD"
        if last_change[1] > prev[1]:
            return "TIGHTENING"
        if last_change[1] < prev[1]:
            return "EASING"
        return "ON_HOLD"


def _parse_points(payload: Any) -> list[MacroPoint]:
    from datetime import datetime

    rows = payload if isinstance(payload, list) else (payload or {}).get("data", [])
    points: list[MacroPoint] = []
    for row in rows or []:
        raw_date = row.get("date") or row.get("Date") or row.get("effective_date")
        raw_val = row.get("value") if "value" in row else row.get("rate")
        if raw_date is None or raw_val is None:
            continue
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
            try:
                points.append(
                    MacroPoint(d=datetime.strptime(str(raw_date), fmt).date(),
                               value=float(raw_val))
                )
                break
            except (ValueError, TypeError):
                continue
    return sorted(points, key=lambda p: p.d)
