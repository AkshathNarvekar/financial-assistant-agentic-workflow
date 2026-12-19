"""MoSPI adapter - CPI and GDP.

Same honesty caveat as rbi.py: MoSPI publishes press releases and Excel, not a
stable JSON API. A configured endpoint is tried first; otherwise the agent
degrades and the feature vector records the gap rather than inventing a number.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from mirofish.contracts.macro import MacroPoint, MacroSeries
from mirofish.providers.base import BaseProvider
from mirofish.providers.pit import DEFAULT_RELEASE_LAG_DAYS, filter_points, today


class MOSPIProvider(BaseProvider):
    name = "mospi"
    requires_key = False

    def __init__(self, config: Any = None):
        super().__init__(config)
        self.base_url = (
            self.config.secret("MOSPI_BASE_URL") or "https://www.mospi.gov.in"
        ).rstrip("/")

    async def fetch_cpi(
        self, months: int = 60, as_of: date | None = None
    ) -> MacroSeries | None:
        return await self._fetch_series(
            path="api/cpi", series_id="cpi_yoy",
            name="CPI Combined YoY", unit="percent", freq="monthly",
            periods=months, step_days=30, as_of=as_of,
        )

    async def fetch_gdp(
        self, quarters: int = 20, as_of: date | None = None
    ) -> MacroSeries | None:
        return await self._fetch_series(
            path="api/gdp", series_id="gdp_yoy",
            name="GDP Growth YoY (constant prices)", unit="percent", freq="quarterly",
            periods=quarters, step_days=91, as_of=as_of,
        )

    async def _fetch_series(
        self,
        path: str,
        series_id: str,
        name: str,
        unit: str,
        freq: str,
        periods: int,
        step_days: int,
        as_of: date | None = None,
    ) -> MacroSeries | None:
        as_of = as_of or today()
        try:
            payload = await self.get_json(f"{self.base_url}/{path}")
        except Exception as exc:  # noqa: BLE001
            self.log.info(
                "MoSPI %s unavailable (%s); %s will be reported as missing",
                path, exc, series_id,
            )
            return None

        points = _parse_points(payload)
        if not points:
            return None
        # Window and upper bound are both relative to `as_of`, never to today,
        # and a print only counts once it was published (release lag).
        lag = DEFAULT_RELEASE_LAG_DAYS.get(series_id, 0)
        points = filter_points(points, as_of, lag_days=lag)
        cutoff = as_of - timedelta(days=step_days * periods)
        points = [p for p in points if p.d >= cutoff]
        if not points:
            return None
        return MacroSeries(
            series_id=series_id, name=name, unit=unit,
            freq=freq, points=points, source="mospi_api",
        )


def _parse_points(payload: Any) -> list[MacroPoint]:
    rows = payload if isinstance(payload, list) else (payload or {}).get("data", [])
    points: list[MacroPoint] = []
    for row in rows or []:
        raw_date = row.get("date") or row.get("period") or row.get("month")
        raw_val = row.get("value") or row.get("yoy") or row.get("growth")
        if raw_date is None or raw_val is None:
            continue
        for fmt in ("%Y-%m-%d", "%Y-%m", "%b-%Y", "%B %Y", "%Y"):
            try:
                points.append(
                    MacroPoint(
                        d=datetime.strptime(str(raw_date), fmt).date(),
                        value=float(raw_val),
                    )
                )
                break
            except (ValueError, TypeError):
                continue
    return sorted(points, key=lambda p: p.d)
