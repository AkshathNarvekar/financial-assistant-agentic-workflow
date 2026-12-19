"""One entry point for scenario fans: the index, a sector or a stock, with the scheduled events of the next sessions built in.

    engine = ForecastEngine.from_disk()
    fan = engine.fan("stock", "HDFCBANK", horizon=63)         # kind: index | sector | stock
    fan.result.frame(), fan.events, fan.notes

Everything is as of the last session in the price data unless `as_of` is given; nothing after it is used except the public
schedule of upcoming releases (their numbers are never used).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from mirofish.events import situations as sit
from mirofish.forecast import events as fev, panel as fpanel, simulate as sm


@dataclass
class Fan:
    kind: str
    key: str
    as_of: pd.Timestamp
    horizon: int
    result: sm.SimResult
    events: dict[int, dict] = field(default_factory=dict)       # session offset -> {"mult", "families", ...}
    ordinary_mult: float = 1.0
    notes: list[str] = field(default_factory=list)
    overnight: dict = field(default_factory=dict)       # the US-session cue applied to the next session: {"available", "shift", "spx_date", "spx_return"}

    def summary(self, sessions: tuple[int, ...] = (1, 5, 21, 63)) -> pd.DataFrame:
        f = self.result.frame()
        rows = f.loc[[h for h in sessions if h <= self.horizon]].copy()
        rel = self.result.relative.frame() if self.result.relative is not None else None
        if rel is not None:
            rows["rel_p25"], rows["rel_p50"], rows["rel_p75"] = rel.loc[rows.index, "p25"], rel.loc[rows.index, "p50"], rel.loc[rows.index, "p75"]
        return rows


class ForecastEngine:
    def __init__(self, nifty: pd.Series, situations: pd.DataFrame, panel: Any = None, params: sm.SimParams = sm.SimParams(),
                 panel_loader: Any = None, spx: pd.Series | None = None):
        self.spx = spx
        self.nifty = nifty.sort_index()
        self.situations = situations
        self.idx = sit.SituationIndex(situations)
        self.base = fev.BaseRatio(self.nifty, pd.DatetimeIndex(self.idx.df["date"]))
        self.regime_at = fev.regime_lookup(self.nifty)
        self.params = params
        self._panel = panel
        self._panel_loader = panel_loader

    @classmethod
    def from_disk(cls, config: Any = None, params: sm.SimParams = sm.SimParams()) -> "ForecastEngine":
        from mirofish.events import build
        from mirofish.impact import loader

        root = Path(getattr(config, "root", None) or Path(__file__).resolve().parents[3])
        nifty = build.nifty_close(config)
        if nifty is None:
            raise FileNotFoundError("Nifty history not found (LOCAL_HISTORY_PATH / LOCAL_HISTORY_EXT_PATH)")
        situations = sit.load_situations(root / "data" / "events" / "situations.parquet")
        from mirofish.forecast import overnight

        spx = overnight.series_of(overnight.load_global(config=config))
        return cls(nifty, situations, None, params, panel_loader=lambda: loader.load_panel(None, config), spx=spx)

    @property
    def panel(self) -> Any:
        if self._panel is None:
            if self._panel_loader is None:
                raise RuntimeError("no price panel: stocks and sectors need one")
            self._panel = self._panel_loader()
        return self._panel

    @property
    def last_session(self) -> pd.Timestamp:
        return pd.Timestamp(self.nifty.index[-1])

    def events(self, as_of: Any, horizon: int) -> tuple[dict[int, dict], float]:
        as_of = pd.Timestamp(as_of)
        return fev.events_in_horizon(self.idx, self.nifty, as_of, horizon, self.base, self.regime_at), self.base.ordinary_multiplier(as_of)

    def fan(self, kind: str, key: str | None = None, horizon: int = 63, as_of: Any = None, use_events: bool = True,
            relative_drift: float = 0.0, use_overnight: bool = True) -> Fan:
        kind = kind.lower()
        as_of = pd.Timestamp(as_of) if as_of is not None else self.last_session
        if as_of > self.last_session:
            raise ValueError(f"as_of {as_of.date()} is after the last price session {self.last_session.date()}")
        notes: list[str] = []
        found, ordinary = self.events(as_of, horizon) if use_events else ({}, 1.0)
        mult = {off: v["mult"] for off, v in found.items()}
        from mirofish.forecast import overnight

        cue = overnight.describe(self.nifty, self.spx, as_of) if use_overnight else {"available": False, "shift": 0.0}
        market = sm.simulate_index(self.nifty, as_of, horizon, self.params, mult, ordinary, cue["shift"])
        if kind == "index":
            res = market
        elif kind in ("stock", "sector"):
            series = fpanel.stock_close(self.panel, str(key)) if kind == "stock" else fpanel.sector_close(self.panel, str(key))
            res = sm.simulate_member(market, series, fpanel.index_close(self.panel) if len(fpanel.index_close(self.panel)) else self.nifty,
                                     as_of, self.params, relative_drift, key=f"{kind}:{key}")
            last = pd.Timestamp(res.last_date)
            if (as_of - last).days > 14:
                notes.append(f"{key}: last price is {last.date()}, {(as_of - last).days} days before the as-of date, so the fan starts from stale data")
        else:
            raise ValueError("kind must be index, sector or stock")
        weak = sum(1 for v in found.values() if v.get("weak"))
        if found and weak:
            notes.append(f"{weak} of {len(found)} scheduled situations had no close past match; their widening is damped")
        if cue.get("available"):
            notes.append(f"The next session's centre includes the previous US session (S&P 500 {cue['spx_return'] * 100:+.1f}% on {cue['spx_date']}), a small shift of the first day only.")
        return Fan(kind, str(key or "NIFTY"), as_of, horizon, res, found, ordinary, notes, cue)
