"""ForecastEngine: one entry point for index, sector and stock fans with scheduled events built in."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from mirofish.events import situations as sit
from mirofish.forecast.engine import ForecastEngine

DATES = pd.bdate_range("2020-01-01", periods=1300)


def ev_row(date, family):
    return {"star3": True, "family": family, "india_reaction_date": pd.Timestamp(date), "event_id": f"{family}-{date}", "forecast": math.nan,
            "previous": math.nan, "surprise_z": math.nan, "direction": "", "rate_move": math.nan, "released": True}


def make_engine(panel_loader=None, params=None):
    rng = np.random.default_rng(31)
    nifty = pd.Series(10000 * np.exp(np.cumsum(0.0004 + 0.009 * rng.standard_normal(len(DATES)))), index=DATES)
    rows = [ev_row(d, "cpi") for d in DATES[250:1300:7]]
    rows += [ev_row(DATES[-1] + pd.offsets.BDay(3), "fed_rate"), ev_row(DATES[-1] + pd.offsets.BDay(9), "cpi")]   # scheduled, not yet happened
    situations = sit.build_situations(pd.DataFrame(rows), nifty)
    kw = {"params": params} if params else {}
    return ForecastEngine(nifty, situations, panel_loader=panel_loader, **kw), nifty


def fake_panel(nifty):
    rng = np.random.default_rng(32)
    n = len(nifty)
    rm = np.log(nifty).diff().fillna(0.0).to_numpy()
    cols = [50 * np.exp(np.cumsum(1.2 * rm + 0.01 * rng.standard_normal(n))) for _ in range(6)]
    return SimpleNamespace(dates=list(nifty.index.date), close=np.column_stack(cols), bench=nifty.to_numpy(), symbols=[f"S{i}" for i in range(6)],
                           sectors=["Tech"], sector_idx=np.zeros(6, dtype=int), column=lambda s: int(s[1:]))


def test_index_fan_uses_the_scheduled_events_and_the_ordinary_day_factor():
    eng, _ = make_engine()
    fan = eng.fan("index", horizon=21)
    assert fan.as_of == eng.last_session and fan.result.horizon == 21
    assert sorted(fan.events) == [3, 9]                                          # the two scheduled situations, by session offset
    assert fan.result.meta["event_mult"] == {k: v["mult"] for k, v in fan.events.items()} and fan.ordinary_mult <= 1.0
    plain = eng.fan("index", horizon=21, use_events=False)
    assert plain.events == {} and plain.result.meta["default_mult"] == 1.0


def test_stock_and_sector_fans_are_tied_to_the_index_and_report_relative_moves():
    eng, nifty = make_engine(panel_loader=None)
    eng._panel = fake_panel(nifty)
    stock = eng.fan("stock", "S2", horizon=21)
    sector = eng.fan("sector", "Tech", horizon=21)
    assert stock.result.meta["beta"] > 1.0 and stock.result.relative is not None
    assert sector.result.meta["model"] == "member"
    table = stock.summary((1, 5, 21))
    assert list(table.index) == [1, 5, 21] and {"p05", "p50", "p95", "prob_up", "rel_p25", "rel_p75"} <= set(table.columns)


def test_the_panel_is_loaded_once_and_only_when_needed():
    calls = []
    eng, nifty = make_engine(panel_loader=lambda: calls.append(1) or fake_panel(nifty))
    eng.fan("index", horizon=5)
    assert calls == []                                                           # an index fan never touches the panel
    eng.fan("stock", "S1", horizon=5)
    eng.fan("stock", "S3", horizon=5)
    assert calls == [1]


def test_as_of_cannot_be_after_the_last_session_and_bad_inputs_are_refused():
    eng, nifty = make_engine()
    with pytest.raises(ValueError, match="after the last price session"):
        eng.fan("index", as_of=DATES[-1] + pd.Timedelta(days=5))
    with pytest.raises(ValueError, match="kind"):
        eng.fan("bond", "X")
    with pytest.raises(RuntimeError, match="no price panel"):
        eng.fan("stock", "S1")


def test_a_past_as_of_is_replayed_with_only_what_was_known_then():
    eng, _ = make_engine(params=None)
    a = eng.fan("index", horizon=10, as_of=DATES[900])
    assert a.as_of == DATES[900] and a.result.last_date == DATES[900]
    assert a.events and all(1 <= off <= 10 for off in a.events)
    again = eng.fan("index", horizon=10, as_of=DATES[900])
    assert np.array_equal(a.result.quantiles, again.result.quantiles)


def test_a_stale_stock_is_flagged():
    eng, nifty = make_engine()
    panel = fake_panel(nifty)
    panel.close[-40:, 4] = np.nan                                                # no prices for the last 40 sessions
    eng._panel = panel
    fan = eng.fan("stock", "S4", horizon=5)
    assert any("stale" in n for n in fan.notes)
