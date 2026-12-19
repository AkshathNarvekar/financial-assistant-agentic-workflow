"""Candlesticks: open, high and low attached from the raw files, and the charts that draw them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

import mf_candles as cdl  # noqa: E402
import mf_event_charts as ec  # noqa: E402
import mf_forecast_view as fcv  # noqa: E402
from mirofish.forecast import ohlc  # noqa: E402


def _raw(dates, close):
    return pd.DataFrame({"Date": dates, "Open": close * 0.99, "High": close * 1.02, "Low": close * 0.97, "Close": close})


def test_attach_scales_to_pack_close_and_prefers_first_folder(tmp_path):
    ext, arch = tmp_path / "ext", tmp_path / "arch"
    ext.mkdir(), arch.mkdir()
    dates = pd.bdate_range("2024-01-01", periods=5)
    close = np.array([100.0, 101, 102, 103, 104])
    _raw(dates[:3], close[:3]).to_csv(arch / "ABC.NS.csv", index=False)
    _raw(dates[2:], close[2:] * 2).to_csv(ext / "ABC.NS.csv", index=False)   # extension rows are on a different basis
    table = pd.DataFrame({"key": "stock:ABC", "date": dates, "close": close})
    out = ohlc.attach(table, [ext, arch])
    # every candle sits on the pack's own close basis, whichever file it came from
    assert np.allclose(out["high"], close * 1.02) and np.allclose(out["low"], close * 0.97) and np.allclose(out["open"], close * 0.99)
    assert (out["low"] <= out[["open", "close"]].min(axis=1)).all() and (out["high"] >= out[["open", "close"]].max(axis=1)).all()


def test_attach_leaves_unknown_subjects_blank(tmp_path):
    table = pd.DataFrame({"key": ["sector:BANK", "stock:NONE"], "date": pd.to_datetime(["2024-01-01"] * 2), "close": [1.0, 2.0]})
    out = ohlc.attach(table, [tmp_path])
    assert out[["open", "high", "low"]].isna().all().all()
    assert not cdl.has_ohlc(out)


def _hist(n=20):
    d = pd.bdate_range("2024-01-01", periods=n)
    c = 100 + np.arange(n, dtype=float)
    o = c + np.where(np.arange(n) % 2, 1.0, -1.0)
    return pd.DataFrame({"date": d, "open": o, "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c})


def test_price_line_is_green_when_up_red_when_down_and_has_a_hover_guide():
    up = _hist()
    down = up.assign(close=up["close"][::-1].to_numpy())
    assert cdl.trend_colour(up) == cdl.UP and cdl.trend_colour(down) == cdl.DOWN
    lay = cdl.layers(up, "date:T", lambda f: f)
    specs = [c.to_dict() for c in lay]
    assert [s["mark"]["type"] for s in specs] == ["line", "rule", "circle", "point"]
    tips = {t["title"] for t in specs[-1]["encoding"]["tooltip"]}
    assert {"Open", "High", "Low", "Close"} <= tips and "params" in specs[-1]
    a, b = cdl.layers(up, "date:T", lambda f: f), cdl.layers(up, "date:T", lambda f: f)
    assert a[-1].to_dict()["params"][0]["name"] != b[-1].to_dict()["params"][0]["name"]      # two lines in one chart never share a hover name


def _layers(spec):
    out = []
    for lay in spec.get("layer", []):
        out += _layers(lay) if "layer" in lay else [lay]
    return out


def _marks(ch):
    spec = ch.to_dict()
    for c in spec.get("vconcat", [spec]):
        yield from (lay["mark"]["type"] if isinstance(lay["mark"], dict) else lay["mark"] for lay in _layers(c))


def _fan(last, n=10):
    d = pd.bdate_range("2024-02-01", periods=n)
    q = {k: s * np.sqrt(np.arange(1, n + 1)) / 100 for k, s in (("p05", -2), ("p25", -0.7), ("p50", 0), ("p75", 0.7), ("p95", 2))}
    return pd.DataFrame({"session": np.arange(1, n + 1), "date": d, **q})


def test_fan_chart_draws_the_price_line_with_or_without_ohlc():
    h = _hist()
    for d in (h, h[["date", "close"]]):
        spec = fcv.fan_chart(d, _fan(float(h["close"].iloc[-1])), float(h["close"].iloc[-1])).to_dict()
        marks = list(_marks(fcv.fan_chart(d, _fan(float(h["close"].iloc[-1])), float(h["close"].iloc[-1]))))
        assert "bar" not in marks and "circle" in marks and "text" in marks      # no candles; hover dot; last-close label
        assert spec


def test_recent_and_scenario_chart_candles():
    h = _hist().assign(key="index:NIFTY")
    pack = {"history": h}
    r = ec.recent(pack, "index:NIFTY", n=5)
    assert len(r) == 5 and cdl.has_ohlc(r)
    assert ec.recent(pack, "stock:NONE") is None


def test_explain_diagrams_and_charts_build():
    import mf_explain as ex

    for dot in (ex.pipeline_dot(), ex.stock_dot(), ex.test_dot()):
        assert dot.startswith("digraph") and dot.count("{") == dot.count("}")
    v = {"event_effect": {"21": {"2019-2022": {"situations": 10, "d_ic_t_non_overlapping": -0.5}, "2023-now": {"situations": 9, "d_ic_t_non_overlapping": 1.2}}},
         "calibration": {"5": {"sector": {"coverage_50": 0.5, "coverage_90": 0.88}}}}
    assert ex.evidence_chart(v) is not None and ex.sector_chart(v) is not None
    rates = {"index": {"21": {"n": 10, "inside_50": 0.5, "inside_90": 0.9, "events": 10}}}
    assert len(ex.replay_frame(rates)) == 2 and ex.replay_chart(rates) is not None
    assert ex.evidence_chart({}) is None and ex.replay_chart({}) is None


def test_scenario_chart_draws_recent_prices_before_the_ranges():
    h = _hist(10)
    d = pd.bdate_range(h["date"].iloc[-1] + pd.Timedelta(days=1), periods=5)
    q = pd.DataFrame({"session": range(1, 6), "p05": -0.02, "p25": -0.01, "p50": 0.0, "p75": 0.01, "p95": 0.02})
    spec = ec.scenario_chart(q, q, dict(zip(range(1, 6), d)), 110.0, hist=h).to_dict()
    names = [q["name"] for lay in _layers(spec) for q in lay.get("params", [])] + [q["name"] for q in spec.get("params", [])]
    assert len(names) == len(set(names)) >= 2          # pan-and-zoom plus hover, never a duplicate (a duplicate blanks the chart)
    assert "circle" in [lay["mark"]["type"] if isinstance(lay["mark"], dict) else lay["mark"] for lay in _layers(spec)]


def test_quote_header_numbers_match_a_quote_page():
    import mf_testdate as td

    d = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=300), "close": np.linspace(100, 130, 300)})
    d["open"], d["high"], d["low"] = d["close"] - 1, d["close"] + 2, d["close"] - 3
    q = td.quote(d, d["date"].iloc[-1])
    assert q["close"] == d["close"].iloc[-1] and q["prev"] == d["close"].iloc[-2]
    assert abs(q["change"] - (q["close"] - q["prev"])) < 1e-9 and abs(q["pct"] - (q["close"] / q["prev"] - 1)) < 1e-12
    yr = d[d["date"] > d["date"].iloc[-1] - pd.Timedelta(days=365)]
    assert q["wk52_high"] == yr["high"].max() and q["wk52_low"] == yr["low"].min()
    closes = td.quote(d[["date", "close"]], d["date"].iloc[-1])          # a sector basket: closes only, no open, high or low
    assert closes["open"] is None and closes["wk52_high"] == yr["close"].max()
    assert td.quote(d, d["date"].iloc[0]) is None                         # needs a previous close


def test_range_ahead_and_related_markets():
    import mf_testdate as td

    fans = pd.DataFrame({"key": "index:NIFTY", "session": [1, 2, 5, 21], "p05": [-0.02, -0.03, -0.04, -0.08], "p25": -0.01, "p75": 0.01, "p95": [0.02, 0.03, 0.04, 0.08]})
    a = td.range_ahead(fans, "index:NIFTY", 100.0)
    assert list(a["Horizon"]) == ["Next day", "1 week", "1 month"]                 # only standard horizons that exist (no 3 months here)
    assert a.loc[1, "p05"] == 96.0 and a.loc[1, "p95"] == 104.0
    d = pd.bdate_range("2024-01-01", periods=3)
    glob = pd.DataFrame({"date": list(d) * 2, "symbol": ["^GSPC"] * 3 + ["^VIX"] * 3, "name": "x", "close": [100, 101, 102, 20, 22, 99]})
    nifty = pd.DataFrame({"date": d, "close": [10.0, 10.0, 11.0]})
    r = dict((n, (v, c)) for n, v, c in td.related_markets(glob, d[1], nifty))
    assert r["Nifty 50"] == (10.0, 0.0) and r["S&P 500"][0] == 101 and abs(r["US VIX"][1] - 0.1) < 1e-12   # no peeking past the date
    assert "India VIX" not in r
    assert td.related_markets(None, d[2]) == []


def test_scenario_bands_start_at_the_last_close():
    q = pd.DataFrame({"session": [1], "p05": -0.02, "p25": -0.01, "p50": 0.0, "p75": 0.01, "p95": 0.02})
    start = pd.Timestamp("2024-01-05")
    f = ec.scenario_frame(q, q, {1: pd.Timestamp("2024-01-08")}, 100.0, start)
    assert len(f) == 4 and (f[f["date"] == start][["p05", "p95"]] == 100.0).all().all()


def test_stock_label_is_searchable_by_short_name_sector_and_nifty_tag():
    row = pd.Series({"kind": "stock", "symbol": "SBIN", "name": "State Bank of India", "sector": "Financial Services", "nifty50": True})
    lab = fcv.stock_label(row)
    for term in ("State Bank of India", "SBIN", "SBI", "Financial Services", "Nifty 50"):
        assert term in lab
    plain = fcv.stock_label(pd.Series({"kind": "stock", "symbol": "XYZ", "name": "Xyz Ltd", "sector": None, "nifty50": False}))
    assert plain == "Xyz Ltd (XYZ)"
