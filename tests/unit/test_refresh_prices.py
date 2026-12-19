"""Offline tests for scripts/refresh_prices.py (pure functions, fake data, no network)."""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "refresh_prices.py"
_spec = importlib.util.spec_from_file_location("refresh_prices", _SCRIPT)
rp = importlib.util.module_from_spec(_spec)
sys.modules["refresh_prices"] = rp
_spec.loader.exec_module(rp)


def _frame(dates, closes, **extra):
    df = pd.DataFrame({"Date": dates, "Open": closes, "High": closes, "Low": closes,
                       "Close": closes, "Adj Close": closes, "Volume": 100})
    for k, v in extra.items():
        df[k] = v
    return df


WINDOW = ["2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06"]


# --- batching ---------------------------------------------------------------
def test_chunked_sizes_and_order():
    assert rp.chunked(list("abcdefg"), 3) == [["a", "b", "c"], ["d", "e", "f"], ["g"]]
    assert rp.chunked([], 3) == []
    assert rp.chunked(["a"], 10) == [["a"]]


def test_chunked_rejects_bad_size():
    with pytest.raises(ValueError):
        rp.chunked([1, 2], 0)


def test_stem_yahoo_mapping():
    assert rp.stem_to_yahoo("_NSEI") == "^NSEI"
    assert rp.stem_to_yahoo("TCS.NS") == "TCS.NS"
    assert rp.yahoo_to_stem("^NSEI") == "_NSEI"


# --- column normalisation ------------------------------------------------------
def test_normalise_yahoo_style_frame():
    idx = pd.DatetimeIndex(["2024-02-02", "2024-02-01", "2024-02-01"]).tz_localize("Asia/Kolkata")
    raw = pd.DataFrame({"Close": [11.0, 10.0, 10.5], "Open": [1, 1, 1], "High": [1, 1, 1],
                        "Low": [1, 1, 1], "Volume": [5, 6, 7]}, index=idx)
    out = rp.normalise_frame(raw)
    assert list(out.columns) == rp.COLUMNS
    assert out["Date"].tolist() == [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-02")]
    assert out["Close"].tolist() == [10.5, 11.0]            # duplicate date keeps last
    assert out["Adj Close"].tolist() == [10.5, 11.0]        # missing Adj Close falls back to Close


def test_normalise_drops_bad_rows_and_handles_empty():
    raw = pd.DataFrame({"Close": [np.nan, 0.0, -1.0, 5.0]},
                       index=pd.date_range("2024-02-01", periods=4))
    out = rp.normalise_frame(raw)
    assert len(out) == 1 and out["Close"].iloc[0] == 5.0
    assert rp.normalise_frame(None) is None
    assert rp.normalise_frame(pd.DataFrame()) is None
    assert rp.normalise_frame(pd.DataFrame({"Close": [np.nan]}, index=pd.date_range("2024-02-01", periods=1))) is None


def test_extract_symbol_from_multiindex_batch():
    idx = pd.date_range("2024-02-01", periods=2)
    cols = pd.MultiIndex.from_product([["AAA.NS", "BBB.NS"], ["Open", "High", "Low", "Close", "Adj Close", "Volume"]])
    data = np.array([[1, 1, 1, 10, 10, 5, 2, 2, 2, np.nan, np.nan, np.nan],
                     [1, 1, 1, 11, 11, 6, 2, 2, 2, np.nan, np.nan, np.nan]], dtype=float)
    batch = pd.DataFrame(data, index=idx, columns=cols)
    a = rp.extract_symbol(batch, "AAA.NS", 2)
    assert a["Close"].tolist() == [10.0, 11.0]
    assert rp.extract_symbol(batch, "BBB.NS", 2) is None      # all-NaN column: no data
    assert rp.extract_symbol(batch, "CCC.NS", 2) is None
    assert rp.extract_symbol(None, "AAA.NS", 1) is None


# --- overlap check ---------------------------------------------------------------
def test_overlap_agrees_on_different_levels():
    a = _frame(WINDOW, [100.0, 102.0, 101.0, 103.0])
    e = _frame(WINDOW, [50.0, 51.0, 50.5, 51.5])             # 2:1 split-adjusted: same returns
    r = rp.overlap_check(a, e)
    assert r["status"] == "ok" and r["n_returns"] == 3
    assert r["max_abs_diff"] < 1e-9
    assert r["basis_shift"] is True and r["level_ratio"] == pytest.approx(0.5)


def test_overlap_same_basis_not_flagged():
    a = _frame(WINDOW, [100.0, 102.0, 101.0, 103.0])
    r = rp.overlap_check(a, a.copy())
    assert r["status"] == "ok" and not r["basis_shift"] and r["level_ratio"] == pytest.approx(1.0)


def test_overlap_flags_return_mismatch():
    a = _frame(WINDOW, [100.0, 102.0, 101.0, 103.0])
    e = _frame(WINDOW, [100.0, 102.0, 106.0, 108.0])         # +4.95% vs -0.98% on 2024-02-05
    r = rp.overlap_check(a, e)
    assert r["status"] == "mismatch"
    assert "2024-02-05" in r["bad_dates"]
    assert r["max_abs_diff"] > 0.005


def test_overlap_ignores_dates_outside_window_and_handles_no_overlap():
    a = _frame(["2024-01-30", "2024-01-31"], [1.0, 2.0])
    e = _frame(["2024-03-01", "2024-03-02"], [1.0, 2.0])
    r = rp.overlap_check(a, e)
    assert r["status"] == "no_overlap" and r["n_common"] == 0 and r["level_ratio"] is None
    assert rp.overlap_check(None, e)["status"] == "no_overlap"


def test_overlap_single_common_date_gives_ratio_only():
    a = _frame(["2024-02-01", "2024-02-02"], [100.0, 101.0])
    e = _frame(["2024-02-02", "2024-02-05"], [101.0, 102.0])
    r = rp.overlap_check(a, e)
    assert r["status"] == "no_overlap" and r["n_common"] == 1
    assert r["level_ratio"] == pytest.approx(1.0)


def test_overlap_uses_common_dates_only():
    a = _frame(WINDOW, [100.0, 102.0, 101.0, 103.0])
    e = _frame([WINDOW[0], WINDOW[2], WINDOW[3]], [100.0, 101.0, 103.0])   # missing 02-02
    r = rp.overlap_check(a, e)
    assert r["n_common"] == 3 and r["status"] == "ok"


# --- planning and summaries -----------------------------------------------------
def test_plan_symbols_splits_recent_and_full():
    nifty = [{"symbol": "TCS.NS"}, {"symbol": "JIOFIN.NS"}, {"symbol": "ETERNAL.NS"}]
    plan = rp.plan_symbols(
        nifty, ["TCS.NS", "ZOMATO.NS", "_NSEI"],
        universe_rows=[("NEW1.NS", 900.0), ("TCS.NS", 800.0), ("PANEL.NS", 700.0), ("NEW2.NS", 5.0)],
        covered_extra=["PANEL.NS"], top_n=3)
    assert plan["recent"] == ["^NSEI", "TCS.NS", "ZOMATO.NS"] or set(plan["recent"]) == {"^NSEI", "TCS.NS", "ZOMATO.NS"}
    assert plan["full"] == ["JIOFIN.NS", "ETERNAL.NS", "NEW1.NS"]   # NEW2 is beyond top 3; PANEL covered


def test_last_date_buckets():
    out = rp.last_date_buckets({"A": "2026-11-12", "B": "2026-11-12", "C": "2025-01-01"}, date(2026, 11, 12))
    assert out["counts"] == {"2026-11-12": 2, "2025-01-01": 1}
    assert out["stale"] == [("C", "2025-01-01")]


# --- fetch_batch retry logic with a fake downloader ---------------------------------
def _batch(tickers_with_close):
    idx = pd.date_range("2024-02-01", periods=2)
    parts = {}
    for t, c in tickers_with_close.items():
        for col in ("Open", "High", "Low", "Close", "Adj Close", "Volume"):
            parts[(t, col)] = [c, c + 1] if c is not None else [np.nan, np.nan]
    return pd.DataFrame(parts, index=idx)


def test_fetch_batch_retries_then_succeeds():
    calls = {"n": 0}
    waits: list[float] = []

    def downloader(tickers, start, end):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return _batch({t: 10.0 for t in tickers})

    frames, bad = rp.fetch_batch(["A.NS", "B.NS"], "2024-02-01", None, retries=3, backoff=1.0,
                                 downloader=downloader, sleep=waits.append)
    assert set(frames) == {"A.NS", "B.NS"} and bad == {}
    assert waits == [1.0]                                    # one back-off before the retry


def test_fetch_batch_logs_failures_and_retries_missing_singly():
    def downloader(tickers, start, end):
        return _batch({t: (None if t == "DEAD.NS" else 10.0) for t in tickers})

    frames, bad = rp.fetch_batch(["A.NS", "DEAD.NS"], "2024-02-01", None,
                                 downloader=downloader, sleep=lambda s: None)
    assert set(frames) == {"A.NS"}
    assert bad == {"DEAD.NS": "no data returned"}


def test_fetch_batch_gives_up_after_retries():
    def downloader(tickers, start, end):
        raise ConnectionError("down")

    frames, bad = rp.fetch_batch(["A.NS"], "2024-02-01", None, retries=2, backoff=0.1,
                                 downloader=downloader, sleep=lambda s: None)
    assert frames == {} and "ConnectionError" in bad["A.NS"]


def test_the_delisted_list_loads_and_a_missing_file_means_none(tmp_path):
    from pathlib import Path

    d = rp.load_delisted(Path(__file__).resolve().parents[2] / "config" / "delisted_symbols.yaml")
    assert "ZOMATO.NS" in d and "TATAMOTORS.NS" in d and len(d) >= 20
    assert rp.load_delisted(tmp_path / "nope.yaml") == {}
