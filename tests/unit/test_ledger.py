"""Forward ledger: hash chain, forward-only rule, idempotence and scoring (docs/forward_ledger.md)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mirofish.forecast import ledger as lg

AS_OF = pd.Timestamp("2026-11-17")


def _prices():
    idx = pd.bdate_range("2025-01-01", "2026-11-17")
    rng = np.random.default_rng(0)
    s = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx)
    return s


def _pack(last):
    subjects = pd.DataFrame({"key": ["index:NIFTY", "stock:AAA"], "kind": ["index", "stock"], "last_close": [last, last], "max_session": [63, 63]})
    rows = []
    for k in subjects["key"]:
        for h in (1, 5, 21, 63):
            w = 0.01 * np.sqrt(h)
            rows.append({"key": k, "session": h, "p05": -1.64 * w, "p25": -0.67 * w, "p50": 0.0, "p75": 0.67 * w, "p95": 1.64 * w})
    return {"subjects": subjects, "fans": pd.DataFrame(rows)}


def _entries(series, as_of=AS_OF, vix=None):
    return lg.make_entries(_pack(float(series.iloc[-1])), lambda k: series, vix, as_of, model={"v": 1}, now=pd.Timestamp("2026-11-18").to_pydatetime())


def test_append_chains_hashes_and_verifies(tmp_path):
    s = _prices()
    p = tmp_path / "l.jsonl"
    res = lg.append(p, _entries(s), s.index[-1])
    assert res["added"] == 2
    e = lg.read(p)
    assert e[0]["prev_hash"] == lg.GENESIS and e[1]["prev_hash"] == e[0]["entry_hash"]
    assert lg.verify(e)[0] and lg.head_hash(e) == res["head"]


def test_editing_or_removing_a_line_is_detected(tmp_path):
    s = _prices()
    p = tmp_path / "l.jsonl"
    lg.append(p, _entries(s), s.index[-1])
    lines = p.read_text(encoding="utf-8").splitlines()
    bad = json.loads(lines[0]); bad["horizons"]["1"]["q"][0] = -0.5
    p.write_text(json.dumps(bad) + "\n" + lines[1] + "\n", encoding="utf-8")
    assert not lg.verify(lg.read(p))[0]
    p.write_text(lines[1] + "\n", encoding="utf-8")                      # first line removed
    assert not lg.verify(lg.read(p))[0]
    with pytest.raises(lg.LedgerError):
        lg.append(p, _entries(s), s.index[-1])                           # a broken ledger refuses new lines


def test_forward_only_and_no_duplicates(tmp_path):
    s = _prices()
    p = tmp_path / "l.jsonl"
    with pytest.raises(lg.LedgerError):
        lg.append(p, _entries(s, as_of=pd.Timestamp("2026-11-10")), s.index[-1])   # a past date is hindsight
    assert lg.append(p, _entries(s), s.index[-1])["added"] == 2
    again = lg.append(p, _entries(s), s.index[-1])
    assert again["added"] == 0 and again["skipped_existing"] == 2


def test_baselines_use_only_data_up_to_the_as_of_date():
    s = _prices()
    a = _entries(s)[0]["horizons"]["5"]["base"]["normal63"]
    future = s.copy()
    future.loc[AS_OF + pd.Timedelta(days=1)] = s.iloc[-1] * 3        # a later price must not change an earlier baseline
    b = lg.make_entries(_pack(float(s.iloc[-1])), lambda k: future, None, AS_OF)[0]["horizons"]["5"]["base"]["normal63"]
    assert a == b


def test_index_gets_extra_baselines_and_stocks_do_not():
    s = _prices()
    e = lg.make_entries(_pack(float(s.iloc[-1])), lambda k: s, pd.Series(16.0, index=s.index), AS_OF)
    idx = next(x for x in e if x["kind"] == "index")["horizons"]["1"]["base"]
    stk = next(x for x in e if x["kind"] == "stock")["horizons"]["1"]["base"]
    assert set(idx) == {"normal63", "ewma_normal", "india_vix"} and set(stk) == {"normal63"}


def test_scoring_resolves_only_matured_horizons_and_matches_hand_calculation(tmp_path):
    s = _prices()
    entries = lg.make_entries(_pack(float(s.iloc[-1])), lambda k: s, None, AS_OF)
    # extend the series: 6 more sessions after the as-of date
    fut_idx = pd.bdate_range(AS_OF + pd.Timedelta(days=1), periods=6)
    longer = pd.concat([s, pd.Series(float(s.iloc[-1]) * np.linspace(1.002, 1.012, 6), index=fut_idx)])
    sc = lg.score(entries, lambda k: longer)
    assert set(sc["h"]) == {1, 5}                                     # 21 and 63 have not matured
    r1 = sc[(sc["key"] == "index:NIFTY") & (sc["h"] == 1)].iloc[0]
    assert r1["realised"] == pytest.approx(longer.iloc[len(s)] / longer.iloc[len(s) - 1] - 1, abs=1e-6)
    q = entries[0]["horizons"]["1"]["q"]
    y = r1["realised"]
    expected = np.mean([max(p * (y - v), (p - 1) * (y - v)) for p, v in zip(lg.QLEVELS, q)])
    assert r1["pinball"] == pytest.approx(expected)
    assert r1["in50"] == (q[1] <= y <= q[3]) and r1["in90"] == (q[0] <= y <= q[4])


def test_summary_hides_numbers_below_the_floor_and_shows_them_above():
    entries = [{"as_of": "2026-11-17", "id": "x", "key": "k", "kind": "index", "entry_hash": lg.GENESIS, "prev_hash": lg.GENESIS, "horizons": {}}]
    few = pd.DataFrame({"kind": ["index"] * 5, "h": [1] * 5, "in50": [True] * 5, "in90": [True] * 5, "pinball": [0.1] * 5, "pinball_normal63": [0.2] * 5,
                        "target_date": ["2026-11-18"] * 5})
    cell = lg.summarise(entries, few)["cells"]["index|1"]
    assert cell["n"] == 5 and not cell["ready"] and "coverage_90" not in cell
    many = pd.concat([few] * 8, ignore_index=True)
    c2 = lg.summarise(entries, many)["cells"]["index|1"]
    assert c2["ready"] and c2["coverage_90"] == 1.0 and c2["skill_vs_normal63"] == pytest.approx(0.5)
    assert len(lg.timeline(many)) == 40
