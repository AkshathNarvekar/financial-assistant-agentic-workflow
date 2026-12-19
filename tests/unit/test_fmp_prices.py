"""FMP stable-API provider and the price-fill script - mocked transport, no network."""

from __future__ import annotations

import importlib.util
import logging
import sys
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest
import yaml

from mirofish.core.exceptions import ProviderError
from mirofish.providers import fmp as fmp_mod
from mirofish.providers.cache import FileCache
from mirofish.providers.fmp import FMPAuthError, FMPPlanLimit, FMPProvider

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("refresh_prices_fmp", _ROOT / "scripts" / "refresh_prices_fmp.py")
fill = importlib.util.module_from_spec(_spec)
sys.modules["refresh_prices_fmp"] = fill
_spec.loader.exec_module(fill)

SETTINGS = yaml.safe_load((_ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
KEY = "fmp-test-key-ABCDEF123456"

ROWS_NEWEST_FIRST = [
    {"symbol": "TCS.NS", "date": "2024-03-04", "open": 10, "high": 12, "low": 9, "close": 11, "volume": 500},
    {"symbol": "TCS.NS", "date": "2024-03-01", "open": 9, "high": 11, "low": 8, "close": 10, "volume": 400},
    {"symbol": "TCS.NS", "date": "2024-02-29", "open": 8, "high": 10, "low": 7, "close": 9, "volume": 300},
]


class StubConfig:
    def __init__(self):
        import copy, os
        self.settings = copy.deepcopy(SETTINGS)
        self._os = os

    def get(self, dotted, default=None):
        node = self.settings
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def secret(self, name):
        return self._os.environ.get(name) or None


@pytest.fixture
def provider(monkeypatch, tmp_path):
    monkeypatch.setenv("FMP_API_KEY", KEY)
    monkeypatch.delenv("FMP_BASE_URL", raising=False)
    cache = FileCache(tmp_path / "cache", {"ohlcv": 3600, "fundamentals": 86400})
    monkeypatch.setattr(fmp_mod, "get_cache", lambda *a, **k: cache)
    p = FMPProvider(StubConfig())
    p.sleeps = []

    async def fake_sleep(s):
        p.sleeps.append(s)

    p._sleep = fake_sleep
    return p


def use(provider, handler):
    provider._http_transport = httpx.MockTransport(handler)


# -- endpoints / request shape ------------------------------------------------------
async def test_eod_request_shape_and_parsing(provider):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=ROWS_NEWEST_FIRST)

    use(provider, handler)
    rows = await provider.fetch_eod_rows("TCS", date(2024, 1, 1), date(2024, 3, 1))
    req = seen[0]
    assert req.url.path == "/stable/historical-price-eod/full"
    q = dict(req.url.params)
    assert q["symbol"] == "TCS.NS" and q["from"] == "2024-01-01" and q["to"] == "2024-03-01"
    assert q["apikey"] == KEY
    assert [r["date"] for r in rows] == [date(2024, 2, 29), date(2024, 3, 1)]   # oldest first, `to` enforced
    assert rows[0]["close"] == 9.0


async def test_ohlcv_cached_second_call_makes_no_request(provider):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json=ROWS_NEWEST_FIRST)

    use(provider, handler)
    s1 = await provider.fetch_ohlcv("TCS")
    s2 = await provider.fetch_ohlcv("TCS")
    assert len(calls) == 1 and len(s1.bars) == len(s2.bars) == 3


async def test_profile_and_quote(provider):
    paths = []

    def handler(request):
        paths.append(request.url.path)
        if request.url.path.endswith("/profile"):
            return httpx.Response(200, json=[{"symbol": "TCS.NS", "sector": "Technology", "industry": "IT Services"}])
        return httpx.Response(200, json=[{"symbol": "TCS.NS", "price": 4000.5}])

    use(provider, handler)
    prof = await provider.fetch_profile("TCS")
    assert prof["sector"] == "Technology"
    await provider.fetch_profile("TCS")          # cached
    q = await provider.fetch_quote("TCS")
    assert q["price"] == 4000.5
    assert paths == ["/stable/profile", "/stable/quote"]


async def test_symbol_suffix_not_doubled(provider):
    seen = []
    use(provider, lambda r: (seen.append(dict(r.url.params)), httpx.Response(200, json=[]))[1])
    await provider.fetch_eod_rows("TCS.NS")
    assert seen[0]["symbol"] == "TCS.NS"


# -- plan limits and errors --------------------------------------------------------------
@pytest.mark.parametrize("status,body", [
    (429, "Limit Reach . Please upgrade your plan or visit our documentation"),
    (402, '{"Error Message": "Limit Reach . Please upgrade your plan"}'),
    (200, '{"Error Message": "You exceeded your daily limit; please upgrade"}'),
])
async def test_quota_limit_stops_cleanly_and_fails_fast_after(provider, status, body):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, text=body)

    use(provider, handler)
    with pytest.raises(FMPPlanLimit) as ei:
        await provider.fetch_eod_rows("TCS")
    assert ei.value.scope == "quota" and "limit reached" in str(ei.value).lower()
    with pytest.raises(FMPPlanLimit):
        await provider.fetch_eod_rows("INFY")
    assert len(calls) == 1          # second call never left the process
    assert provider.sleeps == []    # no retry storm on a quota limit


async def test_402_premium_is_restricted_not_quota(provider):
    use(provider, lambda r: httpx.Response(402, text='{"Error Message": "Premium Query Parameter: this endpoint is not available"}'))
    with pytest.raises(FMPPlanLimit) as ei:
        await provider.fetch_eod_rows("TCS")
    assert ei.value.scope == "restricted"
    assert provider.quota_exhausted is None


async def test_plain_429_retries_with_retry_after(provider):
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, text="slow down")
        return httpx.Response(200, json=ROWS_NEWEST_FIRST)

    use(provider, handler)
    rows = await provider.fetch_eod_rows("TCS")
    assert len(rows) == 3 and provider.sleeps == [7.0]


async def test_invalid_key(provider):
    use(provider, lambda r: httpx.Response(401, json={"Error Message": "Invalid API KEY."}))
    with pytest.raises(FMPAuthError):
        await provider.fetch_eod_rows("TCS")


async def test_server_error_then_give_up(provider):
    use(provider, lambda r: httpx.Response(503, text="x"))
    with pytest.raises(ProviderError, match="3 attempts"):
        await provider.fetch_eod_rows("TCS")


async def test_key_not_in_errors_or_logs(provider, caplog):
    caplog.set_level(logging.DEBUG)
    use(provider, lambda r: httpx.Response(404, text=f"not found: https://x/stable/y?apikey={KEY}&symbol=A"))
    with pytest.raises(ProviderError) as ei:
        await provider.fetch_eod_rows("TCS")
    assert KEY not in str(ei.value) and KEY not in caplog.text


async def test_empty_payload_returns_empty_list(provider):
    use(provider, lambda r: httpx.Response(200, json=[]))
    assert await provider.fetch_eod_rows("ZZZ") == []


# -- fill script: planning -----------------------------------------------------------------
def test_plan_missing_excludes_covered_and_orders_by_value():
    universe = [("A.NS", 5.0), ("B.NS", 50.0), ("C.NS", 20.0), ("D.NS", 1.0), ("B.NS", 50.0)]
    assert fill.plan_missing(universe, {"A.NS", "D.NS"}) == ["B.NS", "C.NS"]


def test_rows_to_frame_layout():
    rows = [{"date": date(2024, 3, 1), "open": 9, "high": 11, "low": 8, "close": 10, "volume": 400},
            {"date": date(2024, 2, 29), "open": 8, "high": 10, "low": 7, "close": 9, "volume": 300}]
    df = fill.rows_to_frame(rows)
    assert list(df.columns) == ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    assert df["Date"].is_monotonic_increasing and (df["Adj Close"] == df["Close"]).all()
    assert fill.rows_to_frame([]) is None


# -- fill script: loop ---------------------------------------------------------------------
class FakeProvider:
    def __init__(self, script):
        self.script = script           # symbol -> rows | Exception
        self.requests_made = 0
        self.asked = []

    async def fetch_eod_rows(self, symbol, start, end):
        self.requests_made += 1
        self.asked.append(symbol)
        v = self.script.get(symbol, [])
        if isinstance(v, Exception):
            raise v
        return v


GOOD = [{"date": date(2024, 3, 1), "open": 9, "high": 11, "low": 8, "close": 10, "volume": 400},
        {"date": date(2024, 3, 4), "open": 10, "high": 12, "low": 9, "close": 11, "volume": 500}]


async def test_fill_writes_files_and_resumes(tmp_path):
    prov = FakeProvider({"A.NS": GOOD, "B.NS": []})
    state: dict = {}
    r = await fill.run_fill(prov, ["A.NS", "B.NS"], tmp_path, state, max_requests=10)
    assert r["written"] == 1 and r["empty"] == 1 and r["stop_reason"] == "completed"
    df = pd.read_csv(tmp_path / "A.NS.csv")
    assert list(df.columns) == fill.COLUMNS and len(df) == 2
    # second run: everything already answered, no requests
    prov2 = FakeProvider({})
    r2 = await fill.run_fill(prov2, ["A.NS", "B.NS"], tmp_path, state, max_requests=10)
    assert prov2.asked == [] and r2["skipped_done"] == 2
    # retry-empty re-asks only B
    r3 = await fill.run_fill(prov2, ["A.NS", "B.NS"], tmp_path, state, max_requests=10, retry_empty=True)
    assert prov2.asked == ["B.NS"]


async def test_fill_respects_max_requests(tmp_path):
    prov = FakeProvider({s: GOOD for s in ("A.NS", "B.NS", "C.NS")})
    r = await fill.run_fill(prov, ["A.NS", "B.NS", "C.NS"], tmp_path, {}, max_requests=2)
    assert r["stop_reason"] == "max_requests" and prov.asked == ["A.NS", "B.NS"]


async def test_fill_stops_on_plan_limit(tmp_path):
    prov = FakeProvider({"A.NS": GOOD, "B.NS": FMPPlanLimit("Limit Reach", "quota", 429), "C.NS": GOOD})
    r = await fill.run_fill(prov, ["A.NS", "B.NS", "C.NS"], tmp_path, {}, max_requests=10)
    assert r["stop_reason"] == "plan_limit" and "Limit Reach" in r["message"]
    assert r["written"] == 1 and prov.asked == ["A.NS", "B.NS"]
    assert (tmp_path / "A.NS.csv").is_file() and not (tmp_path / "C.NS.csv").exists()


async def test_fill_skips_restricted_then_stops_after_streak(tmp_path):
    bad = FMPPlanLimit("premium", "restricted", 402)
    syms = [f"S{i}.NS" for i in range(8)]
    prov = FakeProvider({s: bad for s in syms})
    r = await fill.run_fill(prov, syms, tmp_path, {}, max_requests=50)
    assert r["restricted"] == 5 and r["stop_reason"] == "plan_restricted"
    # a good symbol in between resets the streak
    prov2 = FakeProvider({"A.NS": bad, "B.NS": GOOD, "C.NS": bad})
    r2 = await fill.run_fill(prov2, ["A.NS", "B.NS", "C.NS"], tmp_path, {}, max_requests=50)
    assert r2["stop_reason"] == "completed" and r2["restricted"] == 2 and r2["written"] == 1


async def test_fill_auth_error_stops(tmp_path):
    prov = FakeProvider({"A.NS": FMPAuthError("fmp", "bad key", 401)})
    r = await fill.run_fill(prov, ["A.NS", "B.NS"], tmp_path, {}, max_requests=5)
    assert r["stop_reason"] == "auth" and prov.asked == ["A.NS"]


# -- fill script: CLI dry-run ----------------------------------------------------------------
def test_dry_run_makes_no_requests_and_writes_no_prices(tmp_path, monkeypatch, capsys):
    cycle = tmp_path / "cycle"
    cycle.mkdir()
    (cycle / "latest.csv").write_text(
        "ticker,avg_traded_value_cr\nA.NS,10\nB.NS,30\nC.NS,20\n", encoding="utf-8")
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "A.NS.csv").write_text("Date,Close\n", encoding="utf-8")
    ext = tmp_path / "ext"
    monkeypatch.setenv("MARKET_CYCLE_DATA_DIR", str(cycle))
    monkeypatch.setenv("MIROFISH_PANEL_CACHE", str(tmp_path / "nopanel"))
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    report = tmp_path / "report.md"
    rc = fill.main(["--dry-run", "--archive", str(archive), "--ext", str(ext), "--report", str(report),
                    "--max-requests", "1"])
    out = capsys.readouterr().out
    assert rc == 0 and "missing 2" in out and "B.NS, C.NS" in out
    assert not ext.exists()
    assert "dry run" in report.read_text(encoding="utf-8")


def test_live_run_without_key_exits_cleanly(tmp_path, monkeypatch, capsys):
    cycle = tmp_path / "cycle"
    cycle.mkdir()
    (cycle / "latest.csv").write_text("ticker,avg_traded_value_cr\nB.NS,30\n", encoding="utf-8")
    monkeypatch.setenv("MARKET_CYCLE_DATA_DIR", str(cycle))
    monkeypatch.setenv("MIROFISH_PANEL_CACHE", str(tmp_path / "nopanel"))
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    monkeypatch.setattr(fmp_mod, "get_cache", lambda *a, **k: FileCache(tmp_path / "c"))
    # Config loads mirofish/.env at runtime; neutralise it for the test.
    monkeypatch.setattr("mirofish.core.config._load_dotenv", lambda root: None)
    from mirofish.core.config import reset_config_cache
    reset_config_cache()
    rc = fill.main(["--archive", str(tmp_path / "a"), "--ext", str(tmp_path / "e"),
                    "--report", str(tmp_path / "r.md")])
    assert rc == 2 and "FMP_API_KEY" in capsys.readouterr().err
    reset_config_cache()
