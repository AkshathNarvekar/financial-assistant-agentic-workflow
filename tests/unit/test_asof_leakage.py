"""Point-in-time guarantees for Layer 1.

Every test here is offline: providers are replaced with fixed fake payloads that
deliberately contain post-`as_of` rows ("the vendor returned everything it has"),
and the assertions prove that nothing dated after `as_of` survives into agent
output, that live-snapshot-only sources degrade to MISSING for an old `as_of`,
and that the EPS surprise no longer explodes on near-zero estimates.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone

import pytest

from mirofish.agents.layer1_data.corporate_events_agent import CorporateEventsAgent
from mirofish.agents.layer1_data.macro_data_agent import MacroDataAgent
from mirofish.agents.layer1_data.market_data_agent import MarketDataAgent
from mirofish.agents.layer1_data.news_sentiment_agent import NewsSentimentAgent
from mirofish.contracts.base import DataQuality
from mirofish.contracts.events import CorporateEvent, CorporateEventsOutput, EventType
from mirofish.contracts.market import MarketDataOutput, OHLCVBar, SymbolSeries
from mirofish.contracts.news import NewsArticle
from mirofish.core.context import RunContext
from mirofish.core.exceptions import ProviderError, ProviderUnavailable
from mirofish.providers import (
    FMPProvider,
    LocalHistoryProvider,
    MOSPIProvider,
    NewsRSSProvider,
    NSEProvider,
    RBIProvider,
    pit,
)
from mirofish.providers.cache import FileCache

OLD = date(2021, 6, 1)   # far enough in the past that every live window is closed


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def isolated_cache(monkeypatch, tmp_path):
    """Providers must never read/write the real on-disk cache in tests."""
    cache = FileCache(tmp_path / "cache", {})
    monkeypatch.setattr("mirofish.providers.fmp.get_cache", lambda *a, **k: cache)
    monkeypatch.setattr("mirofish.providers.nse.get_cache", lambda *a, **k: cache)
    return cache


def _ctx(config, as_of, offline):
    return RunContext(as_of=as_of, offline=offline, config=config)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class TestLiveWindow:
    def test_window_boundaries(self):
        now = date(2026, 10, 21)
        assert pit.is_live_as_of(now, 3, now)
        assert pit.is_live_as_of(now - timedelta(days=3), 3, now)
        assert not pit.is_live_as_of(now - timedelta(days=4), 3, now)
        assert not pit.is_live_as_of(OLD, 3, now)

    def test_default_window_is_three_days(self):
        assert pit.DEFAULT_LIVE_WINDOW_DAYS == 3
        assert pit.live_window_days(None, None) == 3
        assert pit.live_window_days(None, {"live_window_days": 7}) == 7


# ---------------------------------------------------------------------------
# repo-rate static table
# ---------------------------------------------------------------------------
class TestRepoRate:
    @pytest.fixture(autouse=True)
    def _no_network(self, monkeypatch):
        async def boom(self, *a, **k):
            raise ProviderError("rbi", "offline test")

        monkeypatch.setattr(RBIProvider, "get_json", boom)

    def test_static_table_filtered_by_as_of(self, config):
        series = run(RBIProvider(config).fetch_repo_rate(OLD))
        assert series.source == "rbi_static_table"
        assert all(p.d <= OLD for p in series.points)
        assert series.latest_value == 4.00          # not today's 6.5

    def test_before_first_table_entry_is_empty_not_latest(self, config):
        series = run(RBIProvider(config).fetch_repo_rate(date(2019, 1, 1)))
        assert series.points == []

    def test_api_payload_is_filtered_too(self, config, monkeypatch):
        async def payload(self, *a, **k):
            return [
                {"date": "2021-01-01", "value": 4.0},
                {"date": "2022-05-04", "value": 4.4},   # after OLD
            ]

        monkeypatch.setattr(RBIProvider, "get_json", payload)
        series = run(RBIProvider(config).fetch_repo_rate(OLD))
        assert series.source == "rbi_api"
        assert [p.d for p in series.points] == [date(2021, 1, 1)]


# ---------------------------------------------------------------------------
# macro agent, live path with a vendor that returns everything it has
# ---------------------------------------------------------------------------
FX_ROWS = [  # FMP is newest-first and ignores `to`
    {"date": "2021-08-09", "close": 74.5},
    {"date": "2021-06-01", "close": 73.1},
    {"date": "2021-05-31", "close": 72.9},
    {"date": "2026-10-20", "close": 95.2},
]
CPI_PAYLOAD = [
    {"date": "2021-03-01", "value": 5.5},
    {"date": "2021-04-01", "value": 4.2},
    {"date": "2021-05-01", "value": 6.3},      # published mid-June: unknown on 1 Jun
    {"date": "2026-08-01", "value": 3.0},
]


class TestMacroAgentLive:
    @pytest.fixture(autouse=True)
    def _fake_vendors(self, monkeypatch, isolated_cache):
        async def rbi_fail(self, *a, **k):
            raise ProviderError("rbi", "offline test")

        async def mospi_ok(self, *a, **k):
            return CPI_PAYLOAD

        async def fmp_get(self, path, params=None):
            return {"historical": FX_ROWS}

        monkeypatch.setattr(RBIProvider, "get_json", rbi_fail)
        monkeypatch.setattr(MOSPIProvider, "get_json", mospi_ok)
        monkeypatch.setattr(FMPProvider, "_get", fmp_get)
        monkeypatch.setattr(FMPProvider, "available", property(lambda self: True))

    def test_no_point_after_as_of_and_headlines_from_filtered_data(self, config):
        agent = MacroDataAgent(config)
        out = run(agent.run(_ctx(config, OLD, offline=False)))

        assert out.series, "expected series to be produced"
        for sid, series in out.series.items():
            assert series.points, sid
            assert all(p.d <= OLD for p in series.points), (
                f"{sid} leaked: {[p.d for p in series.points if p.d > OLD]}"
            )

        assert out.repo_rate == 4.00                    # was 6.5 (present-day)
        assert out.usdinr == 73.1                       # was 95.2 (present-day)
        assert out.usdinr == out.series["usdinr"].points[-1].value
        assert out.rate_cycle == "ON_HOLD"
        assert max(p.d for p in out.series["usdinr"].points) == OLD

    def test_cpi_respects_publication_lag(self, config):
        out = run(MacroDataAgent(config).run(_ctx(config, OLD, offline=False)))
        cpi_dates = [p.d for p in out.series["cpi_yoy"].points]
        assert date(2021, 5, 1) not in cpi_dates        # not yet published
        assert date(2021, 4, 1) in cpi_dates
        assert out.cpi_yoy == 4.2

    def test_stale_static_table_is_flagged(self, config):
        out = run(MacroDataAgent(config).run(_ctx(config, date(2025, 1, 1), offline=False)))
        assert any("static table" in w for w in out.warnings)

    def test_offline_synthetic_macro_not_dated_after_as_of(self, config):
        out = run(MacroDataAgent(config).run(_ctx(config, OLD, offline=True)))
        assert out.quality == DataQuality.SYNTHETIC
        assert all(p.d <= OLD for s in out.series.values() for p in s.points)


# ---------------------------------------------------------------------------
# market data
# ---------------------------------------------------------------------------
def _bars(symbol, start, n):
    return [
        OHLCVBar(symbol=symbol, d=start + timedelta(days=i),
                 open=100, high=101, low=99, close=100 + i)
        for i in range(n)
    ]


class _FakeLocal:
    available = True

    def fetch_ohlcv(self, symbol, start=None, end=None):
        # ignores `end` on purpose - simulates a stale cache / careless vendor
        return SymbolSeries(symbol=symbol, bars=_bars(symbol, date(2021, 1, 1), 300))


class TestMarketData:
    def test_gather_clips_bars_after_as_of(self, config):
        agent = MarketDataAgent(config)
        got = run(agent._gather(["AAA"], date(2020, 1, 1), OLD, _FakeLocal(), None))
        bars = got["AAA"].bars
        assert bars and all(b.d <= OLD for b in bars)
        assert bars[-1].d == OLD

    def test_vix_missing_for_old_as_of_and_nse_not_called(self, config, monkeypatch):
        async def must_not_run(self, *a, **k):
            raise AssertionError("NSE live snapshot used for a historical as_of")

        monkeypatch.setattr(NSEProvider, "_get", must_not_run)
        agent = MarketDataAgent(config)
        out = MarketDataOutput(
            agent_name=agent.name, agent_id=agent.agent_id, as_of=OLD, benchmark="X"
        )
        run(agent._attach_vix(out, _ctx(config, OLD, offline=False)))
        assert out.india_vix is None and out.india_vix_change_pct is None
        assert any("India VIX unavailable" in w for w in out.warnings)

    def test_nse_snapshot_endpoints_refuse_old_as_of(self, config, monkeypatch, isolated_cache):
        async def must_not_run(self, *a, **k):
            raise AssertionError("network touched")

        monkeypatch.setattr(NSEProvider, "_get", must_not_run)
        nse = NSEProvider(config)
        assert run(nse.fetch_india_vix(OLD)) is None
        assert run(nse.fetch_all_indices(OLD)) == []
        assert run(nse.fetch_advance_decline(OLD)) is None
        assert run(nse.fetch_fii_dii_activity(OLD)) is None
        assert run(nse.fetch_index_constituents("NIFTY 50", OLD)) == []
        assert run(nse.fetch_corporate_announcements(as_of=OLD)) == []

    def test_local_history_never_returns_bars_after_end(self, config, tmp_path):
        rows = ["date,close"] + [
            f"{(date(2021, 5, 1) + timedelta(days=i)).isoformat()},{100 + i}"
            for i in range(90)
        ]
        (tmp_path / "ZZZ.csv").write_text("\n".join(rows), encoding="utf-8")
        local = LocalHistoryProvider(config)
        local.root = tmp_path
        local._index = None
        series = local.fetch_ohlcv("ZZZ", date(2021, 1, 1), OLD)
        assert series and all(b.d <= OLD for b in series.bars)
        assert series.bars[-1].d == OLD


# ---------------------------------------------------------------------------
# corporate events + EPS surprise
# ---------------------------------------------------------------------------
class TestEpsSurprise:
    def test_naive_definition_explodes_robust_does_not(self):
        e = CorporateEvent(
            symbol="X", event_type=EventType.EARNINGS, event_date=OLD,
            eps_actual=-1.0, eps_estimate=0.01,
        )
        naive = (e.eps_actual - e.eps_estimate) / abs(e.eps_estimate) * 100.0
        assert naive == pytest.approx(-10100.0)                  # the old behaviour
        assert e.eps_surprise_pct is None                        # the contract property is robust now
        assert pit.robust_eps_surprise_pct(-1.0, 0.01) is None   # skipped: no base

    def test_sign_and_cap(self):
        f = pit.robust_eps_surprise_pct
        assert f(11.0, 10.0) == pytest.approx(10.0)
        assert f(8.0, 10.0) == pytest.approx(-20.0)
        assert f(-1.0, -2.0) == pytest.approx(50.0)     # smaller loss than expected = beat
        assert f(-5.0, 0.5) == -100.0                   # capped, not -1100
        assert f(5.0, 0.5) == 100.0
        assert f(None, 1.0) is None and f(1.0, None) is None
        assert f(float("nan"), 1.0) is None

    def test_aggregate_is_bounded_and_counts_use_robust_values(self, config):
        agent = CorporateEventsAgent(config)
        specs = [  # (actual, estimate)
            (-1.0, 0.01),     # skipped: near-zero estimate
            (11.0, 10.0),     # +10
            (-1.0, -2.0),     # +50
            (10.0, 20.0),     # -50
            (-5.0, 0.5),      # -1100 raw -> capped -100
        ]
        out = CorporateEventsOutput(
            agent_name=agent.name, agent_id=agent.agent_id, as_of=OLD
        )
        out.events = agent._point_in_time(
            out,
            [
                CorporateEvent(
                    symbol=f"S{i}", event_type=EventType.EARNINGS,
                    event_date=OLD - timedelta(days=10 + i),
                    eps_actual=a, eps_estimate=e,
                )
                for i, (a, e) in enumerate(specs)
            ],
            OLD,
        )
        agent._summarise(out)
        assert out.aggregate_surprise_pct == pytest.approx((10 + 50 - 50 - 100) / 4)
        assert out.recent_beats == 2 and out.recent_misses == 2
        assert -100.0 <= out.aggregate_surprise_pct <= 100.0
        # the raw mean would have been ~ -2,000%
        raw = [
            (ev.eps_actual - ev.eps_estimate) / abs(ev.eps_estimate) * 100.0
            for ev in out.events
            if ev.eps_actual is not None and ev.eps_estimate
        ]
        assert min(raw) == pytest.approx(-1100.0)
        assert any("ignored" in w for w in out.warnings)


EARN_ROWS = [
    {"symbol": "AAA.NS", "date": "2021-05-20", "eps": 11.0, "epsEstimated": 10.0},
    {"symbol": "BBB.NS", "date": "2021-05-25", "eps": -1.0, "epsEstimated": 0.01},
    {"symbol": "CCC.NS", "date": "2021-06-20", "eps": 99.0, "epsEstimated": 10.0},   # after
    {"symbol": "DDD.NS", "date": "2026-08-01", "eps": 5.0, "epsEstimated": 4.0},     # after
]
DIV_ROWS = {"historical": [
    {"date": "2021-05-10", "dividend": 2.0},
    {"date": "2021-07-10", "dividend": 3.0},    # after
    {"date": "2026-01-10", "dividend": 9.0},    # after
]}


class TestCorporateEventsAgent:
    @pytest.fixture(autouse=True)
    def _fake_fmp(self, monkeypatch, isolated_cache):
        self.calendar_calls = []

        async def fmp_get(self_, path, params=None):
            if "earning_calendar" in path:
                self.calendar_calls.append(params)
                return EARN_ROWS
            if "stock_dividend" in path:
                return DIV_ROWS
            if "stock_split" in path:
                return {"historical": [{"date": "2021-09-01", "numerator": 2, "denominator": 1}]}
            return {}

        async def nse_must_not_run(self_, *a, **k):
            raise AssertionError("NSE announcements used for a historical as_of")

        monkeypatch.setattr(FMPProvider, "_get", fmp_get)
        monkeypatch.setattr(FMPProvider, "available", property(lambda self: True))
        monkeypatch.setattr(NSEProvider, "_get", nse_must_not_run)

    def test_no_event_after_as_of_and_future_figures_blanked(self, config):
        out = run(CorporateEventsAgent(config).run(_ctx(config, OLD, offline=False)))
        assert out.events
        assert all(e.event_date <= OLD for e in out.events), [
            (e.symbol, e.event_type.value, e.event_date) for e in out.events
            if e.event_date > OLD
        ]
        assert all(not e.is_upcoming for e in out.events)
        assert out.upcoming_earnings_count == 0
        # calendar was only asked up to as_of for a historical run
        assert all(date.fromisoformat(p["to"]) <= OLD for p in self.calendar_calls)
        assert any("historical as_of" in w for w in out.warnings)
        assert any("Buybacks not collected" in w for w in out.warnings)

    def test_summary_uses_only_knowable_reports(self, config):
        out = run(CorporateEventsAgent(config).run(_ctx(config, OLD, offline=False)))
        # AAA: +10%; BBB skipped (estimate 0.01); CCC/DDD are after as_of
        assert out.aggregate_surprise_pct == pytest.approx(10.0)
        assert out.recent_beats == 1 and out.recent_misses == 0

    def test_provider_blanks_actuals_and_flags_upcoming_relative_to_as_of(self, config):
        rows = run(FMPProvider(config).fetch_earnings_calendar(
            date(2021, 3, 1), date(2021, 7, 15), as_of=OLD))
        by_sym = {e.symbol: e for e in rows}
        assert by_sym["AAA"].eps_actual == 11.0 and not by_sym["AAA"].is_upcoming
        assert by_sym["CCC"].is_upcoming and by_sym["CCC"].eps_actual is None

    def test_dividends_and_splits_filtered(self, config):
        fmp = FMPProvider(config)
        assert [e.event_date for e in run(fmp.fetch_dividends("AAA", OLD))] == [date(2021, 5, 10)]
        assert run(fmp.fetch_splits("AAA", OLD)) == []

    def test_synthetic_offline_run_still_works(self, config):
        out = run(CorporateEventsAgent(config).run(_ctx(config, OLD, offline=True)))
        assert out.quality == DataQuality.SYNTHETIC
        # synthetic reports that already happened carry figures; scheduled ones do not
        for e in out.events:
            if e.event_date > OLD:
                assert e.eps_actual is None and e.is_upcoming


# ---------------------------------------------------------------------------
# news
# ---------------------------------------------------------------------------
class TestNews:
    def test_agent_reports_missing_for_old_as_of_without_fetching(self, config, monkeypatch):
        async def must_not_run(self, *a, **k):
            raise AssertionError("RSS fetched for a historical as_of")

        monkeypatch.setattr(NewsRSSProvider, "_fetch_feed", must_not_run)
        out = run(NewsSentimentAgent(config).run(_ctx(config, OLD, offline=False)))
        assert out.quality == DataQuality.MISSING
        assert out.article_count == 0 and not out.articles
        assert any("live-snapshot" in w for w in out.warnings)

    def test_provider_refuses_old_as_of(self, config):
        provider = NewsRSSProvider(config)
        provider.feeds = ["http://example.invalid/feed"]
        with pytest.raises(ProviderUnavailable):
            run(provider.fetch(as_of=OLD))

    def test_inside_window_future_and_undated_articles_dropped(self, config, monkeypatch):
        as_of = date.today() - timedelta(days=1)
        noon = lambda d: datetime(d.year, d.month, d.day, 12, tzinfo=timezone.utc)  # noqa: E731
        feed = [
            NewsArticle(title="kept on as_of day", published_at=noon(as_of)),
            NewsArticle(title="kept two days earlier", published_at=noon(as_of - timedelta(days=2))),
            NewsArticle(title="too old", published_at=noon(as_of - timedelta(days=9))),
            NewsArticle(title="published after as_of", published_at=noon(as_of + timedelta(days=1))),
            NewsArticle(title="undated", published_at=None),
        ]

        async def fake_feed(url):
            return list(feed)

        provider = NewsRSSProvider(config)
        provider.feeds = ["http://example.invalid/feed"]
        monkeypatch.setattr(provider, "_fetch_feed", fake_feed)
        got = run(provider.fetch(lookback_hours=72, as_of=as_of))
        assert {a.title for a in got} == {"kept on as_of day", "kept two days earlier"}

    def test_filter_articles_keeps_undated_only_for_today(self):
        today = date(2026, 10, 21)
        undated = [NewsArticle(title="u", published_at=None)]
        assert pit.filter_articles(undated, today, 72, now=today)
        assert not pit.filter_articles(undated, today - timedelta(days=1), 72, now=today)
