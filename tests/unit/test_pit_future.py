"""A future as_of is rejected at the entry points and is never 'live'."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta

import pytest

from mirofish.core.context import RunContext
from mirofish.core.orchestrator import Orchestrator
from mirofish.providers import pit

NOW = date(2026, 10, 21)


class TestIsLive:
    def test_future_as_of_is_not_live(self):
        assert pit.is_live_as_of(NOW, 3, NOW)                         # today stays live
        assert not pit.is_live_as_of(NOW + timedelta(days=1), 3, NOW)
        assert not pit.is_live_as_of(NOW + timedelta(days=30), 3, NOW)
        assert not pit.is_live_as_of(NOW + timedelta(days=1), 10_000, NOW)   # a big window does not help

    def test_past_boundaries_unchanged(self):
        assert pit.is_live_as_of(NOW - timedelta(days=3), 3, NOW)
        assert not pit.is_live_as_of(NOW - timedelta(days=4), 3, NOW)


class TestAssertNotFuture:
    def test_future_raises_a_clear_value_error(self):
        with pytest.raises(ValueError, match="after today"):
            pit.assert_not_future(NOW + timedelta(days=1), NOW)
        assert issubclass(pit.FutureAsOfError, ValueError)

    def test_today_and_past_pass_through(self):
        assert pit.assert_not_future(NOW, NOW) == NOW
        assert pit.assert_not_future(date(2020, 1, 1), NOW) == date(2020, 1, 1)


class TestEntryPoints:
    def test_run_context_rejects_a_future_as_of(self, config):
        with pytest.raises(ValueError, match="in the future"):
            RunContext(as_of=date.today() + timedelta(days=1), offline=True, config=config)

    def test_run_context_accepts_today_for_offline_demos(self, config):
        assert RunContext(as_of=date.today(), offline=True, config=config).as_of == date.today()
        assert RunContext(offline=True, config=config).as_of == date.today()     # default

    def test_orchestrator_rejects_a_future_as_of_before_running_anything(self, config):
        orch = Orchestrator(config)
        with pytest.raises(ValueError, match="in the future"):
            asyncio.run(orch.run(as_of=date.today() + timedelta(days=2), offline=True))

    def test_pinned_today_is_respected(self, config, monkeypatch):
        monkeypatch.setattr(pit, "today", lambda: date(2024, 6, 28))
        with pytest.raises(ValueError):
            RunContext(as_of=date(2024, 6, 29), offline=True, config=config)
        assert RunContext(as_of=date(2024, 6, 28), offline=True, config=config).as_of == date(2024, 6, 28)
