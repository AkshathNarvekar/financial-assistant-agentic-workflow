"""Shared pytest fixtures."""

from __future__ import annotations

import os
import tempfile
from datetime import date

import pytest

# Tests must not depend on a developer's local price archive or keys (.env).
# Setting these before any config is loaded wins over mirofish/.env.
os.environ["LOCAL_HISTORY_PATH"] = os.path.join(tempfile.gettempdir(), "mirofish_no_history")
os.environ["LOCAL_HISTORY_EXT_PATH"] = ""  # blank wins over .env, so the extension folder falls back to its default beside the (absent) archive
os.environ.pop("GEMINI_API_KEY", None)
# A developer's real provider keys in mirofish/.env must not turn tests into live calls (blank wins over .env).
for _k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "FMP_API_KEY"):
    os.environ[_k] = ""
# Test runs must not land in the folder the dashboard lists (the dashboard tests
# set their own MIROFISH_RUNS_DIR per test).
os.environ.setdefault("MIROFISH_RUNS_DIR", os.path.join(tempfile.gettempdir(), "mirofish_test_runs"))


@pytest.fixture(autouse=True)
def _reset_dead_llm_keys():
    try:
        from mirofish.llm import openrouter
        openrouter._DEAD.clear()
    except Exception:
        pass
    yield


@pytest.fixture(scope="session")
def config():
    from mirofish.core.config import get_config

    cfg = get_config()
    cfg.offline = True
    return cfg


@pytest.fixture
def as_of() -> date:
    return date(2024, 6, 28)


@pytest.fixture
def synthetic_series(as_of):
    from mirofish.providers import synthetic

    return synthetic.generate_series("TESTCO", as_of, days=400)


@pytest.fixture
def flat_prices() -> list[float]:
    return [100.0] * 300


@pytest.fixture
def rising_prices() -> list[float]:
    return [100.0 * (1.002**i) for i in range(300)]


@pytest.fixture
def falling_prices() -> list[float]:
    return [100.0 * (0.998**i) for i in range(300)]


@pytest.fixture
def run_context(config, as_of):
    from mirofish.core.context import RunContext

    return RunContext(as_of=as_of, offline=True, config=config)
