"""Context builder: chains, fallback order, point-in-time, staleness, no silent defaults."""

from __future__ import annotations

import importlib.util
import re
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest

from mirofish.context import build_context, build_context_bundle, load_context_config
from mirofish.context._common import FORBIDDEN_WORDING, not_connected
from mirofish.context.adapters import BuiltinCycle
from mirofish.contracts import (
    ConnectionStatus, ContextBundle, ContextSlice, DataQuality, Envelope, Scope, Source,
)

from test_context_support import (
    RUN, SCOPES, SNAP, breadth_override, make_panel, write_config, write_coverage, write_cycle_dir,
)

HTTP_ON = "http:\n  enabled: true\n  base_url: \"http://stub.test\"\n"
ROOT = Path(__file__).resolve().parents[2]


def real_env(slice_, as_of=RUN, **kw) -> Envelope:
    base = dict(
        slice=slice_, status="CONNECTED", source=Source(kind="http", name="their_agent", version="2"),
        quality="LIVE", as_of=as_of, summary="Their agent says something plain.",
    )
    base.update(kw)
    return Envelope(**base)


def stub_app(provider):
    spec = importlib.util.spec_from_file_location("stub_context_server", ROOT / "scripts" / "stub_context_server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.create_app(provider=provider)


def sync_client(app):
    from mirofish.context.testing import SyncASGITransport

    return httpx.Client(transport=SyncASGITransport(app))


def dead_client():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    return httpx.Client(transport=httpx.MockTransport(refuse))


# ------------------------------------------------------------------ everything offline
@pytest.mark.parametrize("scope", SCOPES, ids=lambda s: s.key())
def test_all_five_slices_for_every_scope_offline(tmp_path, scope):
    cfg = write_config(tmp_path)
    rep = build_context(scope, RUN, cfg, adapters=breadth_override(coverage_file=write_coverage(tmp_path)))
    b = rep.bundle
    assert isinstance(b, ContextBundle) and b.scope == scope and b.as_of == RUN
    assert ContextBundle.model_validate(b.model_dump(mode="json")) == b         # JSON round-trip
    chips = {c["slice"]: c for c in b.chips()}
    assert set(chips) == {s.value for s in ContextSlice}
    # real local data where it exists, SAMPLE where it does not, never anything else
    assert b.cycle.status is ConnectionStatus.CONNECTED and rep.chosen["cycle"] == "builtin"
    assert b.breadth.status is ConnectionStatus.CONNECTED and rep.chosen["breadth"] == "builtin"
    assert b.macro.status is ConnectionStatus.SAMPLE and rep.chosen["macro"] == "fixture"
    assert b.price_band.status is ConnectionStatus.SAMPLE and b.forensics.status is ConnectionStatus.SAMPLE
    assert b.connected_count() == 2
    assert chips["macro"]["quality"] == "SYNTHETIC" and chips["cycle"]["quality"] == "LOCAL"
    # each envelope carries the slice's configured max age
    assert (b.macro.max_age_days, b.breadth.max_age_days, b.cycle.max_age_days,
            b.price_band.max_age_days, b.forensics.max_age_days) == (45, 3, 5, 3, 30)
    # the reason macro fell to a sample is visible on the envelope
    assert any(w.startswith("builtin:") and "repo-rate table" in w for w in b.macro.warnings)
    assert b.point_in_time_problems().keys() == {"macro", "price_band", "forensics"}   # only the samples
    assert not FORBIDDEN_WORDING.search(b.model_dump_json())


def test_default_config_file_loads_with_the_agreed_chains_and_ages():
    cfg = load_context_config()
    assert cfg.http.enabled is False
    chains = {k: v.chain for k, v in cfg.slices.items()}
    assert chains == {
        "macro": ["http", "builtin", "fixture"], "breadth": ["http", "builtin", "fixture"],
        "cycle": ["http", "builtin", "fixture"], "price_band": ["http", "fixture"], "forensics": ["http", "fixture"],
    }
    assert {k: v.max_age_days for k, v in cfg.slices.items()} == {
        "macro": 45, "breadth": 3, "cycle": 5, "price_band": 3, "forensics": 30}


def test_config_errors_are_loud(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("slices:\n  cycle: { chain: [carrier_pigeon], max_age_days: 5 }\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown adapters"):
        load_context_config(bad)
    with pytest.raises(ValueError, match="not found"):
        load_context_config(tmp_path / "missing.yaml")
    bad.write_text("slices:\n  weather: { chain: [fixture], max_age_days: 5 }\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown slice"):
        load_context_config(bad)


# ------------------------------------------------------------------ fallback order
def test_http_disabled_by_default_builtin_then_fixture(tmp_path):
    cfg = write_config(tmp_path)
    called = []

    def refuse(request):
        called.append(request)
        raise httpx.ConnectError("refused", request=request)

    rep = build_context(SCOPES[0], RUN, cfg, http_client=httpx.Client(transport=httpx.MockTransport(refuse)))
    assert called == []                                   # http is off: never contacted
    assert rep.chosen["cycle"] == "builtin" and rep.chosen["price_band"] == "fixture"


def test_http_fails_then_builtin_with_warning_recorded(tmp_path):
    cfg = write_config(tmp_path, HTTP_ON)
    rep = build_context(SCOPES[1], RUN, cfg, http_client=dead_client())
    env = rep.bundle.cycle
    assert rep.chosen["cycle"] == "builtin" and env.status is ConnectionStatus.CONNECTED
    assert any(w.startswith("http:") and "ConnectError" in w for w in env.warnings)
    assert rep.notes["cycle"] and rep.notes["cycle"][0].startswith("http:")


def test_http_and_builtin_fail_then_fixture_with_both_warnings(tmp_path):
    cfg = write_config(tmp_path, HTTP_ON, cycle_dir=tmp_path / "no_cycle_data")
    rep = build_context(SCOPES[0], RUN, cfg, http_client=dead_client())
    env = rep.bundle.cycle
    assert rep.chosen["cycle"] == "fixture" and env.status is ConnectionStatus.SAMPLE
    prefixes = [w.split(":")[0] for w in env.warnings]
    assert prefixes.index("http") < prefixes.index("builtin")          # chain order is the warning order
    assert any("market cycle data not found" in w for w in env.warnings)


def test_http_real_data_wins_over_builtin(tmp_path):
    cfg = write_config(tmp_path, HTTP_ON)
    app = stub_app(lambda sl, sc, d: real_env(sl.value, d))
    rep = build_context(SCOPES[0], RUN, cfg, http_client=sync_client(app))
    for s in ("macro", "breadth", "cycle", "price_band", "forensics"):
        assert rep.chosen[s] == "http"
        assert getattr(rep.bundle, s).status is ConnectionStatus.CONNECTED
    assert rep.bundle.connected_count() == 5 and rep.bundle.point_in_time_problems() == {}


def test_sample_from_http_does_not_preempt_real_builtin_data(tmp_path):
    cfg = write_config(tmp_path, HTTP_ON)
    app = stub_app(None)                                   # the stub serves fixtures: SAMPLE over http
    rep = build_context(SCOPES[0], RUN, cfg, http_client=sync_client(app))
    assert rep.chosen["cycle"] == "builtin" and rep.bundle.cycle.status is ConnectionStatus.CONNECTED
    assert rep.chosen["price_band"] == "http"              # nothing real anywhere: the http sample is used
    assert rep.bundle.price_band.status is ConnectionStatus.SAMPLE


def test_adapter_that_raises_is_contained(tmp_path):
    class Boom:
        def get(self, scope, as_of):
            raise RuntimeError("kaboom")

    cfg = write_config(tmp_path)
    rep = build_context(SCOPES[0], RUN, cfg, adapters={"cycle": {"builtin": Boom()}})
    assert rep.chosen["cycle"] == "fixture"
    assert any("builtin: failed (RuntimeError: kaboom)" in w for w in rep.bundle.cycle.warnings)


# ------------------------------------------------------------------ point in time and staleness
def test_future_dated_http_envelope_is_rejected_and_chain_continues(tmp_path):
    cfg = write_config(tmp_path, HTTP_ON)
    app = stub_app(lambda sl, sc, d: real_env(sl.value, d + timedelta(days=1)))
    rep = build_context(SCOPES[0], RUN, cfg, http_client=sync_client(app))
    env = rep.bundle.cycle
    assert rep.chosen["cycle"] == "builtin" and env.as_of == SNAP
    assert any("look-ahead" in w for w in env.warnings)


def test_stale_real_data_is_dropped_for_a_sample_with_a_warning(tmp_path):
    cyc = write_cycle_dir(tmp_path, snapshot="2026-10-01")          # 19 days old against a 5-day limit
    cfg = write_config(tmp_path, cycle_dir=cyc)
    rep = build_context(SCOPES[0], RUN, cfg)
    env = rep.bundle.cycle
    assert env.status is ConnectionStatus.SAMPLE and rep.chosen["cycle"] == "fixture"
    assert any("builtin: rejected" in w and "19 days old" in w and "5-day limit" in w for w in env.warnings)


def test_stale_policy_warn_keeps_real_data_with_a_warning(tmp_path):
    cyc = write_cycle_dir(tmp_path, snapshot="2026-10-01")
    cfg = write_config(
        tmp_path, "slices:\n  cycle: { chain: [builtin, fixture], max_age_days: 5, stale_policy: warn }\n",
        cycle_dir=cyc)
    rep = build_context(SCOPES[0], RUN, cfg)
    env = rep.bundle.cycle
    assert env.status is ConnectionStatus.CONNECTED and env.as_of == date(2026, 10, 1)
    assert any("kept with a warning" in w and "days old" in w for w in env.warnings)


def test_stale_with_no_sample_behind_it_is_not_connected(tmp_path):
    cyc = write_cycle_dir(tmp_path, snapshot="2026-10-01")
    cfg = write_config(tmp_path, "slices:\n  cycle: { chain: [builtin], max_age_days: 5 }\n", cycle_dir=cyc)
    rep = build_context(SCOPES[0], RUN, cfg)
    assert rep.bundle.cycle is None and rep.chosen["cycle"] is None
    assert any("days old" in n for n in rep.notes["cycle"])


def test_snapshot_newer_than_run_date_is_not_used(tmp_path):
    cfg = write_config(tmp_path, "slices:\n  cycle: { chain: [builtin], max_age_days: 5 }\n")
    bundle = build_context_bundle(SCOPES[0], date(2026, 10, 10), cfg)
    assert bundle.cycle is None


def test_a_connected_claim_on_sample_data_is_downgraded(tmp_path):
    class Liar:
        def get(self, scope, as_of):
            return real_env("cycle", as_of, source=Source(kind="fixture", name="canned", version="1"))

    cfg = write_config(tmp_path, "slices:\n  cycle: { chain: [builtin, fixture], max_age_days: 5 }\n")
    rep = build_context(SCOPES[0], RUN, cfg, adapters={"cycle": {"builtin": Liar()}})
    env = rep.bundle.cycle
    assert env.status is ConnectionStatus.SAMPLE and env.quality is DataQuality.SYNTHETIC
    assert rep.bundle.connected_count() == 0 and any("claimed CONNECTED" in w for w in env.warnings)


# ------------------------------------------------------------------ missing is never defaulted
def test_missing_slices_are_none_and_chips_say_not_connected(tmp_path):
    cfg = write_config(
        tmp_path,
        "slices:\n  price_band: { chain: [builtin], max_age_days: 3 }\n"
        "  forensics: { chain: [builtin], max_age_days: 30 }\n"
        "  macro: { chain: [builtin], max_age_days: 45 }\n",
    )
    rep = build_context(SCOPES[2], RUN, cfg)
    b = rep.bundle
    assert b.price_band is None and b.forensics is None and b.macro is None
    chips = {c["slice"]: c for c in b.chips()}
    for s in ("price_band", "forensics", "macro"):
        assert chips[s]["status"] == "NOT_CONNECTED" and chips[s]["quality"] == "MISSING"
        assert chips[s]["source"] is None and chips[s]["as_of"] is None
        assert rep.chosen[s] is None and rep.notes[s]          # the reason is kept, not a default value
    assert "repo-rate table" in rep.notes["macro"][0]


def test_no_adapter_means_none_not_a_default(tmp_path):
    cfg = write_config(tmp_path, "slices:\n  cycle: { chain: [http], max_age_days: 5 }\n")     # http is off
    rep = build_context(SCOPES[0], RUN, cfg)
    assert rep.bundle.cycle is None and rep.notes["cycle"] == []


def test_not_connected_helper_carries_no_numbers():
    env = not_connected("macro", "because")
    assert env.status is ConnectionStatus.NOT_CONNECTED and not env.scores and not env.payload and env.as_of is None


# ------------------------------------------------------------------ wording
def test_docs_and_config_have_no_forbidden_wording():
    for rel in ("docs/context_api.md", "config/context.yaml"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        # the docs state the rule itself ("never says buy, sell ..."), so only check lines that are not that rule
        for line in text.splitlines():
            if re.search(r"never|must not|forbidden|no buy", line, re.IGNORECASE):
                continue
            assert not FORBIDDEN_WORDING.search(line), f"{rel}: {line}"
