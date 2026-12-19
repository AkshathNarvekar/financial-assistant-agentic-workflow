"""Context adapters: fixture and builtin (offline, tiny tmp data)."""

from __future__ import annotations

from datetime import date

import pytest

from mirofish.context._common import FORBIDDEN_WORDING
from mirofish.context.adapters import (
    BuiltinBreadth,
    BuiltinCycle,
    BuiltinForensics,
    BuiltinMacro,
    BuiltinPriceBand,
    FixtureAdapter,
)
from mirofish.context.ports import PORTS
from mirofish.contracts import ConnectionStatus, ContextSlice, DataQuality, Scope, SourceKind

from test_context_support import (
    CYCLE_HEADER, FIXTURES, RUN, SCOPES, SNAP, make_panel, write_coverage, write_cycle_dir,
)

SLICES = [s.value for s in ContextSlice]


# ------------------------------------------------------------------ fixture adapter
@pytest.mark.parametrize("scope", SCOPES, ids=lambda s: s.key())
@pytest.mark.parametrize("slice_", SLICES)
def test_fixture_is_clearly_sample(slice_, scope):
    env = FixtureAdapter(slice_, FIXTURES).get(scope, RUN)
    assert env.slice.value == slice_
    assert env.status is ConnectionStatus.SAMPLE
    assert env.quality is DataQuality.SYNTHETIC
    assert env.source.kind is SourceKind.FIXTURE
    assert env.summary.startswith("Sample data, not connected")
    assert env.as_of == RUN
    assert any("Not a real reading" in w for w in env.warnings)
    assert not FORBIDDEN_WORDING.search(env.model_dump_json())


def test_fixture_missing_dir_is_not_connected(tmp_path):
    env = FixtureAdapter("cycle", tmp_path / "nowhere").get(SCOPES[0], RUN)
    assert env.status is ConnectionStatus.NOT_CONNECTED
    assert env.quality is DataQuality.MISSING and env.warnings


def test_fixture_reads_slice_from_bundle_file(tmp_path):
    (tmp_path / "context_bundle_sample.json").write_text(
        (FIXTURES.parent / "context_bundle_sample.json").read_text(encoding="utf-8"), encoding="utf-8")
    env = FixtureAdapter("breadth", tmp_path).get(SCOPES[1], RUN)
    assert env.status is ConnectionStatus.SAMPLE and env.slice is ContextSlice.BREADTH


def test_fixture_damaged_file_does_not_raise(tmp_path):
    (tmp_path / "macro.json").write_text("{not json", encoding="utf-8")
    env = FixtureAdapter("macro", tmp_path).get(SCOPES[0], RUN)
    assert env.status is ConnectionStatus.NOT_CONNECTED


def test_fixture_wrong_slice_in_file_is_rejected(tmp_path):
    (tmp_path / "macro.json").write_text((FIXTURES / "cycle.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert FixtureAdapter("macro", tmp_path).get(SCOPES[0], RUN).status is ConnectionStatus.NOT_CONNECTED


def test_adapters_satisfy_ports():
    assert isinstance(BuiltinCycle(), PORTS["cycle"])
    assert isinstance(BuiltinBreadth(), PORTS["breadth"])
    assert isinstance(BuiltinMacro(), PORTS["macro"])
    assert isinstance(BuiltinPriceBand(), PORTS["price_band"])
    assert isinstance(BuiltinForensics(), PORTS["forensics"])
    assert isinstance(FixtureAdapter("cycle", FIXTURES), PORTS["cycle"])


# ------------------------------------------------------------------ builtin cycle
def cycle(tmp_path, scope, as_of=RUN, **kw):
    return BuiltinCycle(write_cycle_dir(tmp_path, **kw), write_coverage(tmp_path)).get(scope, as_of)


def test_cycle_universe(tmp_path):
    env = cycle(tmp_path, Scope(kind="UNIVERSE"))
    assert env.status is ConnectionStatus.CONNECTED and env.quality is DataQuality.LOCAL_HISTORY
    assert env.source.kind is SourceKind.BUILTIN
    assert env.as_of == SNAP
    assert env.payload["universe_size"] == 4
    assert env.payload["phase_counts"] == {"Accumulation": 1, "Expansion": 1, "Distribution": 1, "Contraction": 1}
    assert env.payload["index_phase"] == "Distribution"
    assert env.payload["index_pending_progress"] == "9/15"
    assert env.scores["share_change_building"] == 0.5
    assert "4 stocks" in env.summary and "\n" not in env.summary
    joined = " ".join(env.limitations).lower()
    assert "descriptive" in joined and "did not predict returns" in joined


def test_cycle_nifty50_members_phase_mix(tmp_path):
    env = cycle(tmp_path, Scope(kind="NIFTY50"))
    # AAA Expansion, BBB Distribution, NEWCO priced as DDD (Accumulation); ZZZ missing
    assert env.payload["members_found"] == 3 and env.payload["members_total"] == 4
    assert env.payload["phase_counts"] == {"Accumulation": 1, "Expansion": 1, "Distribution": 1, "Contraction": 0}
    assert any("3 of 4" in w for w in env.warnings)


def test_cycle_sector_and_unknown_sector(tmp_path):
    env = cycle(tmp_path, Scope(kind="SECTOR", sector="energy"))     # case-insensitive
    assert env.payload["sector"] == "Energy" and env.payload["n_stocks"] == 2
    assert env.payload["phase_counts"]["Contraction"] == 1
    gone = cycle(tmp_path, Scope(kind="SECTOR", sector="Mining"))
    assert gone.status is ConnectionStatus.NOT_CONNECTED and gone.scores == {} and gone.payload == {}


def test_cycle_stock_phase_and_pending_progress(tmp_path):
    env = cycle(tmp_path, Scope(kind="STOCK", symbol="bbb.ns"))
    assert env.payload["phase"] == "Distribution"
    assert env.payload["pending_phase"] == "Contraction"
    assert env.payload["pending_progress"] == "9/14"
    assert "9/14" in env.summary
    assert cycle(tmp_path, Scope(kind="STOCK", symbol="AAA")).payload["pending_phase"] is None
    assert cycle(tmp_path, Scope(kind="STOCK", symbol="NOPE")).status is ConnectionStatus.NOT_CONNECTED


def test_cycle_snapshot_newer_than_as_of_is_missing(tmp_path):
    env = cycle(tmp_path, Scope(kind="UNIVERSE"), as_of=date(2026, 10, 1))
    assert env.status is ConnectionStatus.NOT_CONNECTED and env.quality is DataQuality.MISSING
    assert env.as_of is None and not env.scores and not env.payload
    assert any("newer than the run date" in w for w in env.warnings)


def test_cycle_missing_or_damaged_data_never_raises(tmp_path):
    assert BuiltinCycle(tmp_path / "nowhere").get(SCOPES[0], RUN).status is ConnectionStatus.NOT_CONNECTED
    d = tmp_path / "bad"
    d.mkdir()
    (d / "latest.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    env = BuiltinCycle(d).get(SCOPES[0], RUN)
    assert env.status is ConnectionStatus.NOT_CONNECTED and "missing columns" in env.warnings[0]
    (d / "latest.csv").write_text(CYCLE_HEADER, encoding="utf-8")            # header only
    assert BuiltinCycle(d).get(SCOPES[0], RUN).status is ConnectionStatus.NOT_CONNECTED


def test_cycle_missing_index_state_only_warns(tmp_path):
    d = write_cycle_dir(tmp_path)
    (d / "index_state.json").unlink()
    env = BuiltinCycle(d).get(Scope(kind="UNIVERSE"), RUN)
    assert env.status is ConnectionStatus.CONNECTED and "index_phase" not in env.payload
    assert any("index_state.json" in w for w in env.warnings)


def test_cycle_env_var_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_CYCLE_DATA_DIR", str(write_cycle_dir(tmp_path)))
    assert BuiltinCycle().get(Scope(kind="UNIVERSE"), RUN).status is ConnectionStatus.CONNECTED


# ------------------------------------------------------------------ builtin breadth
def breadth(scope, panel=None, as_of=RUN, tmp_path=None, **kw):
    panel = panel if panel is not None else make_panel()
    cov = write_coverage(tmp_path) if tmp_path else None
    return BuiltinBreadth(panel_loader=lambda d: panel, coverage_file=cov, min_stocks=2, **kw).get(scope, as_of)


def test_breadth_universe_numbers():
    env = breadth(Scope(kind="UNIVERSE"))
    assert env.status is ConnectionStatus.CONNECTED and env.quality is DataQuality.LOCAL_HISTORY
    assert env.as_of == SNAP
    assert env.scores["share_above_200dma"] == 0.6           # 6 of 10 rise every session
    assert env.scores["advance_decline_ratio"] == 1.5
    assert env.payload["advances"] == 6 and env.payload["declines"] == 4 and env.payload["n_stocks"] == 10
    assert "60%" in env.summary and "\n" not in env.summary
    assert any("delisted" in x for x in env.limitations)


def test_breadth_sector_nifty50_and_stock(tmp_path):
    tech = breadth(Scope(kind="SECTOR", sector="Technology"))
    assert tech.scores["share_above_200dma"] == 1.0 and tech.payload["n_stocks"] == 3
    assert "advance_decline_ratio" not in tech.scores                 # no decliners: ratio undefined, not defaulted
    nifty = breadth(Scope(kind="NIFTY50"), tmp_path=tmp_path)         # AAA, BBB, NEWCO via alias UP2
    assert nifty.payload["n_stocks"] == 3 and nifty.scores["share_above_200dma"] == pytest.approx(2 / 3, abs=1e-4)
    assert any("3 of 4" in w for w in nifty.warnings)
    assert any("not point-in-time" in x for x in nifty.limitations)
    one = breadth(Scope(kind="STOCK", symbol="AAA"))                  # a stock has no breadth: its sector's
    assert one.payload["basis"] == "Technology" and one.payload["n_stocks"] == 3
    assert any("single stock has no breadth" in w for w in one.warnings)


def test_breadth_missing_inputs_are_not_connected(tmp_path):
    from mirofish.impact.loader import build_panel

    scope = Scope(kind="UNIVERSE")
    empty = build_panel({}, None)
    env = breadth(scope, panel=empty)
    assert env.status is ConnectionStatus.NOT_CONNECTED and not env.scores
    short = make_panel(sessions=150)
    assert "200 are needed" in breadth(scope, panel=short).warnings[0]
    assert breadth(Scope(kind="SECTOR", sector="Mining")).status is ConnectionStatus.NOT_CONNECTED
    few = BuiltinBreadth(panel_loader=lambda d: make_panel(), min_stocks=50).get(scope, RUN)
    assert few.status is ConnectionStatus.NOT_CONNECTED and "at least 50" in few.warnings[0]

    def boom(d):
        raise OSError("disk gone")

    env = BuiltinBreadth(panel_loader=boom).get(scope, RUN)
    assert env.status is ConnectionStatus.NOT_CONNECTED and "disk gone" in env.warnings[0]


def test_breadth_nifty50_without_membership_file_is_not_connected(tmp_path):
    bad = tmp_path / "nope.yaml"
    env = BuiltinBreadth(panel_loader=lambda d: make_panel(), coverage_file=bad, min_stocks=2).get(
        Scope(kind="NIFTY50"), RUN)
    assert env.status is ConnectionStatus.NOT_CONNECTED


# ------------------------------------------------------------------ builtin macro and the rest
def test_macro_never_returns_a_stale_rate():
    env = BuiltinMacro().get(Scope(kind="UNIVERSE"), RUN)               # table ends 2023-02
    assert env.status is ConnectionStatus.NOT_CONNECTED and env.quality is DataQuality.MISSING
    assert not env.scores and not env.payload and env.as_of is None
    assert "2023-02-08" in env.warnings[0]


def test_macro_limited_envelope_only_while_table_is_current():
    env = BuiltinMacro().get(Scope(kind="NIFTY50"), date(2023, 3, 1))
    assert env.status is ConnectionStatus.CONNECTED
    assert env.scores == {"policy_rate_pct": 6.5} and env.as_of == date(2023, 2, 8)
    assert any("Only the policy repo rate" in x for x in env.limitations)
    assert BuiltinMacro().get(Scope(kind="UNIVERSE"), date(2023, 12, 31)).status is ConnectionStatus.NOT_CONNECTED
    assert BuiltinMacro().get(Scope(kind="UNIVERSE"), date(2019, 1, 1)).status is ConnectionStatus.NOT_CONNECTED


@pytest.mark.parametrize("adapter", [BuiltinPriceBand(), BuiltinForensics()])
@pytest.mark.parametrize("scope", SCOPES, ids=lambda s: s.key())
def test_price_band_and_forensics_not_connected(adapter, scope):
    env = adapter.get(scope, RUN)
    assert env.status is ConnectionStatus.NOT_CONNECTED and env.quality is DataQuality.MISSING
    assert env.slice is adapter.slice and env.warnings


def test_builtin_text_has_no_forbidden_wording(tmp_path):
    texts = [
        cycle(tmp_path, s).model_dump_json() for s in SCOPES
    ] + [breadth(s, tmp_path=tmp_path).model_dump_json() for s in SCOPES] + [
        BuiltinMacro().get(SCOPES[0], date(2023, 3, 1)).model_dump_json(),
        BuiltinMacro().get(SCOPES[0], RUN).model_dump_json(),
    ]
    for t in texts:
        assert not FORBIDDEN_WORDING.search(t), t
