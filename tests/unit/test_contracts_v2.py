"""Frozen v2 contracts: scope, context envelopes, scenario view, and their fixtures."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from mirofish.contracts import (
    AnalogueLine, BandPoint, Bar, Basis, ConnectionStatus, ContextBundle, ContextSlice, DataQuality,
    Envelope, LevelPoint, ScenarioView, Scope, ScopeKind, Source, SourceKind, Subject, SubjectKind,
)
from mirofish.contracts import context_in, scenario_view, scope

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RUN = date(2026, 10, 9)


def load(name: str) -> dict:
    doc = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert doc.pop("_fixture") is True
    return doc


def env(**kw) -> Envelope:
    base = dict(slice="macro", status="CONNECTED", source=Source(kind="builtin", name="m", version="1"),
                quality="LIVE", as_of=RUN, summary="One plain sentence.")
    base.update(kw)
    return Envelope(**base)


# ---------------------------------------------------------------- Scope
def test_scope_validators_and_keys():
    assert Scope(kind="UNIVERSE").key() == "universe"
    assert Scope(kind="NIFTY50").key() == "nifty50"
    s = Scope(kind="SECTOR", sector="Financial Services")
    assert s.key() == "sector:Financial Services"
    t = Scope(kind="STOCK", symbol=" hdfcbank.ns ")
    assert t.symbol == "HDFCBANK" and t.key() == "stock:HDFCBANK"
    for bad in (dict(kind="SECTOR"), dict(kind="STOCK"), dict(kind="UNIVERSE", sector="X"),
                dict(kind="NIFTY50", symbol="X"), dict(kind="SECTOR", sector="X", symbol="Y"),
                dict(kind="STOCK", symbol="X", sector="Y"), dict(kind="STOCK", symbol=".NS"),
                dict(kind="BOGUS"), dict(kind="UNIVERSE", extra=1)):
        with pytest.raises(ValidationError):
            Scope(**bad)


@pytest.mark.parametrize("scope_", [
    Scope(kind=ScopeKind.UNIVERSE), Scope(kind=ScopeKind.NIFTY50),
    Scope(kind=ScopeKind.SECTOR, sector="Energy"), Scope(kind=ScopeKind.STOCK, symbol="TCS"),
])
def test_scope_key_round_trip(scope_):
    assert Scope.from_key(scope_.key()) == scope_
    assert Scope.model_validate(scope_.model_dump(mode="json")) == scope_
    assert scope_.label() and "None" not in scope_.label()


@pytest.mark.parametrize("bad", ["", "world", "sector:", "stock:", "sector", "Sector:X"])
def test_scope_from_key_rejects(bad):
    with pytest.raises(ValueError):
        Scope.from_key(bad)


# ---------------------------------------------------------------- Envelope
def test_envelope_consistency_rules():
    with pytest.raises(ValidationError):
        env(quality="MISSING")                          # connected but MISSING
    with pytest.raises(ValidationError):
        env(source=None)                                 # needs a source
    with pytest.raises(ValidationError):
        env(summary="")                                  # needs a sentence
    with pytest.raises(ValidationError):
        env(summary="two\nlines")
    with pytest.raises(ValidationError):
        env(scores={"x": float("nan")})
    with pytest.raises(ValidationError):
        env(payload={"d": RUN})                          # not JSON-native
    with pytest.raises(ValidationError):
        env(schema_version="2.0")
    with pytest.raises(ValidationError):
        env(surprise=1)                                  # extra field
    nc = Envelope(slice="cycle", status="NOT_CONNECTED", quality="MISSING")
    assert nc.check_point_in_time(RUN) == []
    with pytest.raises(ValidationError):
        Envelope(slice="cycle", status="NOT_CONNECTED", quality="LIVE")
    with pytest.raises(ValidationError):
        Envelope(slice="cycle", status="NOT_CONNECTED", quality="MISSING", scores={"a": 1.0})


def test_point_in_time_problems():
    assert env().check_point_in_time(RUN) == []
    assert env().check_point_in_time(date(2026, 10, 1))[0].startswith("macro: as_of 2026-10-09 is later")
    stale = env(as_of=date(2026, 9, 1), max_age_days=7)
    assert any("beyond the 7-day limit" in p for p in stale.check_point_in_time(RUN))
    assert env(as_of=date(2026, 9, 1)).check_point_in_time(RUN) == []        # no limit set
    assert any("synthetic" in p for p in env(quality="SYNTHETIC").check_point_in_time(RUN))
    assert any("no as_of" in p for p in env(as_of=None).check_point_in_time(RUN))
    two = env(as_of=date(2026, 10, 20), quality="SYNTHETIC").check_point_in_time(RUN)
    assert len(two) == 2                                                     # collected, never raised


# ---------------------------------------------------------------- Bundle
def test_bundle_chips_and_count():
    b = ContextBundle(scope=Scope(kind="UNIVERSE"), as_of=RUN, macro=env(),
                      cycle=env(slice="cycle", status="SAMPLE", quality="SYNTHETIC"))
    chips = b.chips()
    assert [c["slice"] for c in chips] == [s.value for s in ContextSlice]
    assert {c["slice"]: c["status"] for c in chips} == {
        "macro": "CONNECTED", "breadth": "NOT_CONNECTED", "cycle": "SAMPLE",
        "price_band": "NOT_CONNECTED", "forensics": "NOT_CONNECTED"}
    gone = next(c for c in chips if c["slice"] == "breadth")
    assert gone["quality"] == "MISSING" and gone["source"] is None and gone["as_of"] is None
    assert set(chips[0]) == {"slice", "status", "summary", "source", "as_of", "quality"}
    json.dumps(chips)
    assert b.connected_count() == 1
    assert set(b.point_in_time_problems()) == {"cycle"}
    assert ContextBundle(scope=Scope(kind="UNIVERSE"), as_of=RUN).connected_count() == 0


def test_bundle_rejects_slice_in_wrong_field():
    with pytest.raises(ValidationError):
        ContextBundle(scope=Scope(kind="UNIVERSE"), as_of=RUN, macro=env(slice="breadth"))


def test_bundle_fixture():
    b = ContextBundle.model_validate(load("context_bundle_sample.json"))
    assert b.connected_count() == 0
    assert all(c["status"] == "SAMPLE" for c in b.chips())
    assert set(b.point_in_time_problems()) == {s.value for s in ContextSlice}   # all synthetic
    assert ContextBundle.model_validate(b.model_dump(mode="json")) == b


# ---------------------------------------------------------------- ScenarioView pieces
def test_level_and_band_validators():
    LevelPoint(session=0, p25=1, median=1, p75=1)
    for bad in (dict(p25=2, median=1, p75=3), dict(p25=1, median=3, p75=2), dict(p25=1, median=float("nan"), p75=3)):
        with pytest.raises(ValidationError):
            LevelPoint(session=1, **bad)
    with pytest.raises(ValidationError):
        LevelPoint(session=-1, p25=0, median=0, p75=0)
    with pytest.raises(ValidationError):
        BandPoint(session=1, low=2, high=1)
    with pytest.raises(ValidationError):
        Bar(date=RUN, open=10, high=9, low=8, close=9)
    with pytest.raises(ValidationError):
        AnalogueLine(event="e", date=RUN, path_abs=[1.0, 2.0], path_rel=[0.0])


def minimal_view(**kw) -> ScenarioView:
    base = dict(subject=Subject(kind=SubjectKind.INDEX, id="NIFTY50", name="Nifty 50"),
                scope=Scope(kind="NIFTY50"), event_type="RATE_DECISION", event_title="t",
                event_date=RUN, as_of=RUN)
    base.update(kw)
    return ScenarioView(**base)


def test_scenario_view_rules_and_defaults():
    v = minimal_view()
    assert v.horizons == [1, 5, 21] and v.evidence_level == "NONE" and v.shrunk_to is None
    assert v.honesty_strip == "Tested: no better than 12-month momentum. Scenario context only, not a forecast."
    assert v.caption.startswith("Illustrative scenario levels from past events. Not a forecast")
    assert v.available_bases() == []
    labels = v.level_labels()
    assert list(labels) == ["upper", "median", "lower"]
    assert "p75" in labels["upper"] and "median" in labels["median"] and "p25" in labels["lower"]
    assert all(s.startswith("Illustrative scenario level") for s in labels.values())
    pts = [LevelPoint(session=0, p25=1, median=1, p75=1)]
    with pytest.raises(ValidationError):
        minimal_view(levels_abs=pts)                                  # levels need a price
    assert minimal_view(levels_abs=pts, last_close=1.0).available_bases() == [Basis.ABSOLUTE]
    with pytest.raises(ValidationError):
        minimal_view(levels_rel=pts + pts)                            # sessions not increasing
    with pytest.raises(ValidationError):
        minimal_view(horizons=[5, 1])
    with pytest.raises(ValidationError):
        minimal_view(n_events=1, n_events_subject=2)
    with pytest.raises(ValidationError):
        minimal_view(evidence_level="HUGE")
    with pytest.raises(ValidationError):
        minimal_view(shrunk_to="industry")
    with pytest.raises(ValidationError):
        minimal_view(schema_version="0.9")
    with pytest.raises(ValidationError):
        minimal_view(history=[Bar(date=date(2026, 10, 12), open=1, high=1, low=1, close=1)])   # past as_of
    with pytest.raises(ValidationError):
        minimal_view(last_close=0)


@pytest.mark.parametrize("name,kind,evidence,shrunk", [
    ("scenario_view_nifty50.json", "NIFTY50", "SOME", "market"),
    ("scenario_view_sector.json", "SECTOR", "SOME", "sector"),
    ("scenario_view_stock.json", "STOCK", "THIN", "sector"),
])
def test_scenario_fixtures(name, kind, evidence, shrunk):
    v = ScenarioView.model_validate(load(name))
    assert v.scope.kind.value == kind
    assert v.evidence_level == evidence and v.shrunk_to == shrunk
    assert len(v.history) == 120
    assert [p.session for p in v.levels_abs] == list(range(22))
    assert v.history[-1].close == v.last_close
    assert 5 <= len(v.analogues) <= 6
    assert all(len(a.path_abs) == 22 for a in v.analogues)
    assert v.levels_abs[0].p25 == v.levels_abs[0].p75 == v.last_close
    assert len(v.baseline_band) == 22
    if kind == "NIFTY50":
        assert v.levels_rel == [] and v.available_bases() == [Basis.ABSOLUTE]
        assert all(a.path_rel == [] for a in v.analogues)
    else:
        assert [p.session for p in v.levels_rel] == list(range(22))
        assert all(len(a.path_rel) == 22 for a in v.analogues)
        assert v.available_bases() == [Basis.ABSOLUTE, Basis.RELATIVE]
    assert v.n_events_subject <= v.n_events
    assert ScenarioView.model_validate(v.model_dump(mode="json")) == v


def test_stock_fixture_is_thin_and_shrunk():
    v = ScenarioView.model_validate(load("scenario_view_stock.json"))
    assert v.scope.key() == "stock:HDFCBANK" and v.n_events_subject < v.n_events


def test_fixtures_are_marked_and_json_only():
    for f in ("context_bundle_sample.json", "scenario_view_nifty50.json",
              "scenario_view_sector.json", "scenario_view_stock.json"):
        doc = json.loads((FIXTURES / f).read_text(encoding="utf-8"))
        assert doc["_fixture"] is True
        with pytest.raises(ValidationError):   # the marker is not part of the contract
            (ContextBundle if f.startswith("context") else ScenarioView).model_validate(doc)


def test_fixture_generator_is_deterministic():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "make_contract_fixtures", Path(__file__).resolve().parents[2] / "scripts" / "make_contract_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, doc in mod.make_views().items():
        assert json.loads(json.dumps(doc)) == json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert json.loads(json.dumps(mod.make_bundle())) == json.loads(
        (FIXTURES / "context_bundle_sample.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Round trips and wording
def test_round_trips_for_enums_and_sources():
    for m in (Source(kind=SourceKind.HTTP, name="svc", version="2"),
              Subject(kind=SubjectKind.BASKET, id="UNIVERSE", name="All stocks", n_members=2225,
                      basket_note="Equal weight."),
              env()):
        assert type(m).model_validate(m.model_dump(mode="json")) == m
    assert ConnectionStatus("SAMPLE") is ConnectionStatus.SAMPLE and str(DataQuality.MISSING) == "MISSING"


BANNED = re.compile(r"\b(buy|sell|target price|stop[- ]loss|trade view|exposure|position[- ]siz\w*)\b", re.I)


def _default_strings(model: type[BaseModel]) -> list[str]:
    out = []
    for f in model.model_fields.values():
        d = f.default
        if isinstance(d, str):
            out.append(d)
    return out


def test_no_banned_wording_in_defaults_and_labels():
    texts = [scenario_view.HONESTY_STRIP, scenario_view.CAPTION]
    for mod in (scope, context_in, scenario_view):
        for obj in vars(mod).values():
            if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == mod.__name__:
                texts += _default_strings(obj)
    texts += list(minimal_view().level_labels().values())
    for sc in (Scope(kind="UNIVERSE"), Scope(kind="NIFTY50"), Scope(kind="SECTOR", sector="Energy"),
               Scope(kind="STOCK", symbol="TCS")):
        texts.append(sc.label())
    b = ContextBundle(scope=Scope(kind="UNIVERSE"), as_of=RUN)
    texts += [c["summary"] for c in b.chips()]
    for name in ("context_bundle_sample.json", "scenario_view_nifty50.json",
                 "scenario_view_sector.json", "scenario_view_stock.json"):
        texts.append((FIXTURES / name).read_text(encoding="utf-8"))
    assert len(texts) > 15
    for t in texts:
        assert not BANNED.search(t), f"banned wording in: {t[:120]}"
