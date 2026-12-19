"""Event-simulation core: analogue study, grounding, catalogue. All offline.

Prices are a fixed fake series (constant drift plus known one-day jumps) so every
expected number can be computed by hand.
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from mirofish.agents.layer3_intelligence.event_analogue_agent import (
    EventAnalogueAgent,
    base_index,
    load_catalogue,
    quantile,
    run_event_study,
)
from mirofish.agents.layer3_intelligence.mirofish_scenario_agent import (
    MiroFishScenarioAgent,
)
from mirofish.contracts.base import DataQuality
from mirofish.contracts.shock import (
    SECTOR_NAMES,
    AnalogueMatch,
    AnalogueStat,
    CatalogueEvent,
    EventAnalogueOutput,
    EventShock,
    GroundedScenario,
    GroundedScenarioSet,
    ReturnBand,
    ScenarioBand,
    ShockType,
)
from mirofish.core.context import RunContext

DRIFT = 0.0003
HORIZONS = (1, 5, 21, 63)
AS_OF = date(2026, 6, 30)
CATALOGUE_PATH = Path(__file__).resolve().parents[2] / "config" / "events.yaml"


# -- fake data -----------------------------------------------------------------
def make_series(jumps: dict[date, float] | None = None, end: date = AS_OF):
    """Weekday series from 2007-09-17: +DRIFT daily, plus a jump on the first
    session on/after each key of `jumps` (fractional, e.g. 0.04)."""
    jumps = dict(jumps or {})
    dates: list[date] = []
    d = date(2007, 9, 17)
    while d <= end:
        if d.weekday() < 5:
            dates.append(d)
        d += timedelta(days=1)
    closes: list[float] = []
    price = 1000.0
    pending = sorted(jumps)
    for day in dates:
        price *= 1 + DRIFT
        while pending and day >= pending[0]:
            price *= 1 + jumps[pending.pop(0)]
        closes.append(price)
    return dates, closes


def cat(eid: str, when: date, typ: ShockType = ShockType.BUDGET, after_close: bool = False):
    return CatalogueEvent(
        id=eid, title=f"Event {eid}", event_type=typ, event_date=when,
        after_close=after_close, source_url="https://example.com/x",
        verified_on=date(2026, 10, 21),
    )


def expected(jump: float, h: int) -> float:
    return round(((1 + DRIFT) ** h * (1 + jump) - 1) * 100.0, 3)


JUMPS = {
    date(2010, 2, 1): 0.04,
    date(2013, 2, 28): -0.02,
    date(2016, 2, 29): 0.01,
    date(2022, 2, 1): 0.03,
}
CATALOGUE = [
    cat("a", date(2010, 2, 1)),
    cat("b", date(2013, 2, 28)),
    cat("c", date(2016, 2, 29)),
    cat("d", date(2022, 2, 1)),
    cat("recent", date(2026, 5, 4)),                       # < 63 sessions before AS_OF
    cat("other_type", date(2018, 6, 6), ShockType.RATE_DECISION),
]
SHOCK = EventShock(
    title="Hypothetical budget", event_type=ShockType.BUDGET, event_date=date(2026, 6, 1)
)


def agent_with(config, dates, closes, catalogue, quality=DataQuality.LOCAL_HISTORY):
    agent = EventAnalogueAgent(config)
    agent._load_history = lambda ctx: (dates, closes, quality, None)   # type: ignore[method-assign]
    agent._catalogue = lambda: catalogue                                # type: ignore[method-assign]
    return agent


def run(agent, ctx):
    return asyncio.run(agent.run(ctx))


# -- helpers ---------------------------------------------------------------------
class TestHelpers:
    def test_quantile_matches_linear_interpolation(self):
        assert quantile([1, 2, 3, 4], 0.5) == 2.5
        assert quantile([1, 2, 3, 4], 0.25) == 1.75
        assert quantile([5], 0.75) == 5

    def test_base_index_conventions(self):
        ds = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]
        assert base_index(ds, date(2024, 1, 2), after_close=False) == 0
        assert base_index(ds, date(2024, 1, 2), after_close=True) == 1
        assert base_index(ds, date(2024, 1, 1), after_close=False) is None
        # weekend-style gap: after_close uses last session on/before
        assert base_index(ds, date(2024, 1, 4), after_close=True) == 2


# -- analogue study --------------------------------------------------------------
class TestStudy:
    def setup_method(self):
        self.dates, self.closes = make_series(JUMPS)

    def study(self, as_of=AS_OF, catalogue=CATALOGUE, shock=SHOCK):
        return run_event_study(self.dates, self.closes, catalogue, shock, as_of, HORIZONS)

    def test_matches_same_type_only_with_exact_returns(self):
        res = self.study()
        ids = [a.event_id for a in res["analogues"]]
        assert ids == ["a", "b", "c", "d"]
        a = res["analogues"][0]
        for h in HORIZONS:
            assert a.returns_pct[h] == pytest.approx(expected(0.04, h), abs=1e-3)

    def test_point_in_time_drops_unrealised_window(self):
        res = self.study()
        assert "recent" not in [a.event_id for a in res["analogues"]]
        assert res["n_not_realised"] == 1

    def test_future_prices_never_read(self):
        as_of = date(2020, 12, 31)
        clean = self.study(as_of=as_of)
        # corrupt every price after as_of: result must be identical
        poisoned = [c if d <= as_of else c * 50 for d, c in zip(self.dates, self.closes)]
        res = run_event_study(self.dates, poisoned, CATALOGUE, SHOCK, as_of, HORIZONS)
        assert [a.model_dump() for a in res["analogues"]] == [
            a.model_dump() for a in clean["analogues"]
        ]
        assert [s.model_dump() for s in res["baseline_stats"]] == [
            s.model_dump() for s in clean["baseline_stats"]
        ]
        # events after the as_of cut-off cannot appear
        assert {a.event_id for a in clean["analogues"]} == {"a", "b", "c"}

    def test_event_just_inside_window_is_included(self):
        # 2020 as_of: event "c" (2016) is long realised; an event placed exactly 63
        # sessions before the last session qualifies, one session later does not.
        last = len(self.dates) - 1
        ok = self.dates[last - 63]
        late = self.dates[last - 62]
        res = self.study(catalogue=[cat("ok", ok), cat("late", late)])
        assert [a.event_id for a in res["analogues"]] == ["ok"]

    def test_shock_itself_excluded(self):
        same_day = cat("self", date(2013, 2, 28))
        shock = EventShock(
            title="Replay", event_type=ShockType.BUDGET, event_date=date(2013, 2, 28)
        )
        res = self.study(catalogue=CATALOGUE[:4] + [same_day], shock=shock)
        assert "b" not in [a.event_id for a in res["analogues"]]
        assert "self" not in [a.event_id for a in res["analogues"]]

    def test_stats_are_quantiles_of_matches(self):
        res = self.study()
        st = next(s for s in res["analogue_stats"] if s.horizon_days == 21)
        vals = sorted(expected(j, 21) for j in (0.04, -0.02, 0.01, 0.03))
        assert st.n == 4
        assert st.median == pytest.approx(quantile(vals, 0.5), abs=1e-3)
        assert st.p25 == pytest.approx(quantile(vals, 0.25), abs=1e-3)
        assert st.p75 == pytest.approx(quantile(vals, 0.75), abs=1e-3)

    def test_baseline_uses_all_days(self):
        res = self.study()
        base = next(s for s in res["baseline_stats"] if s.horizon_days == 5)
        assert base.n > 4000
        assert base.median == pytest.approx(expected(0.0, 5), abs=0.05)


# -- agent -------------------------------------------------------------------------
class TestAgent:
    def setup_method(self):
        self.dates, self.closes = make_series(JUMPS)

    def ctx(self, config, event=SHOCK):
        return RunContext(as_of=AS_OF, offline=True, config=config, event=event)

    def test_no_event_returns_warning_and_no_analogues(self, config):
        out = run(agent_with(config, self.dates, self.closes, CATALOGUE), self.ctx(config, None))
        assert "no event supplied" in out.warnings
        assert out.analogues == [] and out.n_analogues == 0
        assert out.baseline_stats and out.baseline_stats[0].n > 0   # baseline still given
        assert all(s.n == 0 for s in out.analogue_stats)

    def test_enough_analogues_not_low_sample(self, config):
        out = run(agent_with(config, self.dates, self.closes, CATALOGUE), self.ctx(config))
        assert out.n_analogues == 4 and not out.low_sample
        assert not any("LOW_SAMPLE" in w for w in out.warnings)
        band = out.band_for(21)
        assert band.source == "ANALOGUE_IQR" and band.n == 4
        assert band.lower == out.analogue_stat(21).p25
        assert any("Analogue:" in e.claim and e.url for e in out.evidence)

    def test_low_sample_flag_in_warnings_and_evidence(self, config):
        out = run(agent_with(config, self.dates, self.closes, CATALOGUE[:2]), self.ctx(config))
        assert out.n_analogues == 2 and out.low_sample
        assert any(w.startswith("LOW_SAMPLE") for w in out.warnings)
        assert any("LOW_SAMPLE" in e.claim for e in out.evidence)
        # small-n quantiles are shown but not used as the band
        assert out.band_for(21).source == "BASELINE_VOL"

    def test_type_with_no_history_is_low_sample(self, config):
        shock = EventShock(title="x", event_type=ShockType.OTHER, event_date=date(2026, 6, 1))
        out = run(agent_with(config, self.dates, self.closes, CATALOGUE), self.ctx(config, shock))
        assert out.n_analogues == 0 and out.low_sample

    def test_synthetic_history_is_labelled(self, config):
        agent = agent_with(config, self.dates, self.closes, CATALOGUE, DataQuality.SYNTHETIC)
        out = run(agent, self.ctx(config))
        assert out.quality == DataQuality.SYNTHETIC
        assert any("SYNTHETIC" in w for w in out.warnings)

    def test_real_catalogue_and_synthetic_fallback_run_offline(self, config):
        # no monkeypatching of history: exercises the real loader's offline fallback
        config_obj = config
        agent = EventAnalogueAgent(config_obj)
        ctx = RunContext(as_of=date(2024, 6, 28), offline=True, config=config_obj, event=SHOCK)
        out = run(agent, ctx)
        assert out.agent_id == 19 and out.catalogue_size >= 25
        if out.quality == DataQuality.SYNTHETIC:
            assert any("SYNTHETIC" in w for w in out.warnings)


# -- grounding of the scenario agent ------------------------------------------------
def _gs(name, band, direction="NEUTRAL", p=0.3, h=21):
    return GroundedScenario(
        name=name, probability=p, narrative="n", market_direction=direction,
        band=band, horizon_days=h,
    )


class TestGrounding:
    BAND = ReturnBand(horizon_days=21, lower=-3.0, central=1.0, upper=4.0,
                      source="ANALOGUE_IQR", n=5)

    def test_clip_to_band(self):
        assert self.BAND.clip(-15.0) == -3.0
        assert self.BAND.clip(25.0) == 4.0
        assert self.BAND.clip(2.0) == 2.0
        assert self.BAND.clip(float("nan")) == 1.0

    def test_llm_schema_cannot_carry_a_magnitude(self):
        with pytest.raises(ValidationError):
            GroundedScenario(
                name="x", probability=0.5, narrative="n", market_direction="BULLISH",
                band="UPPER", horizon_days=21, expected_move_pct=-15.0,
            )

    def test_ground_scenarios_sets_band_anchored_moves(self):
        ss = GroundedScenarioSet(
            scenarios=[
                _gs("up", ScenarioBand.UPPER, "BULLISH", 0.3),
                _gs("mid", ScenarioBand.CENTRAL, "NEUTRAL", 0.4),
                _gs("down", ScenarioBand.LOWER, "BEARISH", 0.3, h=63),
            ],
            base_case="mid", key_uncertainty="k",
        )
        bands = {21: self.BAND,
                 63: ReturnBand(horizon_days=63, lower=-9.0, central=2.0, upper=8.0,
                                source="ANALOGUE_IQR", n=5)}
        warns: list[str] = []
        out = {s.name: s for s in MiroFishScenarioAgent.ground_scenarios(ss, bands, warns)}
        assert out["up"].expected_move_pct == 4.0
        assert out["mid"].expected_move_pct == 1.0
        assert out["down"].expected_move_pct == -9.0 and out["down"].horizon_days == 63
        assert warns == []
        for s in out.values():
            b = bands[s.horizon_days]
            assert b.lower <= s.expected_move_pct <= b.upper

    def test_direction_band_mismatch_is_warned(self):
        ss = GroundedScenarioSet(
            scenarios=[_gs("bad", ScenarioBand.LOWER, "BULLISH", 0.5),
                       _gs("ok", ScenarioBand.UPPER, "BULLISH", 0.5)],
            base_case="ok", key_uncertainty="k",
        )
        warns: list[str] = []
        MiroFishScenarioAgent.ground_scenarios(ss, {21: self.BAND}, warns)
        assert len(warns) == 1 and "bad" in warns[0]

    def _analogue_output(self, n: int, low: bool) -> EventAnalogueOutput:
        stats = [AnalogueStat(horizon_days=h, n=n, median=1.0, p25=-2.0, p75=5.0)
                 for h in HORIZONS]
        base = [AnalogueStat(horizon_days=h, n=4000, median=0.5, p25=-1.0, p75=2.0)
                for h in HORIZONS]
        return EventAnalogueOutput(
            agent_name="event_analogue", agent_id=19, as_of=AS_OF, event=SHOCK,
            benchmark="^NSEI", n_analogues=n, low_sample=low,
            analogue_stats=stats, baseline_stats=base, baseline_daily_vol_pct=1.0,
            analogues=[AnalogueMatch(event_id="a", name="A", event_date=date(2010, 2, 1),
                                     event_type=ShockType.BUDGET,
                                     returns_pct={h: 1.0 for h in HORIZONS})],
        )

    def test_offline_fallback_uses_analogue_quantiles(self, config):
        ctx = RunContext(as_of=AS_OF, offline=True, config=config, event=SHOCK)
        ctx.put("event_analogue", self._analogue_output(5, low=False))
        out = MiroFishScenarioAgent(config).offline_fallback(ctx)
        moves = sorted(s.expected_move_pct for s in out.scenarios)
        assert moves[0] == -2.0 and moves[-1] == 5.0           # p25 / p75 at 21d
        assert all(-2.0 <= m <= 5.0 for m in moves)
        assert any("Hypothetical budget" in s.narrative for s in out.scenarios)
        assert not any("bounded by baseline" in w for w in out.warnings)

    def test_offline_fallback_low_sample_uses_baseline_vol(self, config):
        ctx = RunContext(as_of=AS_OF, offline=True, config=config, event=SHOCK)
        ctx.put("event_analogue", self._analogue_output(2, low=True))
        out = MiroFishScenarioAgent(config).offline_fallback(ctx)
        sigma = 1.0 * 21 ** 0.5                                # daily 1% -> 21d sigma
        moves = sorted(s.expected_move_pct for s in out.scenarios)
        assert moves[0] == pytest.approx(0.5 - sigma, abs=0.01)
        assert moves[-1] == pytest.approx(0.5 + sigma, abs=0.01)
        assert any("bounded by baseline" in w for w in out.warnings)

    def test_offline_fallback_without_event_analogue_uses_feature_vol(self, config):
        ctx = RunContext(as_of=AS_OF, offline=True, config=config)
        out = MiroFishScenarioAgent(config).offline_fallback(ctx)
        sigma = 18.0 / 252 ** 0.5 * 21 ** 0.5                  # default vol 18%
        moves = sorted(s.expected_move_pct for s in out.scenarios)
        assert moves[0] == pytest.approx(-sigma, abs=0.01)
        assert moves[-1] == pytest.approx(sigma, abs=0.01)


# -- context / orchestrator ------------------------------------------------------------
class TestContextEvent:
    def test_context_carries_event(self, config):
        ctx = RunContext(as_of=AS_OF, offline=True, config=config, event=SHOCK)
        assert ctx.event is SHOCK
        assert ctx.summary()["event"]["event_type"] == "BUDGET"
        assert RunContext(as_of=AS_OF, config=config).event is None

    def test_simulate_event_puts_event_into_context(self, config):
        from mirofish.core.orchestrator import simulate_event

        ctx = simulate_event(
            {"title": "t", "event_type": "GEOPOLITICAL", "event_date": "2025-05-07"},
            as_of=date(2024, 6, 28), offline=True, only=["market_data"], config=config,
        )
        assert ctx.event is not None and ctx.event.event_type == ShockType.GEOPOLITICAL
        assert ctx.has("market_data")


# -- catalogue -------------------------------------------------------------------------
class TestCatalogue:
    def test_catalogue_schema_valid(self):
        events = load_catalogue(CATALOGUE_PATH)       # validates enum, dates, url
        assert 100 <= len(events) <= 150
        ids = [e.id for e in events]
        assert len(ids) == len(set(ids)), "duplicate ids"
        for e in events:
            assert e.source_url.startswith("http"), e.id
            assert isinstance(e.event_type, ShockType), e.id
            assert e.verified_on >= e.event_date, e.id
            assert e.title and e.description, e.id

    def test_catalogue_rejects_missing_source_and_bad_enum(self):
        base = dict(id="x", title="t", event_type="BUDGET", event_date="2020-02-01",
                    verified_on="2026-10-21")
        with pytest.raises(ValidationError):
            CatalogueEvent.model_validate(base)                          # no source_url
        with pytest.raises(ValidationError):
            CatalogueEvent.model_validate({**base, "source_url": "ftp://x"})
        with pytest.raises(ValidationError):
            CatalogueEvent.model_validate(
                {**base, "source_url": "https://x.y", "event_type": "WAR"}
            )

    def test_catalogue_covers_main_types(self):
        types = {e.event_type for e in load_catalogue(CATALOGUE_PATH)}
        assert {ShockType.BUDGET, ShockType.ELECTION, ShockType.RATE_DECISION,
                ShockType.GLOBAL_SHOCK} <= types

    def test_every_entry_has_source_valid_enum_and_no_future_date(self):
        events = load_catalogue(CATALOGUE_PATH)
        today = date.today()
        for e in events:
            assert e.source_url.startswith(("http://", "https://")), e.id
            assert isinstance(e.event_type, ShockType), e.id
            assert e.event_date <= today, f"{e.id} is dated in the future"
            assert e.event_date <= e.verified_on <= today, e.id

    def test_date_and_title_pairs_are_unique(self):
        events = load_catalogue(CATALOGUE_PATH)
        pairs = [(e.event_date, e.title.strip().lower()) for e in events]
        assert len(pairs) == len(set(pairs)), "duplicate (date, title)"
        assert len({e.source_url for e in events}) >= len(events) * 0.8   # sources are not copy-pasted

    def test_optional_fields_are_valid_where_given(self):
        events = load_catalogue(CATALOGUE_PATH)
        for e in events:
            assert e.direction in (None, "UP", "DOWN", "HOLD", "NONE"), e.id
            assert e.surprise in (None, "EXPECTED", "SURPRISE", "UNKNOWN"), e.id
            assert set(e.sectors) <= set(SECTOR_NAMES), e.id
            assert all(t == t.lower() and " " not in t for t in e.tags), e.id
            if e.magnitude is not None:
                assert e.magnitude.strip(), e.id
        # a rate decision always records which way it moved
        assert all(e.direction for e in events if e.event_type == ShockType.RATE_DECISION)

    def test_optional_fields_default_to_unset_so_old_entries_stay_valid(self):
        old = CatalogueEvent.model_validate(dict(
            id="x", title="t", event_type="BUDGET", event_date="2020-02-01",
            source_url="https://x.y", verified_on="2026-10-21"))
        assert old.direction is None and old.surprise is None and old.magnitude is None
        assert old.tags == [] and old.sectors == []

    def test_invalid_optional_fields_are_rejected(self):
        base = dict(id="x", title="t", event_type="BUDGET", event_date="2020-02-01",
                    source_url="https://x.y", verified_on="2026-10-21")
        for bad in ({"direction": "SIDEWAYS"}, {"surprise": "MAYBE"}, {"sectors": ["Tech"]},
                    {"sectors": ["Energy", "Energy"]}, {"tags": ["Has Space"]},
                    {"tags": ["ok", "ok"]}, {"tags": ["UPPER"]}):
            with pytest.raises(ValidationError):
                CatalogueEvent.model_validate({**base, **bad})
        ok = CatalogueEvent.model_validate({
            **base, "direction": "UP", "surprise": "SURPRISE", "magnitude": "50 bp",
            "tags": ["rbi", "repo-rate"], "sectors": ["Financial Services", "Real Estate"]})
        assert ok.direction == "UP" and ok.sectors == ["Financial Services", "Real Estate"]

    def test_each_named_type_has_at_least_five_entries(self):
        counts: dict[ShockType, int] = {}
        for e in load_catalogue(CATALOGUE_PATH):
            counts[e.event_type] = counts.get(e.event_type, 0) + 1
        for typ in ShockType:
            if typ == ShockType.OTHER:
                continue
            assert counts.get(typ, 0) >= 5, f"{typ.value} has only {counts.get(typ, 0)}"
