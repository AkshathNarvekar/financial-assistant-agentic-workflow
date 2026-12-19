"""DAG resolution: waves, cycles, and the real 18-agent graph."""

from __future__ import annotations

import pytest

from mirofish.core.dag import build_plan, to_mermaid
from mirofish.core.exceptions import DAGError


def spec(**agents):
    return {
        name: {"id": i + 1, "layer": 1, "depends_on": deps}
        for i, (name, deps) in enumerate(agents.items())
    }


class TestBuildPlan:
    def test_independent_agents_share_one_wave(self):
        plan = build_plan(spec(a=[], b=[], c=[]))
        assert len(plan.waves) == 1
        assert set(plan.waves[0]) == {"a", "b", "c"}

    def test_chain_produces_sequential_waves(self):
        plan = build_plan(spec(a=[], b=["a"], c=["b"]))
        assert plan.waves == [["a"], ["b"], ["c"]]

    def test_diamond(self):
        plan = build_plan(spec(a=[], b=["a"], c=["a"], d=["b", "c"]))
        assert plan.waves[0] == ["a"]
        assert set(plan.waves[1]) == {"b", "c"}
        assert plan.waves[2] == ["d"]

    def test_cycle_is_detected(self):
        with pytest.raises(DAGError, match="cycle"):
            build_plan(spec(a=["c"], b=["a"], c=["b"]))

    def test_unknown_dependency_is_rejected(self):
        with pytest.raises(DAGError, match="unknown agent"):
            build_plan(spec(a=["nonexistent"]))

    def test_duplicate_ids_are_rejected(self):
        bad = {
            "a": {"id": 1, "layer": 1, "depends_on": []},
            "b": {"id": 1, "layer": 1, "depends_on": []},
        }
        with pytest.raises(DAGError, match="duplicate agent id"):
            build_plan(bad)


class TestPlanQueries:
    def test_dependents(self):
        plan = build_plan(spec(a=[], b=["a"], c=["a"]))
        assert plan.dependents_of("a") == ["b", "c"]

    def test_transitive_dependents(self):
        plan = build_plan(spec(a=[], b=["a"], c=["b"], d=["c"]))
        assert plan.transitive_dependents("a") == {"b", "c", "d"}

    def test_order_covers_every_node(self):
        plan = build_plan(spec(a=[], b=["a"], c=["a"], d=["b", "c"]))
        assert sorted(plan.order) == ["a", "b", "c", "d"]


class TestRealGraph:
    """The shipped config/dag.yaml must be valid and correctly ordered."""

    @pytest.fixture(scope="class")
    def plan(self):
        from mirofish.core.config import get_config

        return build_plan(get_config().dag_spec())

    def test_has_twenty_one_agents(self, plan):
        assert len(plan.nodes) == 21

    def test_agent_ids_are_one_to_twenty_one(self, plan):
        assert sorted(n.agent_id for n in plan.nodes.values()) == list(range(1, 22))

    def test_event_impact_follows_analogue_and_precedes_explanation(self, plan):
        order = plan.order
        assert order.index("event_analogue") < order.index("event_impact") < order.index("explanation")

    def test_event_analogue_precedes_scenario(self, plan):
        assert plan.order.index("event_analogue") < plan.order.index("mirofish_scenario")

    def test_layer1_runs_first(self, plan):
        first = set(plan.waves[0])
        assert first == {"market_data", "corporate_events", "macro_data", "news_sentiment"}

    def test_feature_engineering_precedes_all_reasoning(self, plan):
        order = plan.order
        fe = order.index("feature_engineering")
        for downstream in (
            "market_regime", "economist", "quant_trader",
            "fundamental_analyst", "institutional_behavior",
        ):
            assert order.index(downstream) > fe

    def test_experts_precede_scenario_and_consensus(self, plan):
        order = plan.order
        latest_expert = max(
            order.index(e) for e in
            ["economist", "quant_trader", "fundamental_analyst", "institutional_behavior"]
        )
        assert order.index("mirofish_scenario") > latest_expert
        assert order.index("swarm_consensus") > latest_expert

    def test_explanation_is_last(self, plan):
        assert plan.order[-1] == "explanation"

    def test_barriers_declared_where_needed(self, plan):
        for name in ("feature_engineering", "mirofish_scenario", "swarm_consensus", "explanation"):
            assert plan.nodes[name].barrier, f"{name} must be a barrier agent"

    def test_mermaid_renders(self, plan):
        out = to_mermaid(plan)
        assert "graph TD" in out
        assert "market_data" in out
