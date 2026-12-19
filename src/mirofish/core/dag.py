"""Dependency graph resolution.

Reads config/dag.yaml, validates it, and produces an execution plan: a list of
"waves", where every agent inside a wave is independent and can run
concurrently. Cycles and unknown nodes are caught here, before anything runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mirofish.core.exceptions import DAGError

__all__ = ["DAGError", "Node", "ExecutionPlan", "build_plan", "to_mermaid"]


@dataclass(frozen=True)
class Node:
    name: str
    agent_id: int
    layer: int
    depends_on: tuple[str, ...] = ()
    barrier: bool = False


@dataclass
class ExecutionPlan:
    waves: list[list[str]] = field(default_factory=list)
    nodes: dict[str, Node] = field(default_factory=dict)

    @property
    def order(self) -> list[str]:
        return [n for wave in self.waves for n in wave]

    @property
    def max_parallelism(self) -> int:
        return max((len(w) for w in self.waves), default=0)

    def dependents_of(self, name: str) -> list[str]:
        return sorted(n.name for n in self.nodes.values() if name in n.depends_on)

    def transitive_dependents(self, name: str) -> set[str]:
        """Everything that becomes unrunnable if `name` produces nothing."""
        out: set[str] = set()
        frontier = [name]
        while frontier:
            cur = frontier.pop()
            for dep in self.dependents_of(cur):
                if dep not in out:
                    out.add(dep)
                    frontier.append(dep)
        return out

    def render(self) -> str:
        lines = [f"Execution plan: {len(self.nodes)} agents in {len(self.waves)} waves"]
        for i, wave in enumerate(self.waves, 1):
            lines.append(f"\n  Wave {i}  (parallel x{len(wave)})")
            for name in wave:
                node = self.nodes[name]
                deps = ", ".join(node.depends_on) or "-"
                flag = " [barrier]" if node.barrier else ""
                lines.append(f"    [{node.agent_id:>2}] L{node.layer} {name}{flag}")
                lines.append(f"          depends on: {deps}")
        return "\n".join(lines)


def build_plan(spec: dict[str, dict[str, Any]]) -> ExecutionPlan:
    """Validate the graph and topologically sort it into parallel waves."""
    nodes: dict[str, Node] = {}
    for name, meta in spec.items():
        deps = tuple(meta.get("depends_on", []) or [])
        nodes[name] = Node(
            name=name,
            agent_id=int(meta.get("id", 0)),
            layer=int(meta.get("layer", 0)),
            depends_on=deps,
            barrier=bool(meta.get("barrier", False)),
        )

    # unknown dependency check
    for node in nodes.values():
        for dep in node.depends_on:
            if dep not in nodes:
                raise DAGError(f"agent '{node.name}' depends on unknown agent '{dep}'")

    # duplicate id check - ids appear in the report, they must be unique
    seen_ids: dict[int, str] = {}
    for node in nodes.values():
        if node.agent_id in seen_ids:
            raise DAGError(
                f"duplicate agent id {node.agent_id}: "
                f"'{seen_ids[node.agent_id]}' and '{node.name}'"
            )
        seen_ids[node.agent_id] = node.name

    # Kahn's algorithm, level by level
    remaining = {n: set(node.depends_on) for n, node in nodes.items()}
    waves: list[list[str]] = []
    done: set[str] = set()

    while remaining:
        ready = sorted(n for n, deps in remaining.items() if not (deps - done))
        if not ready:
            cycle = _find_cycle(nodes)
            raise DAGError(f"dependency cycle detected: {' -> '.join(cycle)}")
        waves.append(ready)
        done.update(ready)
        for n in ready:
            del remaining[n]

    return ExecutionPlan(waves=waves, nodes=nodes)


def _find_cycle(nodes: dict[str, Node]) -> list[str]:
    """DFS to produce a readable cycle path for the error message."""
    WHITE, GREY, BLACK = 0, 1, 2
    colour = dict.fromkeys(nodes, WHITE)
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        colour[n] = GREY
        stack.append(n)
        for dep in nodes[n].depends_on:
            if colour.get(dep) == GREY:
                idx = stack.index(dep)
                return stack[idx:] + [dep]
            if colour.get(dep) == WHITE:
                found = visit(dep)
                if found:
                    return found
        colour[n] = BLACK
        stack.pop()
        return None

    for n in nodes:
        if colour[n] == WHITE:
            found = visit(n)
            if found:
                return found
    return ["<unknown>"]


def to_mermaid(plan: ExecutionPlan) -> str:
    """Emit the graph as Mermaid - handy for slides and the HTML report."""
    layer_names = {
        1: "L1 Data Collection",
        2: "L2 Analytics",
        3: "L3 Intelligence",
        4: "L4 Expert Swarm",
        5: "L5 Decision",
    }
    lines = ["graph TD"]
    by_layer: dict[int, list[Node]] = {}
    for node in plan.nodes.values():
        by_layer.setdefault(node.layer, []).append(node)

    for layer in sorted(by_layer):
        lines.append(f'  subgraph {layer_names.get(layer, f"Layer {layer}")}')
        for node in sorted(by_layer[layer], key=lambda n: n.agent_id):
            lines.append(f'    {node.name}["{node.agent_id}. {node.name}"]')
        lines.append("  end")

    for node in plan.nodes.values():
        for dep in node.depends_on:
            lines.append(f"  {dep} --> {node.name}")
    return "\n".join(lines)
