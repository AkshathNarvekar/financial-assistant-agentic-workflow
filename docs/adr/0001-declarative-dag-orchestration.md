# ADR 0001 — Declarative DAG orchestration

**Status:** Accepted
**Date:** 2026-08-05

## Context

Eighteen agents with real dependencies between them. Ordering had to live
somewhere. Three options:

1. **Hardcoded async chain** — write the `await` sequence in Python.
2. **Event bus** — agents publish and subscribe to topics.
3. **Declarative DAG** — agents declare dependencies in config; a resolver
   computes the order.

## Decision

Declarative DAG in `config/dag.yaml`, topologically sorted at runtime into
parallel waves.

## Rationale

**Against the hardcoded chain.** Ordering becomes code, so changing it is a code
change and a review. Parallelism has to be hand-written per wave and is easy to
get subtly wrong. Worst of all, you cannot run a sub-graph in isolation — testing
Agent 9 means running Agents 1–8 by hand.

**Against the event bus.** No global view of the graph, so cycles are discovered
at runtime rather than at load. Barrier semantics ("wait for all four experts")
are awkward. Debugging becomes tracing messages instead of reading a file.

**For the DAG.** Ordering is data. `mirofish graph` prints the plan. `mirofish
agent market_regime` runs one agent plus exactly its transitive dependencies.
Cycles, unknown nodes and duplicate IDs are caught by `build_plan()` before
anything executes. Parallelism falls out of the topology rather than being
hand-maintained.

## Consequences

**Good**
- Adding an agent is one class plus two YAML entries; the orchestrator is untouched.
- `to_mermaid()` generates the architecture diagram from the actual config, so
  documentation cannot drift from behaviour.
- Sub-graph execution makes each layer independently testable.

**Bad**
- Indirection: the execution order is not visible in the Python.
- The YAML can express graphs the agents cannot honour (declaring a dependency
  the agent never reads). Contracts catch most of this; not all.

**Mitigations**
- `tests/unit/test_dag.py` asserts properties of the shipped graph — 18 agents,
  IDs 1–18, feature engineering before all reasoning agents, experts before
  scenario and consensus, explanation last, barriers declared where required.
