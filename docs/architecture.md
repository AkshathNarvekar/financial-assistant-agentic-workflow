# Architecture

## The problem this shape solves

Eighteen agents that call each other directly is 18×17 possible edges and an
untestable tangle. MiroFish avoids that with three structural decisions:

1. **A declarative DAG.** Agents never invoke each other. They declare
   dependencies in `config/dag.yaml`; the orchestrator resolves the order.
2. **A blackboard.** Agents read from and write to a shared, append-only
   `RunContext`. Agent 14 does not know Agent 5 exists; it knows there is a
   `TechnicalAnalysisOutput` on the board.
3. **A narrow waist.** Everything from Layers 1–2 collapses into one
   `FeatureVector` at Agent 8. Everything downstream reads that. Adding a data
   source means changing Layer 1 and the feature builder — nothing else.

## Execution model

```
config/dag.yaml -> build_plan() -> ExecutionPlan(waves) -> Orchestrator.run()
```

`build_plan()` validates the graph (cycles, unknown nodes, duplicate IDs) and
topologically sorts it into **waves**. Every agent in a wave is independent and
runs concurrently under `asyncio.gather`, bounded by `run.max_concurrency`.

The shipped graph resolves to 8 waves with a maximum parallelism of 6:

| Wave | Agents |
|---|---|
| 1 | market_data, corporate_events, macro_data, news_sentiment |
| 2 | technical_analysis, market_breadth, sector_rotation |
| 3 | feature_engineering |
| 4 | market_regime, risk_assessment, economist, quant_trader, fundamental_analyst, institutional_behavior |
| 5 | mirofish_scenario |
| 6 | swarm_consensus |
| 7 | decision_intelligence |
| 8 | explanation |

Run `mirofish graph` to confirm — the table above is derived from the same
config the orchestrator reads, so it cannot silently drift.

### Barriers

Most agents can proceed on partial input — Agent 8 will build a feature vector
from whatever Layer 1 delivered and record the gaps. Four agents cannot:

| Agent | Why it is a barrier |
|---|---|
| `feature_engineering` | a feature vector missing half its inputs would silently mislead everything downstream |
| `mirofish_scenario` | scenarios built from two of four experts are not the swarm's view |
| `swarm_consensus` | consensus requires a quorum, enforced by `min_experts_required` |
| `explanation` | an audit trail with holes is not an audit trail |

If a barrier's dependencies are missing, the agent is **skipped** (not failed) and
the reason is recorded in `ctx.skipped`.

### Failure policy

Each agent declares `fail_policy` in `config/agents.yaml`:

- `degrade` (default) — on failure, call `degraded_output()`. If that returns
  something usable it is marked `DataQuality.MISSING`, a warning is attached, and
  the run continues.
- `fail_run` — abort the whole run. Only `market_data` uses this: with no prices
  there is nothing to reason about, and a confident-sounding run built on no data
  is the worst possible outcome.

### Budget enforcement

The orchestrator accumulates LLM cost after each wave. On breaching
`llm.max_run_cost_usd` it sets `ctx.budget_exhausted`, and every remaining
reasoning agent's `use_llm()` returns `False` — they fall back to rule-based
logic rather than failing. The explanation agent is required to disclose this.

## The agent contract

```python
class Agent(ABC):
    name: ClassVar[str]
    agent_id: ClassVar[int]
    layer: ClassVar[int]
    output_model: ClassVar[type[AgentOutput]]

    async def run(self, ctx: RunContext) -> AgentOutput: ...
    def degraded_output(self, ctx, reason) -> AgentOutput | None: ...
```

`Agent.execute()` wraps `run()` with timeout, retry with backoff, telemetry
capture, and failure policy — so no individual agent implements any of it.

Two subclasses specialise it:

**`DeterministicAgent`** (Layers 1–2) — no LLM. Guarantees byte-identical output
for identical input, which is what makes the backtest trustworthy: when a
walk-forward result changes you know it was the model or the data, not sampling
noise.

**`ReasoningAgent`** (Layers 3–5) — Gemini-backed, with three inherited
properties:
- `think()` renders a Jinja prompt, calls the model, and parses the reply into a
  Pydantic schema. Invalid output triggers a repair prompt showing the model its
  own error; persistent failure raises `SchemaViolation`.
- `offline_fallback()` is **abstract** — every reasoning agent must implement a
  rule-based stand-in. This is why the full 18-agent pipeline runs with zero
  credentials, and why the LLM's marginal contribution is measurable as a delta.
- Token usage and cost accumulate onto the run context.

## Data flow

```
Layer 1 ──> raw provider payloads, each stamped with DataQuality
              (LIVE / CACHED / LOCAL / SYNTHETIC / MISSING)
Layer 2 ──> indicators, breadth, relative strength
              └─> FeatureVector  +  narrative_summary
Layer 3/4 ─> read the narrative_summary, not raw JSON
Layer 5 ──> read the Evidence chain
```

The `narrative_summary` matters more than it looks. Handing an LLM 40 kB of
nested JSON and hoping it extracts the right numbers is how you get confident
nonsense. Agent 8 produces a dense, numeric, adjective-free digest; every
reasoning agent reads that and cites fields by name.

## Provenance

Every Layer 1 payload carries a `DataQuality` grade, and it propagates. If
market data is `SYNTHETIC`, the consensus agent caps confidence at 0.4, the
report shows a banner, and the explanation agent is required to include an
offline caveat. Provenance is not decoration — it changes behaviour.

## Evidence

Every agent attaches `Evidence` objects to its output: a claim, a value, an
as-of date, and a provenance grade. Agent 18 collects them in agent-ID order and
narrates them, instructed to introduce no facts outside that chain. The chain is
serialised into the run artifact so the prose can be checked against it.

## Extending the system

Adding a nineteenth agent:

1. Subclass `DeterministicAgent` or `ReasoningAgent`, decorate with `@register`.
2. Define its output contract in `contracts/`.
3. Add a node to `config/dag.yaml` and a block to `config/agents.yaml`.

Nothing in the orchestrator, consensus, decision, or explanation layer changes.
If the new agent emits an `Opinion`, the consensus agent will aggregate it
without modification — that is the payoff of the uniform contract.

## Why these choices

| Decision | Alternative | Why |
|---|---|---|
| Declarative DAG | hardcoded `await` chain | ordering becomes config; sub-graphs testable in isolation |
| Blackboard | direct agent calls | O(n) interfaces instead of O(n²) |
| Pydantic contracts | dicts | schema drift fails at the boundary, not three agents later |
| Deterministic Layers 1–2 | LLM everywhere | ~70% lower cost, faster, no hallucinated numbers, reproducible backtest |
| Feature vector waist | each agent reads raw data | one place to change when a source changes |
| Mandatory offline fallbacks | fail without keys | full pipeline demoable anywhere; LLM contribution measurable |
| Calibration gate | trust stated confidence | an uncalibrated confidence is not a probability |
