# MiroFish

A layered multi-agent swarm for Indian equity market intelligence. Eighteen agents
across five layers, wired by a declarative DAG, producing an auditable, descriptive market read
with an explicit statement of how much it should be trusted.

> **This is a research system, not investment advice.** It is not SEBI-registered.
> See [`docs/compliance.md`](docs/compliance.md).

---

## Quick start

```bash
make install-dev          # venv + all extras
make demo                 # full 18-agent run, synthetic data, no API keys
make graph                # print the resolved execution plan
make test                 # unit + integration tests
```

`make demo` runs the entire pipeline offline and writes an HTML report to
`data/runs/`. No credentials, no network. That is the fastest way to see the
system work end to end.

To run against live data, copy `.env.example` to `.env`, add your keys, and:

```bash
mirofish doctor           # shows exactly which sources are live vs stubbed
mirofish run --report
```

---

## Architecture

```
Layer 1  DATA COLLECTION      [1] market_data      [2] corporate_events
                              [3] macro_data       [4] news_sentiment
                                        |
Layer 2  ANALYTICS            [5] technical_analysis  [6] market_breadth
                              [7] sector_rotation
                                        |
                              [8] feature_engineering   <- barrier
                                        |
Layer 3  INTELLIGENCE         [9] market_regime    [10] risk_assessment
                                        |
Layer 4  EXPERT SWARM         [13] economist       [14] quant_trader
                              [15] fundamental_analyst
                              [16] institutional_behavior
                                        |
Layer 3  (cont.)              [11] mirofish_scenario    <- consults the swarm
                              [12] swarm_consensus      <- aggregates + calibrates
                                        |
Layer 5  DECISION             [17] decision_intelligence
                              [18] explanation
```

Execution order is **not** hardcoded. It is declared in
[`config/dag.yaml`](config/dag.yaml), topologically sorted at runtime, and executed
in parallel waves — 8 waves, maximum parallelism 6. `mirofish graph` prints the
resolved plan; `mirofish graph --mermaid` emits a diagram.

Full detail: [`docs/architecture.md`](docs/architecture.md).

---

## Two kinds of agent, one interface

All eighteen implement the same contract — `async def run(ctx) -> AgentOutput` —
but they are implemented differently:

| | Layers 1–2 | Layers 3–5 |
|---|---|---|
| Base class | `DeterministicAgent` | `ReasoningAgent` |
| Backed by | pure computation | Gemini, schema-enforced |
| Reproducible | yes, byte-identical | no |
| Count | 11 | 7 |

RSI, VaR, advance/decline and relative strength have exactly one correct value.
Computing them with a language model would add cost, latency, and the possibility
of a wrong number that looks plausible. Regime judgement, scenario generation and
expert reasoning genuinely require a model.

This split is a deliberate design decision, recorded in
[`docs/adr/0002-deterministic-vs-reasoning-agents.md`](docs/adr/0002-deterministic-vs-reasoning-agents.md).
Every agent still registers, appears in the DAG, and emits evidence identically —
the swarm is eighteen agents, not eleven scripts and seven agents.

---

## What makes the output trustworthy

**Typed contracts between agents.** No agent passes a raw dict. Every output is a
Pydantic model with `extra="forbid"`, so schema drift fails loudly instead of
propagating. Every LLM response is validated against a schema before it is allowed
into the run — invalid output triggers a repair prompt, then raises.

**Confidence is not asserted, it is measured.** `SwarmConsensusOutput` carries both
`raw_confidence` (what the swarm says) and `calibrated_confidence` (that number
mapped through a model fitted on realised outcomes). Until `mirofish backtest` has
been run, `is_calibrated` is `False` and the whole system — report, explanation,
decision — is required to say so. An uncalibrated LLM confidence is a
self-assessment, not a probability.

**The system is allowed to stand aside.** If actionable confidence falls below
`min_confidence_to_act` (55%), Agent 17 states no directional view and says why.
`acted=False` is a valid output. Agent 17's output is descriptive: a market stance,
sector leans (STRONGER / NEUTRAL / WEAKER than the market) and watch items. It
carries no buy/sell, sizing or exposure instructions.

**Disagreement is measured, not smoothed.** The consensus agent computes Shannon
entropy over the participants' views. A contested swarm caps confidence at 0.55
regardless of what the LLM claims.

**Every claim is traceable.** Agent 18 assembles the `Evidence` objects that the
other seventeen produced and narrates them. It is instructed not to introduce facts
outside that chain, and the chain is serialised into the run artifact so the
narration can be checked against it.

---

## Validation

```bash
mirofish backtest --start 2010-01-01 --end 2024-12-31
```

Walk-forward over the local 20-year archive, no lookahead, no network. Reports
directional accuracy, Brier score, Brier *skill* score (vs the base rate),
expected calibration error, and a reliability curve — then fits a calibration
model and saves it.

It also scores the directional read against two naive baselines on the same dates:
trailing 12-month benchmark momentum (up if positive) and the always-up base rate.
The report gives accuracy and Brier for all three, a block-bootstrap confidence
interval for the accuracy difference (overlapping horizons make a naive interval
too narrow), and a plain verdict line such as "does not beat 12-month momentum".
First run on the Nifty 50 index (2018-2026, 21-day horizon, 187 directional calls,
roughly 37 effective independent samples): the rule-based path scored 55.6%
accuracy against 54.0% for momentum and 67.9% for always-up. It does not beat
either, so treat the decision layer as description, not signal.

The headline number is the **overconfidence gap**: mean stated confidence minus
realised accuracy. If the system says 80% and is right 55% of the time, that shows
up as `+0.25` and calibration corrects it.

`fit_best()` refuses to fit on fewer than 60 samples and returns `None` if no
method beats the raw confidences. Leaving the system honestly uncalibrated is
better than shipping a calibration model that is itself noise.

Detail: [`docs/validation.md`](docs/validation.md).

---

## Data sources — what is actually live

| Source | Serves | Status |
|---|---|---|
| Local 20yr archive | OHLCV | primary; always available, no network |
| FMP | OHLCV, fundamentals, earnings, FX | live with `FMP_API_KEY` |
| NSE | India VIX, indices, A/D, FII/DII | unofficial endpoints; degrades cleanly |
| RBI | repo rate, G-sec yields | static table + optional endpoint |
| MoSPI | CPI, GDP | optional endpoint; reports missing if absent |
| RSS | news | live |
| Gemini | 7 reasoning agents | live with `GEMINI_API_KEY` |

India's official macro sources publish HTML and Excel, not JSON APIs, and NSE has
no public API at all. Rather than pretend otherwise, those providers report their
gaps and the feature vector's `coverage` number reflects them honestly.
`mirofish doctor` prints the live/stubbed status of everything.

Detail: [`docs/data_sources.md`](docs/data_sources.md).

---

## Commands

```
mirofish doctor                  what is live vs stubbed
mirofish graph [--mermaid]       resolved execution plan
mirofish agents                  inventory of the swarm
mirofish run --offline --report  full pipeline, synthetic data
mirofish run --report --save     live run, HTML report, persist to DuckDB
mirofish agent market_regime     one agent plus its dependencies
mirofish backtest                walk-forward validation, fit calibration
mirofish calibrate               refit from the live forecast log
mirofish load-history <path>     index your 20yr archive into DuckDB
```

---

## Layout

```
config/           dag.yaml, agents.yaml, universe.yaml, settings.yaml
src/mirofish/
  core/           agent base classes, RunContext blackboard, DAG orchestrator
  contracts/      Pydantic schemas - the typed interfaces between agents
  providers/      FMP, NSE, RBI, MoSPI, RSS, local history, synthetic
  llm/            Gemini client, prompt loader, schema guard, token budget
  indicators/     pure functions: RSI, EMA, MACD, ADX, ATR, VaR, drawdown
  agents/         the eighteen, by layer
  prompts/        versioned .j2 templates
  backtest/       walk-forward, calibration, scoring metrics
  storage/        DuckDB + parquet
  reporting/      HTML report
docs/             architecture, agent catalog, validation, ADRs
tests/            unit + integration
```

---

## Known limitations

Stated plainly, because a panel will find them anyway:

1. **The directional read has not beaten a naive baseline.** See Validation. The
   decision layer is descriptive (a stance, sector leans relative to the market,
   things to monitor) and gives no buy, sell, sizing or exposure instructions.
2. **No calibration model ships with the repo.** It must be fitted from your own
   history. Until then, confidence figures are self-assessments.
3. **Buyback coverage for India is effectively absent** from FMP. The system
   distinguishes "no events" from "no coverage" rather than reporting zero.
4. **Backtest uses the deterministic path only.** Running thousands of historical
   dates through an LLM is expensive and non-reproducible; the LLM's marginal
   contribution over the rule-based core is not yet measured.
5. **Overlapping forecast horizons** mean backtest samples are not independent.
   Treat significance claims cautiously; the baseline comparison uses a block
   bootstrap, which only approximately corrects for this.
6. **Institutional behaviour is inferred**, not observed. Agent 16 works from
   breadth and rotation footprints and says so.
7. **No transaction costs, slippage, or taxes** are modelled anywhere.

---

MiroFish v0.1.0
