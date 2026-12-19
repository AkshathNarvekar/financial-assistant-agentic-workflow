# ADR 0002 — Deterministic and reasoning agents share one interface

**Status:** Accepted
**Date:** 2026-08-05

## Context

The original design called all eighteen components "agents", implying all
eighteen would be LLM-driven. But the work they do is not the same kind of work:

- Computing RSI(14) has exactly one correct answer.
- Judging whether a macro print changes the regime does not.

Wrapping the first kind in an LLM call adds cost, latency, and — most seriously —
the possibility of a wrong number that reads as plausible. An agent that reports
"RSI is 61" when it is 47 is worse than useless, because everything downstream
trusts it.

But collapsing Layers 1–2 into "just scripts" loses something real: uniform
telemetry, uniform failure policy, uniform evidence emission, and the ability to
reason about the system as one swarm.

## Decision

**One interface, two implementations.**

All eighteen subclass `Agent` and implement `async def run(ctx) -> AgentOutput`.
They all register, appear in the DAG, emit `Evidence`, and produce telemetry.

Two intermediate base classes specialise the implementation:

| | `DeterministicAgent` | `ReasoningAgent` |
|---|---|---|
| Layers | 1–2 | 3–5 |
| LLM | none | Gemini, schema-enforced |
| Reproducible | byte-identical | no |
| Count | 11 | 7 |

## Rationale

**Cost and latency.** Roughly 70% fewer LLM calls than an all-LLM design, and
Layers 1–2 run in milliseconds instead of seconds.

**Correctness.** A deterministic agent cannot hallucinate a number. The entire
class of "plausible but wrong figure propagates downstream" is eliminated for
Layers 1–2.

**Testability.** Deterministic agents can be tested against known-good values.
`tests/unit/test_indicators.py` asserts that monotonically rising prices pin RSI
at 100 — a test you cannot write against a language model.

**Backtest integrity.** This is the strongest argument. Because Layers 1–2 are
reproducible, when a walk-forward result changes you know it was the model or the
data — not sampling noise from an LLM. An all-LLM pipeline cannot be backtested
meaningfully at reasonable cost.

**Defensibility.** "Why are you paying a language model to compute an EMA?" has a
clean answer: we are not.

## Consequences

**Good**
- Cheap, fast, reproducible lower layers.
- LLM effort concentrated where judgement is genuinely required.
- The swarm is still eighteen agents by every structural measure.

**Bad**
- Two base classes to understand instead of one.
- The boundary is a judgement call. News sentiment sits in Layer 1 but is
  LLM-backed, because scoring "RBI holds, flags food inflation risk" is judgement
  rather than lookup. Risk assessment sits in Layer 3 but is deterministic,
  because VaR has a definition.

**Consequence worth naming:** `ReasoningAgent.offline_fallback()` is abstract —
every LLM-backed agent *must* implement a rule-based stand-in. This is more work
per agent, and it buys two things: the full pipeline runs with zero credentials
(so it is demoable anywhere), and the LLM's marginal contribution becomes
measurable as a delta against its own fallback.

## Alternatives rejected

**All eighteen LLM-backed.** More expensive, slower, unbacktestable, and
introduces hallucination risk into arithmetic.

**Only the 7 reasoning components called "agents".** Loses uniform telemetry and
evidence, and makes the architecture harder to explain, not easier.
