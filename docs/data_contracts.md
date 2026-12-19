# Data contracts

Every value that crosses an agent boundary is a Pydantic model. No agent ever
passes a raw dict to another. This document explains why, and lists the contracts.

## Why typed contracts

Three failures they prevent:

1. **Silent schema drift.** All contracts derive from `StrictModel`, which sets
   `extra="forbid"`. A provider that renames a field, or an LLM that invents one,
   fails at the boundary rather than three agents later as a `KeyError` or, worse,
   a silently missing input.
2. **Invalid LLM output reaching the swarm.** Every reasoning agent's response is
   parsed into a schema. A scenario set whose probabilities sum to 1.4, or a
   conviction of 1.7, is rejected — the model gets a repair prompt showing its own
   error, and persistent failure raises rather than degrading quietly.
3. **Untyped aggregation.** Because every Layer 3/4 agent emits the same
   `Opinion`, the consensus agent can aggregate them without knowing what a
   persona is.

## The common currency: `Opinion`

```python
class Opinion(StrictModel):
    author: str
    direction: Direction                    # STRONG_BEARISH .. STRONG_BULLISH
    conviction: float                       # 0.0 - 1.0, enforced
    horizon_days: int                       # > 0, enforced
    rationale: str
    key_drivers: list[str]
    sector_views: dict[str, Direction]
    risks_to_view: list[str]
    evidence: list[Evidence]

    @property
    def signed_score(self) -> float:        # direction.score * conviction
```

Adding a fifth expert requires no change to consensus, decision, or explanation —
it just emits an `Opinion` like the other four.

## The narrow waist: `FeatureVector`

~40 flat, named, nullable numeric fields covering price, technicals, volatility,
breadth, sector, macro, events and news. Two consumers:

- `features` / `normalised` — numeric, for the backtester and calibration
- `narrative_summary` — a dense text digest, for the reasoning agents

`coverage()` reports the fraction of fields actually populated, and that number
propagates into every downstream prompt so agents can discount accordingly.

## Provenance: `DataQuality`

Attached to every output and propagated through the pipeline.

| Grade | Meaning |
|---|---|
| `LIVE` | fetched from a provider this run |
| `CACHED` | served from cache within TTL |
| `LOCAL` | from the 20-year archive |
| `SYNTHETIC` | generated offline — never valid for a real decision |
| `MISSING` | unavailable |

Provenance changes behaviour: `SYNTHETIC` anywhere caps consensus confidence at
0.4 and forces a caveat.

## Auditability: `Evidence`

```python
class Evidence(StrictModel):
    source_agent: str
    claim: str
    value: float | str | None
    as_of: date | None
    provenance: DataQuality
    url: str | None
```

Every agent attaches these. Agent 18 collects them all and narrates them, and is
instructed to introduce no facts outside the chain. The chain is serialised
alongside the prose so the two can be compared.

---

## Contract index

| Module | Contract | Produced by |
|---|---|---|
| `base` | `AgentOutput`, `Opinion`, `Evidence`, `Telemetry`, `Direction`, `Stance`, `DataQuality` | shared |
| `market` | `OHLCVBar`, `SymbolSeries`, `MarketDataOutput` | [1] |
| `events` | `CorporateEvent`, `CorporateEventsOutput` | [2] |
| `macro` | `MacroPoint`, `MacroSeries`, `MacroDataOutput` | [3] |
| `news` | `ScoredArticle`, `SentimentBatchResponse`, `NewsSentimentOutput` | [4] |
| `market` | `IndicatorSet`, `TechnicalAnalysisOutput` | [5] |
| `market` | `BreadthOutput` | [6] |
| `market` | `SectorStrength`, `SectorRotationOutput` | [7] |
| `features` | `FeatureVector`, `FeatureEngineeringOutput` | [8] |
| `regime` | `Regime`, `RegimeAssessment`, `MarketRegimeOutput` | [9] |
| `risk` | `VaRResult`, `DrawdownStats`, `LiquidityStats`, `RiskAssessmentOutput` | [10] |
| `scenario` | `Scenario`, `ScenarioSet`, `ScenarioOutput` | [11] |
| `consensus` | `WeightedVote`, `DisagreementReport`, `ConsensusJudgement`, `SwarmConsensusOutput` | [12] |
| `scenario` | `ExpertOpinionOutput` | [13]–[16] |
| `decision` | `SectorAllocation`, `DecisionGuidance`, `DecisionOutput` | [17] |
| `decision` | `ExplanationSection`, `ExplanationDraft`, `ExplanationOutput` | [18] |

## Two patterns worth noting

**Response schema vs output contract.** Reasoning agents have two models: the one
the LLM must return (`RegimeAssessment`, `ScenarioSet`, `ConsensusJudgement`,
`DecisionGuidance`, `ExplanationDraft`) and the one the agent publishes
(`MarketRegimeOutput`, ...). The agent enriches the LLM's reply with
deterministic fields the model is not trusted to produce — rule-based priors,
numeric votes, confidence caps, evidence.

**Validators that catch real LLM failures.**

```python
# ScenarioSet: probabilities must form a distribution
if not (0.85 <= sum(s.probability for s in v) <= 1.15):
    raise ValueError(...)

# ScenarioSet: the base case must actually be one of the scenarios
if self.base_case not in {s.name for s in self.scenarios}:
    raise ValueError(...)

# OHLCVBar: validated after all fields bind, because `low` is declared
# after `high` and a field_validator on `high` cannot see it
if self.high < self.low:
    raise ValueError(...)
```

All three are covered in `tests/unit/test_contracts.py`.
