# Agent catalog

Generated live by `mirofish agents`. This document is the annotated version.

| # | Agent | Layer | Kind | Output contract |
|---|---|---|---|---|
| 1 | `market_data` | 1 | deterministic | `MarketDataOutput` |
| 2 | `corporate_events` | 1 | deterministic | `CorporateEventsOutput` |
| 3 | `macro_data` | 1 | deterministic | `MacroDataOutput` |
| 4 | `news_sentiment` | 1 | **reasoning** | `NewsSentimentOutput` |
| 5 | `technical_analysis` | 2 | deterministic | `TechnicalAnalysisOutput` |
| 6 | `market_breadth` | 2 | deterministic | `BreadthOutput` |
| 7 | `sector_rotation` | 2 | deterministic | `SectorRotationOutput` |
| 8 | `feature_engineering` | 2 | deterministic | `FeatureEngineeringOutput` |
| 9 | `market_regime` | 3 | **reasoning** | `MarketRegimeOutput` |
| 10 | `risk_assessment` | 3 | deterministic | `RiskAssessmentOutput` |
| 11 | `mirofish_scenario` | 3 | **reasoning** | `ScenarioOutput` |
| 12 | `swarm_consensus` | 3 | **reasoning** | `SwarmConsensusOutput` |
| 13 | `economist` | 4 | **reasoning** | `ExpertOpinionOutput` |
| 14 | `quant_trader` | 4 | **reasoning** | `ExpertOpinionOutput` |
| 15 | `fundamental_analyst` | 4 | **reasoning** | `ExpertOpinionOutput` |
| 16 | `institutional_behavior` | 4 | **reasoning** | `ExpertOpinionOutput` |
| 17 | `decision_intelligence` | 5 | **reasoning** | `DecisionOutput` |
| 18 | `explanation` | 5 | **reasoning** | `ExplanationOutput` |

11 deterministic, 7 LLM-backed.

---

## Layer 1 — Data Collection

### [1] market_data
OHLCV, NSE indices, sector indices, India VIX.

Source precedence: local 20-year archive → FMP → synthetic (offline only). Local
first because the archive is complete, free, and identical on every run.

The only agent with `fail_policy: fail_run`.

### [2] corporate_events
Earnings, dividends, splits, buybacks.

Distinguishes **no events** from **no coverage**. FMP does not serve Indian
buybacks; rather than report zero buyback activity, the agent emits a warning
saying the data is absent. That distinction matters to Agent 15.

### [3] macro_data
RBI repo, CPI, GDP, USD/INR, 10Y G-sec, Brent.

Each series is fetched independently — a missing CPI print lowers the Economist's
conviction rather than killing the run. Derives `rate_cycle`,
`inflation_regime` (against RBI's 4% ± 2% band), and `currency_pressure`.

### [4] news_sentiment — *reasoning*
RSS collection plus LLM sentiment scoring, batched.

The one Layer 1 agent that needs a model: scoring "RBI holds rates, flags food
inflation risk" as mildly hawkish is judgement, not lookup. Offline fallback is a
keyword lexicon, honestly labelled as much weaker — it cannot handle negation.

---

## Layer 2 — Analytics

### [5] technical_analysis
RSI (Wilder), EMA, MACD, ADX, ATR per symbol.

Signal derivation is a transparent additive rule over four independent
components with equal weights — an unweighted composite is harder to overfit and
easier to defend than tuned coefficients that were never validated out of sample.

### [6] market_breadth
Advance/decline, 52-week new highs/lows, participation.

The system's lie-detector. An index can rise on five megacaps while the median
stock falls; `divergence_with_index` computes that explicitly. Breadth is derived
from constituent series rather than a vendor print, so it is reproducible and
works offline. NSE's own A/D print overlays it when reachable.

### [7] sector_rotation
Relative strength vs benchmark over 21/63/126 sessions, blended with decaying
weights. Classifies each sector LEADING / IMPROVING / WEAKENING / LAGGING — the
standard RRG four-quadrant framing.

### [8] feature_engineering — *barrier*
The narrow waist. Produces:
- `FeatureVector` — ~40 named numeric fields, ML-ready
- `normalised` — z-scores against trailing windows
- `narrative_summary` — the dense digest every reasoning agent reads
- `feature_coverage` — fraction of fields populated, reported honestly

---

## Layer 3 — Intelligence

### [9] market_regime — *reasoning*
Bull / Bear / Sideways / High-Volatility / Recovery / Distribution.

**Two-stage by design.** A deterministic classifier (`classify_rule_based`) scores
each regime from the feature vector using conventional thresholds — VIX 20/28,
ADX 25, 200EMA crossings — that were never fitted, so nothing here could have been
overfit. That result is handed to the LLM as a prior. The LLM may override it, but
`overrode_rule_prior` records when it did, so the backtest can measure whether
overrides actually help.

Without stage 1 you cannot tell whether the LLM adds value or noise.

### [10] risk_assessment
Historical VaR and CVaR, realised volatility with a 5-year percentile, drawdown,
liquidity, portfolio beta.

Deterministic on purpose — VaR has a definition. Historical rather than parametric
VaR because Indian equity returns are visibly fat-tailed and a normal assumption
understates tail loss.

This agent is the system's brake: `position_sizing_multiplier` is applied to
whatever Layer 5 decides, so a high-conviction bullish call in an
extreme-volatility regime still comes out sized down.

### [11] mirofish_scenario — *reasoning*
The namesake. Consults all four Layer 4 experts and folds their opinions into a
probability-weighted scenario tree.

- Probabilities are schema-validated to sum to ~1.0, then renormalised exactly.
- `scenario_dispersion` — the probability-weighted spread of outcomes — is a
  direct measure of uncertainty, and Layer 5 uses it to reduce size.
- Temperature is 0.55, the highest in the system. Scenarios that all agree are
  useless.
- The prompt explicitly requires at least one branch uncomfortable for the
  consensus.

### [12] swarm_consensus — *reasoning*
Aggregates experts + regime + scenario into one calibrated view.

1. **Numeric vote first, deterministically.** Each participant's Opinion becomes
   a `WeightedVote`; the weighted sum exists before any LLM is called and is
   reported alongside the synthesis. Material disagreement between the two is
   visible and caps confidence.
2. **Disagreement measured.** Normalised Shannon entropy over direction votes
   plus maximum pairwise gap. Contested → confidence capped at 0.55.
3. **Confidence caps no LLM can bypass** — contested swarm, wide dispersion,
   high risk, synthetic data, or LLM-vs-vote contradiction each impose a ceiling.
4. **Raw vs calibrated** kept separate. `is_calibrated=False` until a model is
   fitted, and the whole system says so.

---

## Layer 4 — Expert Swarm

All four share `BaseExpertAgent`, read the same digest, and emit the same
`Opinion` contract. The consensus agent aggregates Opinions without knowing what
a persona is — so adding a fifth expert is one subclass and one line of YAML.

**Diversity is engineered, not hoped for.** Each expert gets a different slice of
evidence, a different mandate, and an explicit list of blind spots it is told to
respect. Four LLM calls that see the same input and agree are one opinion counted
four times.

| Agent | Mandate | Explicitly ignores |
|---|---|---|
| [13] `economist` | policy cycle, real rates, CPI vs band, growth, currency, crude | price action, technicals |
| [14] `quant_trader` | trend, momentum, volatility, risk/reward, invalidation levels | macro narrative, fundamentals |
| [15] `fundamental_analyst` | earnings surprise trend, beat rate, capital returns; longest horizon | short-term technicals |
| [16] `institutional_behavior` | breadth, participation, rotation, FII/DII flows | — but must state inference is indirect |

Agent 16 infers positioning from footprints and has no holdings data. Its prompt
forbids claiming otherwise and requires it to distinguish "the footprint is
consistent with X" from "X is happening".

Each expert's rule-based fallback caps conviction at 0.6 — a heuristic should
never claim the conviction of a considered judgement.

---

## Layer 5 — Decision

### [17] decision_intelligence — *reasoning*
Converts analysis into sector guidance. Example: favour Banking and Capital
Goods, reduce IT.

Three guardrails the LLM cannot talk around:
- **Stand-aside rule** — below `min_confidence_to_act`, `acted=False` with a
  stated reason. A valid, often correct output.
- **Risk overlay** — Agent 10's multiplier applied *after* the LLM produces its
  view.
- **Uncalibrated discount** — a further 20% size reduction when no calibration
  model exists, disclosed in `risk_overlay_note`.

Conviction can never exceed the consensus confidence it derives from.

### [18] explanation — *reasoning*
The audit trail.

Reads the `Evidence` objects the other seventeen produced and narrates them. Its
prompt states that the evidence chain is the only permitted source of facts, and
the chain is serialised alongside the prose so the two can be compared.

Mandatory caveats — appended in code, not left to the model — cover uncalibrated
confidence, synthetic or degraded data, failed agents, skipped agents, and budget
exhaustion.

A recommendation nobody can audit is not a recommendation, it is an assertion.
