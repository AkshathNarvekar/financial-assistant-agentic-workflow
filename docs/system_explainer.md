# MiroFish — Complete System Explainer

This document explains the system end to end: what each agent does, why it exists, where its data comes from, exactly how it computes its output (including the real prompts sent to the LLM), what assumptions and thresholds are baked in, and why those specific numbers were chosen. Everything below is drawn directly from the codebase, not summarized from memory — prompts are quoted verbatim from `src/mirofish/prompts/*.j2`, thresholds from `config/agents.yaml`, and design rationale from `docs/adr/*.md`.

---

## 1. The core design bet

Most "AI market intelligence" systems hide a black box between input and output. MiroFish's central architectural decision is the opposite: separate what should be *computed* (deterministic, reproducible math) from what should be *judged* (LLM reasoning), make every claim traceable to the specific agent and evidence that produced it, and never let the system express more confidence than its data actually supports.

Three structural choices follow from that bet, documented in `docs/adr/`:

- **Declarative DAG orchestration** (ADR 0001): control flow lives in a YAML dependency graph, not in an LLM deciding what to do next. Nothing in this system autonomously plans; every agent's inputs and outputs are fixed ahead of time.
- **Deterministic vs. Reasoning agent split** (ADR 0002): Layers 1-2 (10 agents) never call an LLM at all. Layers 3-5 (8 agents) do, but always with schema-validated structured output, never free text.
- **Confidence must be calibrated before it's trusted** (ADR 0003): the system tracks `raw_confidence` (the swarm's self-assessment) separately from `calibrated_confidence` (a fitted mapping from stated confidence to realised accuracy), and refuses to call raw confidence a probability until a backtest earns that right.

---

## 2. Orchestration: 18 agents, 8 waves

The DAG groups agents into waves — everything in a wave runs in parallel, and a wave only starts once every agent it depends on has finished.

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

---

## 3. Layer 1 — Data Collection

### 3.1 Market Data (agent #1, deterministic, `fail_policy: fail_run`)

**Why it exists:** every other agent depends on real prices existing. Its `fail_policy` is uniquely set to `fail_run` — if this agent fails, the whole pipeline aborts rather than degrading, because a confident-sounding run built on no data is worse than no run at all.

**Data source, in priority order:** your local 20-year archive (501 NSE symbols, loaded into DuckDB) first, FMP's live API as a network fallback for anything the archive doesn't cover. NSE's live snapshot API supplies India VIX, but only when the analysis date is today — VIX has no historical query capability, so historical `--as-of` dates get an explicit "unavailable" rather than a stale current-day number.

**Assumption worth stating to the panel:** your archive ships 501 constituent files but no index/benchmark file. When no index series exists, the agent synthesizes an equal-weight composite benchmark — rebasing every constituent to 100 at its first observation and averaging. This is explicitly labeled SYNTHETIC in the evidence chain with two disclosed biases: it's equal-weight (the real NIFTY is free-float market-cap weighted, so this overstates small caps) and survivorship-biased (built from current constituents only, so delisted companies never appear).

### 3.2 Corporate Events (agent #2, deterministic)

**Why it exists:** earnings surprises, dividends, splits, and buybacks are real inputs to fundamental and event-driven reasoning downstream.

**Data source:** no local historical archive exists for this — it's a live-only signal. Live path pulls from a corporate-announcements feed; without network access it falls back to a seeded synthetic generator (`generate_events()`), clearly stamped SYNTHETIC.

**Parameters:** 90-day backward window, 45-day forward window, tracking earnings/dividend/split/buyback event types.

### 3.3 Macro Data (agent #3, deterministic)

**Why it exists:** equity markets don't move in isolation from rates, inflation, growth, and currency — the Economist persona (Layer 4) specifically needs this.

**Data source:** RBI (repo rate, 10-year G-sec yield), MoSPI (CPI, GDP), FMP (USD/INR, Brent crude). None of these publish a queryable historical JSON API for India — RBI/MoSPI publish HTML/XLS bulletins, which is why the live path frequently returns 403s in testing.

**Known limitation (found and not yet fixed):** the offline synthetic generator (`generate_macro()`) seeds its random walk by series name only, not by date — so historical runs currently produce nearly identical macro numbers regardless of which date is being analyzed. This was caught by comparing four different `--as-of` reports and finding CPI/GDP/repo rate/USD-INR frozen at the same values across Feb 2020, March 2020, June 2020, and Feb 2024. Flagged here so it isn't presented as real signal.

### 3.4 News Sentiment (agent #4, **reasoning** — the only Layer-1 agent that calls an LLM)

**Why it's LLM-backed and nothing else in Layer 1 is:** scoring "RBI holds rates, flags food inflation risk" as mildly hawkish is a judgment call, not a lookup — the one place in data collection where language understanding earns its cost.

**Data source:** RSS feeds (configured via `NEWS_RSS_FEEDS`, defaults include Moneycontrol — which has been returning 403s in your testing). Offline/no-network fallback uses a seeded synthetic news generator cycling through 10 fixed headline templates.

**Actual prompt sent to the LLM** (`prompts/news_sentiment.j2`):
```
You are scoring Indian equity market news for sentiment and relevance, as of {as_of}.

For each article, return:
  - sentiment: -1.0 (very bearish for Indian equities) to +1.0 (very bullish). 0.0 is neutral.
  - relevance: 0.0 (irrelevant to the broad Indian market) to 1.0 (highly relevant).
  - impact_horizon: "short" (days), "medium" (weeks), or "long" (quarters).
  - affected_sectors: zero or more of {sectors}. Use these exact labels.
  - is_market_moving: true only if this alone could move the index.
  - reasoning: one sentence, under 200 characters.

Scoring discipline:
  - Score the market impact, not the tone of the writing. "Sharp fall in inflation"
    is bullish for equities despite the word "fall".
  - Handle negation and expectation properly. "Earnings miss, but guidance raised"
    is not simply negative. "Rate cut expected" is already partly priced.
  - Routine reporting with no new information gets relevance near 0.1, not 0.5.
  - A headline about a single mid-cap is low relevance to the broad market even if
    it is dramatic.
  - If an article is ambiguous, score sentiment near 0.0 and say so in reasoning.
    Do not manufacture a signal.
```

**Assumption worth flagging:** the offline lexicon fallback (used when the LLM is unavailable) scores sentiment by simple positive/negative keyword matching — it cannot handle negation, sarcasm, or Indian market idiom, and is explicitly labeled weaker in the code and in every report's caveats.

---

## 4. Layer 2 — Analytics (all deterministic, no LLM)

### 4.1 Technical Analysis (#5)
RSI(14), MACD(12/26/9), EMAs at 12/26/200-day windows, ADX(14), ATR(14). Standard formulas, fully reproducible from the same price series every time.

### 4.2 Market Breadth (#6)
Advance/decline ratio, 52-week new-highs-vs-new-lows count, percentage of stocks above their 50-day EMA. Window parameters: 52-week new-high/low lookback, 10-period advance/decline smoothing.

### 4.3 Sector Rotation (#7)
Relative strength ranked across three lookback windows (21/63/126 days), producing a composite rank and identifying the top-3 leaders/laggards.

### 4.4 Feature Engineering (#8)
Consolidates everything from Layers 1-2 into one normalized, winsorized (1% tails clipped), z-scored (252-day window) feature vector. This is the single seam every downstream agent reads from — deliberately, so no two agents recompute "63-day return" or "distance from 200EMA" slightly differently.

---

## 5. Layer 3 — Intelligence

### 5.1 Market Regime (#9, reasoning, two-stage design)

**Why the two-stage design:** if only the LLM classified regimes, there'd be no way to tell whether it's adding value or just noise. So a deterministic rule classifier (`classify_rule_based()`) scores six regimes first — BULL_TRENDING, BEAR_TRENDING, SIDEWAYS, HIGH_VOLATILITY, RECOVERY, DISTRIBUTION — using explicit thresholds: VIX ≥28 or ≥20 for high-volatility scoring, VIX <13 as a bull-leaning signal, trend >4%/0%/-4% relative to the 200EMA, ADX ≥25 for trend confirmation, breadth >60%/<40% for confirmation. These thresholds are described in the code as "conventional... rather than fitted, so there is nothing here that could have been overfit to the sample" — they're textbook technical-analysis levels, not tuned to any historical sample, and the backtester is what's supposed to validate whether they hold.

The LLM then receives that rule-based prior and either agrees or explicitly overrides it — every override is logged (`overrode_rule_prior`), so a backtest can later measure whether LLM overrides actually improved accuracy.

**Actual prompt** (`prompts/market_regime.j2`, key excerpt):
```
Treat this prior seriously. It is transparent and reproducible. Override it only
if you can point to something in the market state that the rules demonstrably
mishandle, and say explicitly what that is in your reasoning. Agreeing with the
prior is a perfectly good answer.

GUIDANCE
  - HIGH_VOLATILITY is a regime in its own right and outranks directional labels
    when volatility is extreme.
  - Set confidence honestly. If the signals conflict, confidence should be below
    0.5. Do not report 0.9 confidence on a mixed picture.
  - invalidation_trigger must be specific and observable - a level, a threshold,
    or a named indicator crossing - not "if conditions change".
```

### 5.2 Risk Assessment (#10, deterministic — "VaR/vol/drawdown are math, not opinion")
Historical VaR and CVaR at 95%/99% confidence, 21-day realised volatility, drawdown from peak over a 252-day window, and a composite risk level that directly sets the downstream position-sizing multiplier (seen swinging from 1.25x in calm conditions to 0.60x during the COVID crash in your test runs).

### 5.3 Scenario Engine (#11, reasoning, temperature 0.55 — the highest in the system on purpose)

**Why temperature 0.55, deliberately higher than every other agent:** "scenarios that all say the same thing are useless" — the design goal is genuine divergence between branches, not convergence to one safe answer.

**Construction rules sent to the LLM** (`prompts/mirofish_scenario.j2`):
```
1. Probabilities across all scenarios must sum to 1.0. This is a distribution,
   not a list of possibilities.
2. Scenarios must be genuinely distinct. Two branches that differ only in
   magnitude are one scenario. Differ on mechanism, not just on size.
3. Where the specialists disagree, that disagreement should show up as
   probability mass on different branches - not be averaged away.
4. Every scenario needs concrete, observable triggers... "Sentiment worsens" is
   not observable; "India VIX closes above 20 for three sessions" is.
5. Include at least one scenario that would be uncomfortable for the current
   consensus. If every branch is a variation on the panel's median view, you
   have not done the job.
6. expected_move_pct... Anchor it to the volatility in the data above - do not
   invent moves that the realised volatility does not support.
```

**Offline/rule-based mechanism** (what actually produced every report you've generated so far, since Vertex/OpenAI weren't confirmed live): averages the four Layer-4 experts' signed scores into a single `tilt` value, converts 21-day realised volatility into a horizon-scaled standard deviation (`sigma = vol / sqrt(252) * sqrt(21)`), then derives bull probability as `0.33 + tilt × 0.30` (clamped 10-65%), bear probability symmetrically as `0.33 - tilt × 0.30`, and Continuation gets whatever's left (floored at 10%). Expected moves: Bullish = `+sigma`, Bearish = `-sigma`, Continuation = `tilt × sigma × 0.4`. This is why Continuation stayed near 34% probability across every test date (it's the symmetric residual), and why the two directional scenarios' magnitudes exploded from ~±4% to ±18.9% during the COVID crash — `sigma` scales directly with realised volatility, which spiked to 65% annualized at the bottom.

Scenario dispersion (the probability-weighted standard deviation across the three branches' expected moves) is the system's direct uncertainty metric — it rose from ~3pp in calm periods to 15.24pp at the crash bottom, and Layer 5 uses this to size down.

### 5.4 Swarm Consensus (#12, reasoning)

**Actual prompt** (`prompts/swarm_consensus.j2`, key excerpt) — note that a deterministic vote is computed *before* the LLM is even called, and the LLM's job is explicitly synthesis, not recomputation:
```
A deterministic weighted vote has ALREADY been computed, before you were called...

Your job is synthesis and confidence assessment, not recomputation of the vote.

  2. confidence: this is the number the decision layer will act on, so calibrate
     it, do not inflate it.
       - Entropy above 0.75, or a contested panel, caps you near 0.5.
       - Genuine agreement across specialists with DIFFERENT mandates is worth
         far more than agreement between specialists reading the same signals.
         Four views tracing back to one input is one view.
       - Confidence above 0.75 requires broad agreement, good data coverage, and
         no material dissent. This should be uncommon.

Do not manufacture agreement. A contested panel reported honestly as contested is
a more useful output than a false consensus.
```

**Expert weights** (from `config/agents.yaml`, priors intended to be re-fitted from realised outcomes via backtest, not final): economist 1.0, quant_trader 1.2 (highest — technical signals trusted most in the current prior), fundamental_analyst 0.9 (lowest), institutional_behavior 1.1.

---

## 6. Layer 4 — Expert Swarm (4 agents, all reasoning, shared prompt template)

**Why four personas instead of one "analyst" agent:** a panel of experts who all agree has told the decision-maker nothing. Each persona is deliberately given a different professional mandate and a different set of blind spots.

**Shared prompt template** (`prompts/expert.j2`):
```
You are the {persona} on a panel of four independent specialists analysing
Indian equities as of {as_of}. Your typical horizon is {horizon}-term.

YOUR MANDATE
{mandate}

YOUR BLIND SPOTS - RESPECT THESE
{blind_spots}

Your value to the panel comes from being genuinely different from the other three
specialists, not from being right on average. If your discipline's evidence points
somewhere unpopular, say so. A panel of four experts who all agree has told the
decision-maker nothing.

RESPOND WITH
  - conviction: 0.0 to 1.0... Low conviction is a legitimate and useful answer.
    Reserve conviction above 0.7 for cases where your discipline's evidence is
    genuinely one-sided.
  - rationale: your reasoning, grounded in specific numbers from the data above.
    Cite the values. Do not gesture at "strong fundamentals" without a figure.

If the data your discipline depends on is missing or degraded this run, say so
plainly in the rationale and lower your conviction.
```

- **Economist** — macro/rates lens, medium horizon, weight 1.0
- **Quant Trader** — price-action/momentum lens, short horizon, weight 1.2
- **Fundamental Analyst** — valuation/balance-sheet lens, long horizon, weight 0.9
- **Institutional Behavior** — FII/DII flow and positioning lens, medium horizon, weight 1.1

---

## 7. Layer 5 — Decision

### 7.1 Decision Intelligence (#17, reasoning, three non-negotiable guardrails)

**Guardrail 1 — the 55% stand-aside threshold.** `min_confidence_to_act: 0.55` in `config/agents.yaml`. If `consensus.actionable_confidence` falls below this, the agent doesn't ask the LLM at all — it returns a hard-coded `STAND ASIDE` with a stated reason.

**Why 0.55 specifically:** this is a configured design default, not yet empirically derived from your data — worth being honest about this with the panel rather than implying it was fitted. The reasoning behind picking a number just above the 50% coin-flip line is that 50% represents genuine uncertainty (no edge either way); requiring a few points of margin above that means the system only acts when the swarm has expressed *some* real directional lean, not a coin flip dressed up in decimal points. It is a `params` field in the config, so it's trivially tunable, and the intended long-run path (per ADR 0003) is to replace this fixed heuristic with a threshold justified by the walk-forward backtest's reliability curve once enough forecasts have been resolved.

**Guardrail 2 — risk overlay applied after the LLM.** Whatever stance the LLM proposes gets its exposure multiplied by Agent #10's `position_sizing_multiplier` afterward — so a bullish call during a HIGH-risk regime is still sized down, and the LLM cannot talk its way around this because it happens in code after the LLM call returns.

**Guardrail 3 — uncalibrated discount.** If no calibration model has been fitted (true for you right now, since you haven't run `mirofish backtest` yet), suggested exposure is further cut by 20%, unconditionally.

**Actual prompt** (`prompts/decision.j2`, key excerpt):
```
PRODUCE
  - market_stance and conviction. Conviction must not exceed the swarm's
    confidence. You are downstream of it, not a second opinion on it.
  - sector_allocations: at most {max_overweight} OVERWEIGHT and {max_underweight}
    UNDERWEIGHT... Every allocation needs a rationale citing which agent's
    evidence supports it, and a conviction score.

DISCIPLINE
  - Be decisive where the evidence supports it and explicitly neutral where it
    does not. Recommending "neutral, no change" is a real answer.
  - Do not overweight and underweight sectors that the analysis never mentioned.
    Silence in the evidence means neutral, not a licence to speculate.
```

Sector concentration limits: max 3 overweight, max 3 underweight sectors per run (configurable), forcing the system to prioritize its strongest calls rather than hedge across everything.

### 7.2 Explanation (#18, reasoning, the audit layer)

**Why this agent exists and what it's explicitly forbidden from doing:** it does not invent evidence. It reads the `Evidence` objects every other agent already attached to its output and is asked only to narrate that existing chain, never to add facts.

**The non-negotiable rules sent to the LLM** (`prompts/explanation.j2`):
```
EVIDENCE CHAIN - these are the ONLY facts you may cite

RULES - THESE ARE NOT NEGOTIABLE
  1. Every factual claim you make must trace to the evidence chain above. Do not
     introduce a number, a level, or a fact that is not there. If the evidence
     does not support a point you want to make, drop the point.
  3. confidence_statement must be honest about what the confidence figure is.
     Confidence here is UNCALIBRATED... Say so explicitly and plainly. Do not
     describe it as a probability.
  4. caveats must include anything that materially weakens the analysis: failed
     agents, missing data, synthetic inputs, a contested panel. Do not bury these.
```

Critically, the mandatory caveats (uncalibrated confidence, synthetic/degraded data flags, offline-mode notices) are force-appended in Python code *after* the LLM's draft is generated — specifically so a model paraphrasing its way around an uncomfortable caveat can't accidentally omit it.

---

## 8. Confidence calibration — the philosophy in full

From ADR 0003, the single most important design principle to defend to a panel:

> "A number without a referent is not information. '80% confident' only means something if, historically, things said at 80% happened about 80% of the time."

The system tracks `raw_confidence` (what the swarm says) separately from `calibrated_confidence` (a value mapped through a fitted Platt or isotonic regression model, only once one exists), with an explicit `is_calibrated` boolean. `mirofish backtest` walks forward through your 20-year archive, generates forecasts, resolves them against realised outcomes, and only fits a calibration model if it clears two refusal conditions: at least 60 resolved samples (fewer would itself be an uncalibrated calibration, which the ADR calls "strictly worse than no model"), and the fitted method must actually beat raw confidence on Brier score — if neither Platt nor isotonic improves on raw, the honest conclusion is "this system's confidence carries no usable signal yet," and no model is saved.

Until that backtest has been run and passed, every report explicitly states confidence as raw/uncalibrated, exposure is automatically cut 20%, and the explanation agent is legally (by code, not by LLM good behavior) required to disclose this.

---

## 9. Known limitations, stated plainly for the panel

- **Historical macro/news synthetic data isn't yet date-varying** (Section 3.3) — a real gap, found during testing, not yet fixed.
- **VIX and FII/DII flow have no historical source** — both are live-snapshot-only NSE endpoints; historical `--as-of` runs correctly show these as unavailable rather than fabricating a number (this was fixed during testing after the bug was found).
- **The 0.55 acting threshold and Layer-4 expert weights are configured priors, not yet empirically fitted** — the system is explicitly designed to have these replaced by backtest-derived values over time, and currently reports this honestly rather than presenting them as validated.
- **Vertex AI has not yet returned a successful response in this project's current GCP configuration** — diagnosed down to either the Vertex AI API not being enabled or an IAM role gap on the service account; OpenAI fallback is code-complete and auth-valid but blocked on account credit. Every report generated so far used the rule-based offline path for reasoning agents, with real price/technical/risk data underneath.
