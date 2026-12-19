# Validation

The question this document answers: **when MiroFish says 80% confident, 80% of
what?**

Until the answer is "80% of the time it is right", the system is required to
report its confidence as an uncalibrated self-assessment. That is enforced in
code, not left to good intentions.

---

## Why an LLM's stated confidence is not a probability

A language model asked "how confident are you?" produces a number shaped by its
training distribution and the phrasing of the prompt. It has no feedback loop to
realised outcomes. It is a fluency artefact, not a frequency estimate.

Aggregating four such numbers does not fix this. A weighted average of four
miscalibrated confidences is one miscalibrated confidence with a spurious air of
rigour.

So MiroFish separates two things that are routinely conflated:

| Field | Meaning |
|---|---|
| `raw_confidence` | what the swarm asserts |
| `calibrated_confidence` | that value mapped through a model fitted on realised outcomes |
| `is_calibrated` | whether such a model exists at all |

`actionable_confidence` returns the calibrated value when available and the raw
value otherwise — but never silently substitutes one for the other.

---

## Hard caps applied before calibration

Even before calibration, `SwarmConsensusAgent._apply_confidence_caps()` imposes
ceilings the LLM cannot exceed:

| Condition | Cap |
|---|---|
| Swarm contested (normalised entropy > 0.75) | 0.55 |
| Scenario dispersion > 4pp | 0.60 |
| Risk level HIGH or SEVERE | 0.65 |
| Synthetic or fallback data | 0.40 |
| LLM synthesis contradicts the deterministic weighted vote | 0.45 |

Every cap applied is recorded in `warnings` with its reason, so the reduction is
visible rather than mysterious.

---

## The backtest

```bash
mirofish backtest --start 2010-01-01 --end 2024-12-31 --horizon 21 --step 5
```

Three rules make the result meaningful rather than decorative:

1. **No lookahead.** Each as-of date sees only bars dated ≤ that date. The series
   is sliced, not filtered after the fact.
2. **Local data only.** The network is never touched. A live API would leak
   revised and restated data into the past.
3. **Deterministic path.** The backtest exercises `classify_rule_based()` — the
   same function the live Market Regime Agent uses as its prior — so results
   describe the real system rather than a parallel implementation.

### Metrics reported

| Metric | Reads as |
|---|---|
| Directional accuracy | fraction of correct signs |
| Mean confidence | average stated confidence |
| **Overconfidence gap** | mean confidence − accuracy. Positive = overconfident |
| Brier score | mean squared error of probability. 0.25 = uninformative |
| **Brier skill score** | vs the base rate. Positive = genuine skill |
| Expected calibration error | sample-weighted gap between stated and realised |
| Reliability curve | stated vs realised, bucketed |

Accuracy alone is a poor measure: a model that says BULLISH every day in a bull
market scores well and has learned nothing. The **Brier skill score** is the
honest headline — it compares against simply predicting the base rate.

### Reading the reliability curve

```
     stated   realised      gap      n
     55.00%     54.10%   +0.009    412    <- well calibrated
     72.00%     58.30%   +0.137    203    <- overconfident
     91.00%     61.20%   +0.298     87    <- badly overconfident
```

Rising gaps at high confidence is the characteristic LLM failure mode, and it is
exactly what calibration corrects.

---

## Calibration

Two methods are fitted and the better one kept:

- **Platt scaling** — logistic fit, 2 parameters. Stable on small samples.
- **Isotonic** — non-parametric monotone fit with pool-adjacent-violators.
  Better on large samples, no functional-form assumption.

Both are implemented directly rather than pulling in scikit-learn: two parameters
and a few hundred samples do not justify the dependency.

### Two refusals worth noting

`fit_best()` returns `None` — leaving the system uncalibrated — when:

1. **Fewer than 60 samples.** A calibration model fitted on 20 forecasts is
   itself uncalibrated, and shipping one would flip `is_calibrated` to `True` and
   let the decision layer treat noise as a validated probability.
2. **No method improves on the raw confidences.** If calibration cannot beat the
   baseline Brier score, the honest answer is that this system's confidence
   carries no usable signal yet.

Calibration does not invent skill. If the system is right 55% of the time when it
says 90%, calibration will faithfully map 0.90 → ~0.55. That is the point.

---

## Continuous calibration from live runs

The backtest calibrates from history. Live runs also contribute:

```
run --save    ->  writes a row to `forecasts` (prediction, unresolved)
                        |
                  horizon elapses
                        |
mirofish calibrate  ->  resolve_forecasts() joins realised prices
                    ->  refits the calibration model
```

This closes the loop: the longer the system runs, the better grounded its
confidence becomes.

---

## What is not yet validated

Stated plainly:

1. **The LLM's marginal contribution.** The backtest measures the deterministic
   core. Whether Gemini-backed regime classification beats the rule-based prior is
   an open question. `overrode_rule_prior` is recorded on every run specifically so
   this can be measured later — compare accuracy on overridden vs non-overridden
   runs.
2. **Expert weights.** The weights in `config/agents.yaml` are priors, not fitted
   values. They should be re-fitted from realised per-expert accuracy.
3. **Sector calls.** Only the market-direction forecast is scored. Sector
   overweight/underweight accuracy is not yet measured.
4. **Independence.** Overlapping horizons (21-day forecasts every 5 days) mean
   samples are correlated. Effective sample size is well below the nominal count,
   so treat significance claims cautiously.
5. **Regime shifts.** A calibration model fitted on 2010–2024 may not hold if
   market structure changes. Refit periodically.
6. **Costs.** No transaction costs, slippage, impact, or taxes are modelled
   anywhere.

---

## Scorecard (reproducible)

```bash
python scripts/backtest_scorecard.py     # writes docs/backtest_scorecard.json
```

Runs the deterministic walk-forward over the local Nifty 50 index history
(offline, no LLM, fixed bootstrap seed) and scores the rule path against 12-month
momentum and always-up, with block-bootstrap intervals on the accuracy
differences. It never fits or saves a calibrator and writes nothing under `data/`.
The logic lives in `src/mirofish/backtest/scorecard.py`. The committed result,
2018-2026 at a 21-day horizon (187 directional calls, about 37 effective
independent samples), is that the rule path is not distinguishable from momentum
and is clearly below always-up on accuracy and Brier. Caveats are stored in the
JSON `notes`.

---

## Event-impact ranking validation

```bash
python scripts/impact_validation.py     # writes docs/impact_validation.json (fixed seed 20261029)
```

Protocol: `src/mirofish/impact/validation.py` (read its docstring). The question is whether the
per-stock and per-sector ranking built from past same-type events predicts the realised
Nifty-relative return of a new event better than 12-month momentum, with the event (not the
stock) as the unit of analysis and a bootstrap over events.

### Two changes made after the first result was seen

The first run (149-event catalogue, leave-one-event-out) passed the original rule only because
the model mean beat momentum by 0.002 (stock Spearman 0.024 against 0.022); the paired
model-minus-momentum interval was -0.023 to +0.027. Reviewing that, two things were changed.
Both were made **after seeing a result**; both make the test stricter, never looser, and both
are recorded in the report (`protocol_amendments`).

1. **Pass rule.** "Useful" now also requires the paired model-minus-momentum interval to
   exclude zero (lower bound above 0), in addition to the model's own interval excluding zero
   and its mean beating momentum. What the original rule says is kept as `legacy_rule_passed`.
   `headline_passed` and `verdict.label` follow the new rule; otherwise the label is
   "no evidence of skill".
2. **Headline scheme.** Leave-one-event-out trained on events later than the held-out one
   (the 21-session purge removes window overlap, not look-ahead). The headline is now
   **forward-chained**: each event is predicted only from events earlier than it by more than
   21 sessions, same fallbacks (same type, then all types, then market). Leave-one-event-out
   stays as the additive `exploratory_loeo` block. The existing `exploratory` block (type plus
   direction) now also uses forward-chained training.

### Current result (generated 2026-11-12, 128 measurable events, 124 evaluated)

Headline: all types pooled, 21 sessions, stock Spearman, forward-chained.

| | Mean | 95% interval |
|---|---|---|
| Model | 0.0124 | -0.0046 to +0.0301 |
| 12-month momentum | 0.0217 | -0.0066 to +0.0489 |
| Model minus momentum (paired) | -0.0093 | -0.0327 to +0.0158 |
| Shuffled predictions | 0.0000 | -0.0078 to +0.0085 |

Verdict: **no evidence of skill**. The model's own interval includes zero, its mean is below
momentum, and the paired interval includes zero; `legacy_rule_passed` is also false on the
forward-chained headline. Under the original leave-one-event-out scheme the model scored 0.0237
(interval 0.0077 to 0.0394) against 0.0217 for momentum, paired -0.0231 to +0.0273: that is the
result that passed by the original letter, and it was obtained with look-ahead in training.
At 21 sessions the quintile spread and sector Spearman do not exclude zero either. All rows,
per type and per horizon, are in the JSON; none is selected.

What this does not show: that no signal exists (124 overlapping events is a small, correlated
sample), or that momentum itself works (its own interval includes zero). It shows that this
ranking has not been shown to beat a simple baseline on events it had not seen.

---

## Running validation

```bash
make test                    # unit + integration
mirofish backtest            # walk-forward + fit calibration
mirofish doctor              # includes calibration status
```

`tests/unit/test_calibration.py` includes deliberately overconfident synthetic
samples and asserts that the machinery detects and corrects them — including
`test_refuses_to_fit_on_tiny_sample`, which guards the refusal above.
