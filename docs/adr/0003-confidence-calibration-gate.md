# ADR 0003 — Confidence must be calibrated before it can be trusted

**Status:** Accepted
**Date:** 2026-08-05

## Context

The Swarm Consensus Agent produces a confidence score. The obvious
implementation is to take the LLM's stated confidence, or a weighted average of
the participants' convictions, and pass it downstream as a probability.

That would be wrong, and wrong in a way that is hard to detect from the output.

An LLM's stated confidence is shaped by its training distribution and prompt
phrasing. It has no feedback loop to realised outcomes. Averaging four such
numbers produces one miscalibrated number wearing the costume of rigour.

The failure mode is specific and well documented: models are systematically
overconfident at the high end. A system reporting 90% and being right 60% of the
time will look authoritative right up until it costs someone money.

## Decision

**Separate stated confidence from calibrated confidence, and gate on whether a
calibration model exists.**

```python
raw_confidence: float              # what the swarm says
calibrated_confidence: float | None # mapped through a fitted model
is_calibrated: bool                # whether such a model exists
```

`actionable_confidence` returns the calibrated value when available and the raw
value otherwise — never silently substituting one for the other.

When `is_calibrated` is `False`, three things happen automatically:

1. A mandatory warning is attached to the consensus output.
2. Agent 17 reduces suggested exposure by a further 20%.
3. Agent 18 must include an uncalibrated caveat, appended in code rather than
   left to the model.

Additionally, hard caps are applied **before** calibration — contested swarm,
wide scenario dispersion, high risk, synthetic data, or LLM-vs-vote contradiction
each impose a ceiling the LLM cannot exceed.

## Rationale

**A number without a referent is not information.** "80% confident" only means
something if, historically, things said at 80% happened about 80% of the time.

**Failing loudly is better than failing quietly.** An uncalibrated system that
announces itself as uncalibrated is usable with appropriate caution. One that
presents self-assessment as probability is a trap.

**Calibration is measurable, and cheap to measure.** Brier score, expected
calibration error, and a reliability curve all fall out of a walk-forward
backtest that the system needs anyway.

**It creates the right incentive.** The path from "uncalibrated research tool" to
"calibrated system" runs through `mirofish backtest`, which forces validation to
happen before the output is treated as reliable.

## The two refusals

`fit_best()` deliberately returns `None` when:

1. **Fewer than 60 samples.** A calibration model fitted on 20 forecasts is
   itself uncalibrated. Shipping one would flip `is_calibrated` to `True` and let
   the decision layer treat noise as validation — strictly worse than no model.
2. **No method beats the raw confidences.** If neither Platt nor isotonic
   improves the Brier score, the honest conclusion is that this system's
   confidence carries no usable signal yet.

Refusing to fit is a feature. Both refusals are covered by tests.

## Consequences

**Good**
- The system cannot overstate what it knows.
- Overconfidence becomes visible and correctable rather than latent.
- The reliability curve gives a reviewer a single table to judge the system by.

**Bad**
- Out of the box, MiroFish reports low, uncalibrated confidence. This looks less
  impressive than a system that confidently asserts 85%. That is the correct
  trade and it should be stated when presenting.
- Calibration requires history. Without the 20-year archive, the system stays
  uncalibrated indefinitely.
- A calibration model fitted on 2010–2024 may not survive a structural break.
  Refit periodically.

## Alternatives rejected

**Trust the LLM's confidence.** Known to be miscalibrated; produces confident
wrong answers.

**Use agreement ratio as confidence.** Better than nothing, and used in the
rule-based fallback — but four agents can agree and all be wrong, especially when
they share an input. Agreement measures consensus, not accuracy.

**Drop confidence entirely.** Downstream sizing needs some measure of certainty,
and refusing to produce one just pushes the problem onto the reader.
