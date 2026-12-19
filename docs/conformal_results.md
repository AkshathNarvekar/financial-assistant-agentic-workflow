# Conformal adjustment: result (run 18 Nov 2026, rules in docs/conformal_plan.md)

Data: `data/events/conformal_index.json`. Raw and adjusted fans scored on exactly the same dates (those where an adjustment existed: 334 to 359 dates per horizon).

## Verdict: fails the pre-registered rules; the unadjusted fan stays the default
- Rule 1 (63-session coverage in band, both periods): **failed.** Nine-in-ten coverage fell from 0.84 to 0.72 before 2023 and from 0.96 to 0.79 since 2023 (target 0.83 to 0.97). Middle-half coverage was already in band and moved little.
- Rule 2 (pinball not more than 0.5% worse): **failed at every horizon in both periods.** Overall +1.5% at 1 session, +1.7% at 5, +5.5% at 21, +14.2% at 63.
- Rule 3 (1, 5 and 21 sessions in band over all dates): met. Coverage stayed inside 0.45 to 0.55 (middle half) and 0.86 to 0.94 (nine in ten), the 21-session nine-in-ten figure only just (0.863), but the pinball loss is already worse (rule 2).

## Reading
- The median bias was reduced (63-session `median_above` 0.575 to 0.461 overall), but the error scores got worse: the correction is learned from forecasts whose outcomes are one horizon old, so at 63 sessions it reacts to a regime that has already changed.
- The 5% and 95% edges are set by the extreme order statistics of 60 overlapping, strongly dependent errors, which makes them noisy; the shortfall in the tails is where coverage was lost.
- The textbook guarantee needs exchangeable errors. Overlapping 63-session windows are the opposite of that.

## What this does not settle
It tests one configuration (window 60, minimum 30, asymmetric on the five quantiles). Other windows or an online (adaptive step) version are different methods and would have to be labelled post hoc and judged on forward ledger data, not on this sample.

## Consequence
Three attempts to fix the 63-session regime miscalibration inside the backtest (stochastic volatility, fixed drift, conformal) have all failed their rules. The honest position for the Trust page is to state that long-horizon ranges are regime dependent and to let the forward record decide.
