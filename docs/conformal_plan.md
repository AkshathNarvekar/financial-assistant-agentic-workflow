# Conformal adjustment of the index fan: plan written 18 Nov 2026, before the run

Problem: 63-session coverage depends on the period (2019-22 too narrow, 2023 on too wide) and the centre is biased in opposite directions (drift test). A fixed model setting cannot fix both. This tests an adaptive correction learned only from forecasts whose outcomes were already known.

## Method (one configuration, not tuned)
For each date t and horizon h, take the fan's five quantiles (5, 25, 50, 75, 95%). From past forecasts at the same horizon whose outcome was known at t (their target session is on or before t), take the last `W = 60` resolved ones (at least 30, otherwise no adjustment). With asymmetric conformalised quantile regression:
- lower edge with tail probability a: `c = quantile_{1-a}(q_lo_i - y_i)` over the window (finite-sample rank ceil((n+1)(1-a))/n); new lower edge = q_lo - c. Upper edge: `c = quantile_{1-a}(y_i - q_hi_i)`; new upper edge = q_hi + c. Used for (5%, 95%) with a = 0.05 and (25%, 75%) with a = 0.25.
- median: shifted by the median of `y_i - q50_i`.
- quantiles are then sorted so they never cross.

## Evaluation
The same dates, periods, 1,000 paths, events and overnight cue as `calibrate_forecast.py`. Compare the adjusted fan with the unadjusted fan on exactly the dates where an adjustment exists (so both are scored on the same sample). Adopt only if all hold:
1. 63-session coverage in both periods: middle half in [0.43, 0.57] and nine in ten in [0.83, 0.97].
2. At every horizon, in both periods, pinball is not more than 0.5% worse than the unadjusted fan.
3. At 1, 5 and 21 sessions, coverage over all dates stays within 0.45 to 0.55 and 0.86 to 0.94.

If any fails, keep the unadjusted fan, publish the result and do not retry variants on this data without labelling them post hoc. Even if it passes, the default does not change until the forward ledger has at least 30 scored 5-day forecasts that confirm it.

## Known limits
- Overlapping windows: the 60 resolved forecasts at 63 sessions span about 300 sessions and are strongly dependent, so the guarantee is weaker than the textbook one.
- Conformal guarantees marginal coverage over time under exchangeability, which markets do not satisfy; it is an adaptive correction, not a proof.
- The first adjustments appear only after 30 resolved forecasts exist, so the evaluated sample starts later than the baselines run.
