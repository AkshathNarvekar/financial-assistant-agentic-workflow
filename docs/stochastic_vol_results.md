# Stochastic volatility: result (run 18 Nov 2026, rules in docs/stochastic_vol_plan.md)

Data: `data/events/calibration_index_svol.json` against `calibration_index.json` (same dates, 1,000 paths).

## Verdict: fails the pre-registered rule; the current fan stays the default
- Condition 1 (63-session coverage in band, both periods): **failed.** In 2019-22 the middle-half coverage fell from 0.424 to 0.369 (target 0.43 to 0.57) and nine in ten moved only from 0.864 to 0.869. Since 2023 it stayed 0.545 and 0.961 (the middle half now in band, but that was already near it).
- Condition 2 (no horizon more than 0.5% worse): **failed.** 63 sessions in 2019-22 is 0.52% worse.
- Condition 3 (1 and 5 sessions unchanged): met; days 1 and 5 are identical to within 0.1%.

## Reading
Adding uncertainty about the volatility level fattens the tails but narrows the middle of the distribution (the average variance is held fixed), so the middle-half band got worse where it was already too narrow. The 2019-22 problem is therefore probably not variance dispersion. The earlier audit found the median below the realised value 57% of the time at 63 sessions, which points at the centre (drift) in a strongly rising period, not the spread.

## Next, if pursued (post hoc, must be labelled so)
- Test the drift hypothesis: compare 63-session coverage for drift_shrink 0, 0.5 and 1 in each period, report all three, and do not pick the best.
- Conformal adjustment of quantiles (roadmap B3) addresses both centre and spread without a model of why.
