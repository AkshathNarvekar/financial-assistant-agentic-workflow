# Drift test for the 63-session miscalibration: plan written 18 Nov 2026, before the run

Question: is the 2019-22 narrow middle band (63 sessions, middle-half coverage 0.42) caused by the fan's centre (drift), not its spread? The audit found the median below the realised value 57% of the time at 63 sessions.

## Test
Run the same walk-forward calibration (same dates, periods, 1,000 paths, events and overnight cue on) with `drift_shrink` = 0, 0.5 (the current default, already run) and 1. Nothing else changes. Report all three in both periods at every horizon.

## Reading rules (fixed now)
- Hypothesis supported if, at 63 sessions, `median_above` (share of outcomes above the fan's median) and the middle-half coverage move toward 0.50 and 0.50 as drift_shrink rises in 2019-22, **and** pinball does not worsen by more than 0.5% since 2023 at any horizon.
- No value is adopted as the new default from this test alone: choosing the best of three on the same data would be fitting. A change of default needs the forward ledger or a held-out period. The result decides only whether the conformal wrapper (B3) is worth building as a centre correction.
- Report that drift_shrink 1 uses the full trailing-1000-session mean, which in a rising market bakes in past gains; that is a known risk, not a recommendation.
