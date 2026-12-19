# Phase 4 parameter sweep: rules fixed before running (16 Nov 2026)

Goal: tune the simulator's few free parameters and fix the sector fans that were too narrow beyond a month (docs/validation_phase3.md), without fitting noise.

## Data split
- **Tuning period:** dates 2019-01 to 2022-12. **Test period:** 2023-01 to now. The test period is looked at only after the choice is made, once.
- Everything is walk-forward: each fan uses only data before its date. Windows overlap, so margins smaller than about 0.5% of pinball loss are treated as ties.

## What is swept
| stage | parameters (grid) | fans scored |
|---|---|---|
| A: index level | drift share {0, 0.5, 1.0}, volatility persistence phi {0.94, 0.97, 0.985}, long-run window {500, 1000, 2000} sessions | index, horizons 1, 5, 21, 63 |
| B: index shape | EWMA decay {0.90, 0.94, 0.97}, shock block length {1, 5, 10} sessions (a block bootstrap keeps short-run dependence) with stage A fixed at its pick | index |
| C: stocks and sectors | residual block length {1, 5, 10, 21}, beta shrink weight {0.5, 0.67, 0.85} with A and B fixed | 66 stocks and 11 sector baskets |

A block length of 1 is the current method. A longer block resamples runs of consecutive standardized shocks, so trends and clustering in the data survive in the paths.

## Objective and constraints
- **Objective:** the average over horizons of pinball loss divided by the current default's pinball loss (lower is better), on the tuning period.
- **Constraint:** the 25-75 band must hold the outcome 43-57% of the time and the 5-95 band 83-97% at every horizon scored; combinations that break it on the tuning period are discarded.
- Ties (within 0.5%) go to the simpler setting: the current default, then fewer non-default values.

## Adoption rule (decided now)
A selected setting replaces the default only if, on the **test period**, it is not worse than the default on pinball loss and still meets the coverage bands where the default did. Otherwise the default stays and the result is reported as "no improvement". For sectors the aim is to meet the Phase 3 calibration rule at 21 and 63 sessions on the test period.

## Not tuned
Event multiplier settings and the similarity weights (their effect is small and was not shown to matter), the number of paths, and anything about direction.

## Log
Every combination, its tuning score and its constraint result are written to `data/events/sweep_phase4.json`.
