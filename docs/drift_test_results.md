# Drift test: result (run 18 Nov 2026, rules in docs/drift_test_plan.md)

Files: `calibration_index_drift0.json`, `calibration_index.json` (drift 0.5, the default), `calibration_index_drift1.json`. 63 sessions unless stated; `median_above` is the share of outcomes above the fan's median (0.50 is centred).

| Period | drift | median above | middle-half coverage | nine in ten | pinball |
|---|---|---|---|---|---|
| 2019-22 | 0 | 0.677 | 0.389 | 0.843 | 2.856 |
| 2019-22 | 0.5 | 0.611 | 0.424 | 0.864 | 2.786 |
| 2019-22 | 1 | 0.556 | 0.449 | 0.869 | 2.797 |
| 2023 on | 0 | 0.646 | 0.500 | 0.972 | 1.556 |
| 2023 on | 0.5 | 0.534 | 0.562 | 0.961 | 1.514 |
| 2023 on | 1 | 0.449 | 0.596 | 0.927 | 1.586 |

## Reading against the pre-set rules
- First clause: **supported.** In 2019-22 more drift moves the centre and the middle-half coverage toward 0.50 (median above 0.677, 0.611, 0.556).
- Second clause (no more than 0.5% worse since 2023): **failed for drift 1.** Against the default it is 0.6% worse at 1 session, 2.1% at 21 and 4.7% at 63.

## What it means
The centre bias changes sign between periods: with drift 0 the 2023+ fan sits too low (median above 0.65), with drift 1 it sits too high (0.45). No single fixed drift is right in both periods, so the 2019-22 miss is a regime effect on the centre, partly but not fully fixable by drift. No new default is adopted. This is the case for an adaptive correction learned from recent misses (conformal wrapper, roadmap B3), which can only be judged on a held-out or forward period.
