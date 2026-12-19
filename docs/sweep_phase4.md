# Phase 4 results: parameter sweep

Rules: `docs/sweep_plan.md` (fixed before running). Code: `scripts/sweep_forecast.py`. Full log of every combination: `data/events/sweep_phase4.json`.
Tuning period 2019-2022, test period 2023 to now, each looked at after the choice. Result: **no setting beats the defaults by enough to adopt, so the defaults stay.**

```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\sweep_forecast.py          # about 3 minutes
```

## Index (stages A and B, 36 combinations)
- Drift share {0, 0.5, 1}, volatility persistence {0.94, 0.97, 0.985}, long-run window {500, 1000, 2000}, EWMA decay {0.90, 0.94, 0.97}, shock block {1, 5, 10}.
- On the tuning period every combination scored within about 1% to 4% of the default's pinball loss (range 0.994 to 1.038). The surface is flat: the current setting (0.5, 0.97, 1000, 0.94, 1) sits on a plateau.
- The coverage rule (25-75 band 0.43-0.57 and 5-95 band 0.83-0.97 at all four horizons) was too strict for about 100 tuning dates, whose coverage noise is about plus or minus 0.05; most combinations including the default tripped it. The only combination that passed everywhere was full historical drift (share 1.0); on the test period it was 1.5% worse than the default and lost coverage.
- **Decision: keep the defaults.** A short window (500) is clearly worse (up to 4%); a long window (2000) is slightly better on tuning (0.5%), inside the tie band.

## Stocks and sectors (stage C, 6 combinations)
Residual block length {1, 5, 10, 21}, then beta shrink {0.5, 0.85} at the best block.

| setting | tuning loss, stocks | tuning loss, sectors | sector horizons covered (tuning) |
|---|---|---|---|
| default (block 1) | 1.000 | 1.000 | 1 of 4 |
| block 5 | 0.9999 | 0.992 | 1 of 4 |
| block 10 | 0.9985 | 0.986 | 2 of 4 |
| **block 21** | 0.9972 | 0.986 | 2 of 4 |
| block 21, beta 0.5 / 0.85 | 0.9971 / 0.9975 | 0.986 / 0.986 | 2 / 1 of 4 |

Selected on tuning: block 21 (the beta variants do not beat it by more than the tie band). On the test period against the default:

| | pinball loss vs default | horizons inside the calibration bands |
|---|---|---|
| stocks | 1.0048 (0.5% worse) | 4 of 4 (same as default) |
| sectors | 1.0085 (0.85% worse) | 3 of 4 (default 2 of 4) |

- Sector fans at 21 sessions improve from 0.42 to 0.45 (25-75 band), now inside the band. At 63 sessions the 25-75 band is still only 0.41 (target at least 0.43), so the fans are still too narrow at a quarter.
- **Decision: not adopted** under the pre-registered rule (loss not worse than the default by more than 0.5%). The block option stays in the code (`resid_block`, `index_block`) with default 1.

## What this means
- The simulator's defaults are near a flat optimum for the index and for stocks. More tuning will not improve the fans meaningfully; the remaining error is the inherent unpredictability of the data.
- **Sector fans remain too narrow beyond a few weeks.** For the product: show sector fans to 21 sessions with a note that longer sector ranges are likely too narrow, or limit sector fans to 5 sessions. Stock and index fans can go to 63.
- A better sector fix probably needs a different mechanism (a variance-ratio correction from the sector's own history, or modelling sector rotation). Because the test period has now been seen, any further sector change needs a fresh holdout (more data over time) to count as validated; it is listed as follow-up, not done.

## Caveats
- About 100 tuning dates and overlapping windows: differences under about 0.5% of pinball loss are noise.
- Event widening was not part of the sweep (its effect is tiny); the sweep and the test ran without it.
