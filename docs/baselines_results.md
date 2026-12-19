# Fair baselines: results (run 18 Nov 2026, rules in docs/baselines_plan.md)

Data: `data/events/baselines_index.json`; 388 dates (every 5th session from 2019), two periods. Skill = 1 - fan loss / competitor loss (19-level pinball).

## Verdict under the pre-registered rule (skill > 0 and one-sided DM p < 0.05 in both periods)
- The fan beat `drift_rw` at 5 sessions and `har` at 21 sessions. It beat nothing else at any horizon, and nothing at 1 or 63 sessions.
- It did **not** beat the India VIX benchmark at any horizon, so it is not validated against the market-implied benchmark.
- 28 comparisons per period were run with no multiplicity correction; the two "beats" are as likely noise as signal.

## What the numbers say
- Over all dates the fan has small positive skill against every competitor: about 1-4% at 1 day, 1-3% at 5 and 21 days, 2-5% at 63 days. Several are nominally significant over all dates (for example 1 day vs EWMA-normal p = 0.04) but not in both periods.
- Since 2023 the fan is level with the stronger volatility models at 1 and 5 days (1 day: +0.2% vs GARCH, -0.1% vs India VIX). The earlier gain came mostly from 2019-22.
- At 63 sessions no result is significant: samples are small and windows overlap.
- Calibration (coverage) is reported separately in `calibration_index.json`; the two-period gap at 63 sessions remains.

## Consequence for wording
Say: "ranges are about as good as standard volatility models (GARCH, HAR, India VIX) over the last three years, and modestly better than a plain 63-day spread; the evidence for any edge is weak." Do not say the fan beats the market-implied benchmark.
