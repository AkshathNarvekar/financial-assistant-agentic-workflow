# Fair baselines: plan written 18 Nov 2026, before any result

Why: the fan is only compared with a zero-mean normal (trailing 63-day volatility) and the empirical last-1000-session distribution. Both are weak, so the fan's "skill" is flattered. This plan adds stronger, standard competitors and fixes the scoring rules before the run. Nothing below may be changed after seeing results; if a change is needed it is reported as a new, post-hoc variant.

## Competitors (all use only data up to the as-of date; same dates, same horizons 1, 5, 21, 63)
1. `fan`: the current MiroFish index fan (events, overnight cue on), 1,000 paths.
2. `ewma_normal`: zero-mean normal, daily variance = EWMA(0.94) of squared returns, h-day variance = h x that (no mean reversion).
3. `garch`: GARCH(1,1) with variance targeting, (alpha, beta) by Gaussian quasi-likelihood on the last 1,500 returns over a fixed grid (alpha 0.02 to 0.20 step 0.02, beta 0.70 to 0.98 step 0.02, alpha + beta < 0.999); refit every 100 sessions. Multi-step variance is the closed-form sum of the mean-reverting path. Zero mean. Shape: Student-t scaled to unit variance for h = 1 and 5 (degrees of freedom from the excess kurtosis of standardised residuals, clipped to 4.5 to 30), normal for h = 21 and 63.
4. `har`: direct regression per horizon, on the last 1,500 days, of mean squared return over the next h days on (yesterday's squared return, mean of the last 5, mean of the last 22) with intercept; forecast floored at 25% of the trailing 63-day variance. Zero-mean normal.
5. `india_vix`: zero-mean normal with daily sigma = India VIX / 100 / sqrt(252), taken raw (no variance-premium adjustment), using the last VIX close dated on or before the as-of date (skip the date if older than 5 days).
6. `normal63` and `history1000`: the two existing baselines, kept.
7. `drift_rw`: normal63 with the trailing 1,000-session mean return added (random walk with drift).

## Dates
Every 5th session from 2019-01-01 (same as `calibrate_forecast.py`), restricted to dates where every competitor has a forecast. Two periods: 2019-2022 and 2023 onward.

## Scores
- Pinball loss on 19 quantile levels (0.05 to 0.95 step 0.05). Twice the mean is an approximation of CRPS and is reported as `crps_approx` (percent of return).
- Coverage of the 25-75 and 5-95 bands, read from the 19-level grid.
- Skill = 1 - (fan loss / competitor loss). Positive means the fan is better.
- Diebold-Mariano test on per-date loss differences, one-sided (fan better), Newey-West (Bartlett) variance with lag = ceil(h / 5) - 1; normal p-value.

## Pass rules (fixed now)
- The fan "beats" a competitor at horizon h if skill > 0 and DM p < 0.05 in both periods.
- The fan is called "validated against the market-implied benchmark" at h only if it beats `india_vix` under the rule above.
- If the fan loses to a competitor at h in both periods, say so on the Trust page for that horizon. No horizon may be hidden.
- No claim of accuracy beyond what this table shows.

## Known limits
- Overlapping windows (h > 5) make the DM test conservative only through the lag rule; effective samples are small, especially at 63 sessions.
- India VIX is a risk-neutral measure and usually above realised volatility; the raw version is the pre-registered one. A post-hoc scaled version may be shown separately, labelled as such.
- Survivorship does not affect the index; it affects stocks and sectors, which are out of scope for this plan.
