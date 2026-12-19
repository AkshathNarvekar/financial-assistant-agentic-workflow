# Phase 3 results: are the stock and sector forecasts any good?

Criteria were fixed before the numbers existed (`docs/validation_plan.md`). Code: `src/mirofish/forecast/validation.py`, `scripts/validate_forecast.py`.
Raw numbers: `data/events/validation_phase3.json`. Everything is walk-forward: each forecast used only data finished before its date.

```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\validate_forecast.py          # both parts, about 3 minutes
```

## Verdict in one line each
- **Event-specific skill: not found.** After similar past events, stocks' returns relative to the Nifty are no better predicted than by what each stock did on average. The pre-registered rule is not met in either period. So the product must **not** show an event-specific tilt for any stock or sector.
- **Stock fans: calibrated.** At 1, 5, 21 and 63 sessions the 25-75 band held the outcome 47-52% of the time and the 5-95 band 84-89%; skill is very slightly better than both baselines.
- **Sector fans: only roughly right, and too narrow beyond a week.** They fail the rule at 21 and 63 sessions (25-75 band holds 43% and 37%, 5-95 band 82% and 77%) and, narrowly, at 1 session (5-95 band 0.829 against a 0.83 floor). Phase 4 tried a block bootstrap and did not adopt it (docs/sweep_phase4.md).

## B. Event-specific effects relative to the Nifty
Situations 2019 to now, every stock in the price panel (1,121), realized return minus the Nifty's. The event forecast is the weighted average of the stock's relative return in the closest past situations; the baseline is the stock's average relative return over all earlier situations. IC is the cross-sectional rank correlation with what happened; "diff" is event IC minus baseline IC (the event-specific part).

| horizon | period | event IC | baseline IC | momentum IC | diff | t (non-overlapping) | top-minus-bottom spread diff |
|---|---|---|---|---|---|---|---|
| **21 (primary)** | 2019-2022 | +0.036 | +0.036 | +0.048 | -0.003 | -0.56 | -0.21% |
| **21 (primary)** | 2023-now | +0.022 | +0.015 | +0.069 | +0.008 | +1.49 | -0.28% |
| 5 | 2019-2022 | +0.017 | +0.018 | +0.028 | +0.000 | +0.05 | +0.02% |
| 5 | 2023-now | +0.009 | +0.004 | +0.039 | +0.005 | +1.30 | -0.14% |
| 63 | 2019-2022 | +0.038 | +0.030 | +0.068 | +0.003 | -0.30 | -0.36% |
| 63 | 2023-now | +0.035 | +0.019 | +0.101 | +0.016 | +1.32 | +0.82% |

- Needed: diff above 0, t at least 2 and a positive spread, in both periods. Not met anywhere; the largest t is 1.5.
- By event family (39 tested at 21 sessions): 1 looks significant before correction, 0 after Holm. At 5 sessions 2 and 0; at 63 sessions 7 and 0. With this many tests a few "hits" are expected by chance.
- The test is able to find an effect: on synthetic data with a planted 3% effect it finds it in both periods (t above 4) and on pure noise it returns "no evidence" (see `tests/unit/test_forecast_validation.py`).
- Two things the numbers do show: a stock's own past average relative return has a small positive IC (+0.03), and 12-1 month momentum a larger one (+0.03 to +0.10). Both are probably flattered by survivorship (the panel holds only stocks that exist now), so neither is claimed as skill.

## A. Calibration of stock and sector fans
66 liquid stocks across sectors and the 11 sector baskets, 81 dates (every 21st session from 2020), each fan built with data up to its date. Target: 25-75 band 0.43 to 0.57, 5-95 band 0.83 to 0.97, skill not below 0 against both baselines.

| horizon | group | outcomes | 25-75 band | 5-95 band | skill vs volatility | skill vs history | result |
|---|---|---|---|---|---|---|---|
| 1 | stocks | 4,280 | 0.47 | 0.84 | +0.0% | +0.8% | pass |
| 5 | stocks | 4,280 | 0.51 | 0.87 | +0.0% | +0.6% | pass |
| 21 | stocks | 4,218 | 0.52 | 0.89 | +0.3% | +1.1% | pass |
| 63 | stocks | 4,092 | 0.50 | 0.87 | +0.1% | +3.1% | pass |
| 1 | sectors | 891 | 0.54 | 0.83 | +0.3% | +2.4% | **fail** (narrowly) |
| 5 | sectors | 891 | 0.50 | 0.85 | +1.2% | +1.8% | pass |
| 21 | sectors | 880 | 0.43 | 0.82 | +2.7% | -0.4% | **fail** |
| 63 | sectors | 858 | 0.37 | 0.77 | +5.5% | -1.6% | **fail** |

The numbers above are from the rerun of 17 Nov 2026, after a point-in-time fix: a fan built for a past date may only use the scheduled releases and the Budgets and elections known at that date, not unscheduled shocks from the catalogue. The first run had let those shocks widen the fans slightly; correcting it changed the numbers by at most a few thousandths and flipped the 1-session sector 5-95 band from 0.833 to 0.829.

By sector group at 21 sessions, 5 of 11 pass; Basic Materials, Communication Services, Consumer Cyclical, Consumer Defensive, Industrials and Technology fail (too narrow).
Likely cause: a sector basket trends more than its daily noise implies (positive autocorrelation), so the fan, which sums independent daily residuals, grows too slowly. Planned fix: a variance-ratio correction estimated on earlier data, tested in the Phase 4 sweep.

## What this means for the product
1. **Say what is validated:** calibrated spreads (how wide outcomes tend to be, with their probabilities) for the index and for stocks; sector fans valid up to a week and flagged as too narrow beyond that until fixed.
2. **Do not claim direction or an event-specific tilt.** The Nifty's direction after events has no skill (Phase 1) and neither does the stock-versus-Nifty tilt (this phase).
3. **Show the evidence on screen:** this table is the content of the Accuracy tab (Phase 5), with the survivorship and overlapping-window caveats.
4. The simulator's drift hook for event effects (`relative_drift`) stays at zero.

## Limits
- Survivorship, overlapping windows and forward-filled prices (see the plan). Intervals here are too narrow for overlapping windows; the non-overlapping t is the one used.
- 66 stocks is a sample, not the universe; the event-effect test uses all 1,121.
- One data source (FMP calendar) for event dates and times; the effect test could change with a different event definition, but the definitions were fixed in Phase 1 before this test.
