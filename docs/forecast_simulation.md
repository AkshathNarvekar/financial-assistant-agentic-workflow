# Scenario simulation (Phase 2 of the forecasting plan)

Package `src/mirofish/forecast/`. It simulates 1,000 paths of the cumulative return for the Nifty, a sector basket or a stock, up to 63 sessions
ahead, and reports a fan (5/25/50/75/95 percent), the share of paths above zero, and for stocks and sectors the move relative to the Nifty.
It is a spread of outcomes, not a prediction of direction.

## Run
```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\forecast_demo.py --stock TCS --sector Technology     # fans as of the last price session
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\calibrate_forecast.py                                  # walk-forward check of the index fan (about 3 minutes)
```
```python
from mirofish.forecast.engine import ForecastEngine
eng = ForecastEngine.from_disk()
fan = eng.fan("stock", "HDFCBANK", horizon=63)      # kind: index | sector | stock; as_of=... replays a past date
fan.summary(), fan.events, fan.notes
```
An index or stock fan takes about 0.2 s. The first stock or sector call loads the price panel (about 30 s, once per process).

## Method (filtered historical simulation)
- **Volatility today:** exponentially weighted (decay 0.94) over recent returns. **Over the horizon** it decays back to its long-run level
  (last 1,000 sessions) with daily persistence 0.97 (half-life about 23 sessions).
- **Shocks:** past returns divided by their own day's volatility, resampled with replacement, so fat tails and skew are kept.
- **Events:** a scheduled situation (events/situations.py) multiplies the volatility of the day it reacts on. The multiplier is learned from the closest past
  situations (outcome windows finished by the as-of date), shrunk toward 1 by how few effective neighbours there are, damped when the match is weak, and clipped to
  0.8 to 3. It is measured against the all-days average, and days with no scheduled event get the matching factor below 1 (about 0.89), because the
  starting volatility already averages event and ordinary days.
- **Drift:** half of the historical mean return. No direction view is built in.
- **Stocks and sectors:** `beta x market + own residual`. Beta comes from the last 252 sessions, shrunk toward 1 (weight 0.67 on the estimate). The stock reuses the
  market's simulated paths, so it stays consistent with the index fan; the residual is resampled from its own standardized residuals. A sector is an equal-weight
  basket of its priced members (days with a one-day move above 40% are skipped as data breaks). An optional `relative_drift` is the hook for any event-specific effect
  that Phase 3 shows to be real; it is zero by default.
- **Point in time:** every estimate uses data up to and including the as-of date. After it, only the public schedule of upcoming releases is used, never their numbers.

## How well calibrated is the index fan? (walk-forward, every 5th session from 2019-01, 388 dates, nothing tuned yet)
| horizon | share inside 25-75 band (want 0.50) | share inside 5-95 band (want 0.90) | skill vs plain volatility | skill vs history | gain from event widening |
|---|---|---|---|---|---|
| 1 session | 0.45 | 0.88 | +2.6% | +3.6% | +0.17% |
| 5 sessions | 0.49 | 0.88 | +2.8% | +3.3% | +0.29% |
| 21 sessions | 0.52 | 0.90 | +3.5% | +2.2% | +0.25% |
| 63 sessions | 0.47 | 0.91 | +4.4% | +6.3% | -0.05% |

(Rerun of 17 Nov 2026 after a point-in-time fix: a fan for a past date uses only the scheduled releases, Budgets and elections known then, not unscheduled catalogue shocks. The first run had flattered the event widening by about 0.1 percentage point.)

Skill is 1 minus the ratio of pinball losses; positive means better than the baseline (a zero-mean normal with trailing 63-day volatility, or the last
1,000 sessions' empirical h-day returns). So the fan is about right in width and a little better than the simple baselines. Event widening helps very slightly
up to 21 sessions and not at all at 63; it is kept, but it is a small effect.

Known weaknesses, to be addressed in the parameter sweep (Phase 4), not by hand:
- At 63 sessions the median is below the realized outcome 58% of the time (drift is too low for a market that mostly rose); in 2023 onward the 63-session band is too wide (0.97 inside the 5-95 band).
- At 1 session the centre of the fan is slightly narrow (0.45 vs 0.50) because resampled fat-tailed shocks are peaked.
- Overlapping windows make every interval above too narrow.

## Limits
- This is the Nifty's and a basket's or stock's *spread*, not an event-specific forecast. Event-specific stock and sector effects (does bank X beat the market after a rate hike?) are
  tested in Phase 3; none is assumed here (the existing impact study found no evidence of skill).
- Stock and sector fans are not yet validated against outcomes (Phase 3). A stock with a recent price break or a corporate action can have a wrong beta.
- Earnings dates, news and idiosyncratic jumps are not modelled; a stock's residual is resampled from its own history.
