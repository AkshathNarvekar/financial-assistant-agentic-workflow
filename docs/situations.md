# Situations (Phase 1 of the forecasting plan)

A **situation** is one NSE session on which events can react. `data/events/situations.parquet` (370 KB, ships with the app) has one row per
such session: 1,650 past ones (2017 to Nov 2026) and 27 upcoming ones from the calendar. Module: `src/mirofish/events/situations.py`.

## Rebuild and use
```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\build_events_dataset.py --offline   # only if the calendar changed
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\build_situations.py                  # table, audit, diagnostic (about 1 minute)
```
```python
from mirofish.events import situations as sit
idx = sit.SituationIndex(sit.load_situations())
nb = idx.query({"cpi": 3.0, "fed_rate": 3.0}, regime=None, as_of="2026-11-16", horizon=5)   # nearest past situations
sit.describe_upcoming(sit.load_situations(), "2026-11-16", horizon=5)                          # the whole upcoming calendar
```

## How it works
- **Combinations.** Everything that reacts on the same session is one situation (Fed decision plus CPI is one row). Releases from the
  previous 3 sessions are carried in at half weight, so a Fed decision two days ago still counts. Calendar events and the verified catalogue
  (budgets, elections, shocks) are merged. Indian market holidays we know of are skipped when dating a reaction.
- **Ex-ante features** (known before the session): which release families are scheduled, weighted by tier (rate decisions, CPI, NFP, RBI, budget,
  elections and shocks weigh 3; GDP, PCE, retail, PPI, ISM and similar 2; weekly claims and crude inventories 0.5), plus a regime read from the
  Nifty up to the previous close: 63-day volatility, 21-day return, distance from the 200-day average.
- **Ex-post features** (known only afterwards): the sign of each surprise (above, below, in line). Used to condition scenarios ("if CPI comes in hot"),
  never to find neighbours.
- **Nearest past situations.** Distance is 0.7 times the weighted overlap of scheduled releases plus 0.3 times the regime gap. A past situation is a
  candidate only if its outcome window had finished by the as-of date; a situation is never its own neighbour. If fewer than 5 neighbours are within
  distance 0.8, the result is flagged `weak` ("no close situation") instead of forcing a match. `effective_n` says how many neighbours really carry weight.
- **Outcomes.** For each situation, the Nifty's return from the previous close over 1, 5, 21 and 63 sessions, with the date each window ends.

## Findings (honest, before any tuning)
1. **Event days are more volatile.** On reacting sessions the Nifty's absolute one-day move is about 14% larger than on other days (ratio 1.14, t = 3.4) once each move is divided by the trailing 63-day volatility and the average of its weekday. An earlier version of this page said 37%; that figure did not adjust for the weekday effect (Mondays are naturally bigger) or for turbulent periods having more events.
   This is the one clear signal so far.
2. **That effect is short-lived.** Using neighbours only to scale volatility ("how much bigger than normal is a day like this") improves the
   next-day size estimate (error 0.529% vs 0.539% for plain volatility; rank correlation 0.235 vs 0.202). At 5 and 21 sessions it is **worse** than plain
   volatility (1.265% vs 1.183%; 2.879% vs 2.439%).
3. **Direction is not predictable from event composition.** Walk-forward since 2020 (n about 1,280 situations, only earlier information used):
   neighbours hit the direction 52.7% / 52.1% / 52.5% of the time at 1 / 5 / 21 sessions, no better than always-up (53.0% / 55.3% / 60.9%) or 12-month
   momentum (51.3% / 51.2% / 50.3%). Intervals are too narrow because consecutive windows overlap.

What this means for the next phases: the Nifty's raw direction after an event should not be forecast. The defensible product is a calibrated fan of
outcomes (volatility-based, widened on event days), with stock and sector behaviour *relative to the Nifty* tested separately in Phase 3, where
event-specific effects may still exist. Weights and the 0.7/0.3 split are priors; the parameter sweep (Phase 4) tunes them on earlier data and reports on later data.

## Limits
- Consecutive situations overlap in time; effective sample sizes are smaller than the counts.
- Five situations lack a regime (the first weeks of the price history).
- The upcoming regime is stale by design: it is the last known close until the session happens.
- Many upcoming days contain only weekly claims or minor releases; they are situations, but weak ones.
