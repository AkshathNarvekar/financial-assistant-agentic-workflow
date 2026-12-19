# Events dataset (Phase 0 of the forecasting plan)

One local table of dated US and India macro events: `data/events/events.parquet` (1.7 MB, ships with the app), with `events_audit.json`
beside it and a CSV copy for spreadsheets (not committed). Later phases read this file instead of calling an API.

## Rebuild
```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\build_events_dataset.py            # closed quarters from the raw cache, open ones refetched (1-2 requests)
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\build_events_dataset.py --refresh  # everything again (about 38 requests)
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\build_events_dataset.py --offline  # no requests, raw cache only
```
Needs `FMP_API_KEY` in `mirofish/.env`. Stops cleanly at a plan limit. Raw API responses are cached in `data/events/raw/` (not committed).

## Sources
- **FMP economic calendar** (`stable/economic-calendar`), 2018-01-01 onward, actual / estimate / previous / impact. Times are UTC.
- **Upcoming list** `config/events_upcoming_manual.csv`: the three-star events copied from investing.com at the 13 Nov 2026 meeting (IST times).
  For an event not yet released its numbers are primary and FMP's are kept in `forecast_alt` / `previous_alt`; `values_conflict` marks a gap above 2%.
  Add rows to that file to extend it; rebuild.

## Columns that matter
| column | meaning |
|---|---|
| `event_id`, `source` | stable id; `fmp`, `manual` or `fmp+manual` |
| `family`, `measure`, `variant`, `series_key` | what the release is (cpi, nfp, fed_rate...), YoY/MoM/QoQ, a sub-series name if it is not the headline, and the id surprise scores are compared within |
| `event_utc`, `event_ist`, `time_known` | release time; `time_known` false when the source gives no clock time |
| `star3`, `star3_basis` | three-star: FMP High, the meeting list's families, or the curated India list (FMP rates almost no Indian release High) |
| `actual`, `forecast`, `previous`, `unit` | in the series' own unit (FMP keeps thousands as 200, not 200000) |
| `surprise`, `surprise_z`, `surprise_dir` | actual minus forecast; divided by the spread of the previous 24 surprises of the same series (needs 6, capped at 10); ABOVE / BELOW / INLINE (deadband 0.25) |
| `rate_move`, `direction` | for Fed and RBI decisions: actual minus previous, and UP / DOWN / HOLD. Rate forecasts usually equal the previous rate, so their surprise is mostly zero |
| `india_reaction_date`, `reaction_calendar` | first NSE session that can react (an event after the 15:30 IST close reacts next session); `nse` from real session dates, `weekday_approx` beyond the price archive |

## What the audit found (build of 16 Nov 2026)
- 37,799 rows (US 34,191, India 3,608), 2018-01-01 to 2027-03-17; 4,711 three-star rows over 91 series.
- Of past three-star events, 93.4% have an actual; of released ones, 99.1% have a forecast and 93.1% a surprise score.
- RBI decisions: all 18 in the verified catalogue are in the table with the same date and direction.
- Usable (actual + forecast + score) rows per series are in the hundreds for monthly and weekly releases (jobless claims 447, CPI 271, core CPI 197, NFP 102), far more than the 9 to 20 past events behind the old analogue study.
- The upcoming list agrees with FMP on 20 of 21 compared values; the one gap is PPI (previous 1.3 on investing.com, 1.4 in FMP).
- Eight list rows are not in FMP (the final S&P PMIs, GDP second estimate, the new Fed Chair's speech, holidays); they are added with source `manual`.

## Limits to keep in mind
- FMP keeps the latest value of `actual`; a revised print can replace the first release, so a past row may differ slightly from what was known that day.
- Most upcoming events have no forecast yet (consensus is published days ahead). Only PPI had one in the meeting list.
- India coverage is thin: FMP carries few Indian releases, and the three-star India rows are curated (RBI, GDP, CPI, Budget, elections).
- A single number in the list is read as the previous value; 19 of 21 checks against FMP agree with that.
- Events on the same day are separate rows; combining them into one situation is Phase 1.
