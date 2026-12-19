# Follow-ups from the 13 Nov 2026 demo meeting (notes, not a plan yet)

## What was said
- The UI and layout were liked.
- The demo is not accurate enough. It ran on synthetic corporate/macro data plus the AI model, and the result had no proven skill.
- The essence of MiroFish is forecasting. Today the system describes what followed similar past events. It does not forecast.
- Wanted: a forecast for any date, including today and the future, from validated sources, with good accuracy.
- Scope per event: conclude at 3 months.
- Use recurring/scheduled events (US and India calendar). A future scenario is rarely an exact repeat, so combinations of events and "something else" must be handled.
- Similar tools simulate on the order of 1,000 scenarios. Understand that scope.
- Check whether the median is the right summary of a scenario set. It may not always be.
- Run simulations and parameter sweeps to find the best-working setup.
- Build an events dataset (CSV or Parquet) with actual / forecast / previous so retrieval is cheap.
- Keep a deployable demo.
- Our forecast should land near the calendar "Forecast" values. Accuracy is then judged against "Actual".

## Upcoming calendar seen (investing.com, high importance, IST)
US: PPI Oct (13 Nov, fcst 0.4%, prev 1.3%); Fed Chair Warsh speaks (16 Nov); Retail Sales and Core Retail Sales (17 Nov); FOMC minutes (19 Nov); Core PCE and GDP Q3 (25 Nov); ISM Manufacturing / JOLTS (1 Dec); ADP (2 Dec); ISM Services (3 Dec); Fed rate decision (10 Dec, prev 4.00%); Fed rate decision (27 Jan 2027).
India: market holidays only (Guru Nanak Jayanti 24 Nov, Christmas 25 Dec). No RBI date on the list.

## Questions to settle before planning
1. What exactly is forecast: the Nifty, sectors, stocks, or the event's own Actual value (CPI, rate)?
2. Accuracy measured how: direction hit rate, error vs Actual, or vs the calendar Forecast? (Agreeing with the Forecast column is agreement, not accuracy.)
3. Data sources that are allowed. Scraping investing.com may break its terms; prefer official/API sources (RBI, NSE, FRED, a licensed calendar).
4. Event-combination handling: overlapping events, and a fallback when no similar event exists.
5. Scenario count and method (Monte Carlo over past-event paths vs LLM agents), and the summary statistic (median, mean, quantile mix).
6. Baselines to beat: momentum, always-up, the calendar consensus.

## Known gaps behind the accuracy complaint
- Corporate events and macro are synthetic in the demo path.
- Impact ranking: no evidence of skill (forward-chained test).
- Many events have thin samples; events overlap in time.
- Cycle, price band and forensics context shows sample data.
