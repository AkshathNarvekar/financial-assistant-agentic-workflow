# Forecast plan: from "what followed similar events" to "what the simulated outcomes look like next"

Decisions so far: forecast how a **sector or stock** behaves after an **event**, as **many simulated scenarios**, up to **3 months** (63 sessions). Validate by replaying past events and scoring them against what happened. Data: FMP and yfinance. Events: the three-star list (US and India). Accuracy method: my call (below).

## What "accurate" will mean (fixed before any tuning)
- Judged only on events the model had not seen (walk-forward: train on events before date t, forecast at t, score against reality).
- Metrics per horizon (1, 5, 21, 63 sessions): direction hit rate; error of the median; **interval coverage** (does the 25-75 band contain the outcome about 50% of the time, the 5-95 band about 90%); pinball loss.
- Baselines to beat: plain volatility (random walk), 12-month momentum, unconditional history.
- A feature that does not beat the baselines out of sample is reported as "no skill" and not shipped as a forecast. A calibrated, honest fan chart is still a valid product.
- Agreement with the calendar "Forecast" column is shown as a side note only.

## Phases
**0. Events dataset (about 1-2 days). DONE 16 Nov 2026, see docs/events_dataset.md.** One table `data/events/events.parquet` (plus CSV export): event id, date/time, country, name, type, importance, actual, forecast, previous, surprise (actual minus forecast, standardized). History from the FMP economic calendar (verified: works on your plan, rows back to 2019, with actual/estimate/previous/impact); the upcoming list you pasted is merged in; India events (RBI MPC, CPI, GDP, budget) added from FMP or the existing catalogue. Cached prices from yfinance and the existing archive. Retrieval then reads one local file.

**1. Event features and combinations (about 2-3 days). DONE 16 Nov 2026, see docs/situations.md. Finding: event composition raises next-day volatility (about +14% after adjusting for weekday and volatility regime) but does not predict the Nifty's direction; Phase 2 should simulate volatility-based fans and test stock/sector behaviour relative to the Nifty.** Describe each date by a feature vector: which event types fall within a few days, the sign and size of each surprise, and the market regime (trend, volatility). Look up the closest past dates (nearest neighbours) instead of requiring an exact event match. Overlapping events (for example Fed day plus CPI) become one combined situation. If nothing similar exists, the system says so and falls back to plain volatility.

**2. Scenario simulation (about 3-4 days). DONE 16 Nov 2026, see docs/forecast_simulation.md. Index fan is calibrated (coverage 0.45-0.52 / 0.88-0.91) and 2-4% better than plain baselines; stock and sector fans are built but not yet validated (Phase 3).** For a chosen stock or sector, draw 1,000 paths: bootstrap relative-return paths from the nearest past situations, scaled to today's volatility, with one shared market and sector component so stocks stay consistent. Output a fan (5/25/50/75/95 percent), the probability of ending up, and the worst/best typical day. The summary statistic (median, mean, quantile mix) is chosen by validation, not assumed.

**3. Walk-forward validation (about 2-3 days). DONE 16 Nov 2026, see docs/validation_phase3.md. Verdict: no event-specific skill (stock vs Nifty); stock fans calibrated; sector fans too narrow beyond 21 sessions (fix in Phase 4); product claims calibrated spreads only.** Replay every historical three-star event (2019 to 2026) with the Phase 2 model, using only earlier data. Report calibration, hit rate and loss against the baselines, per event type, sector and horizon, with sample sizes and confidence intervals. This is the first honest answer to "is it accurate?".

**4. Parameter sweep (about 2 days). DONE 16 Nov 2026, see docs/sweep_phase4.md. Result: flat optimum, defaults kept; block bootstrap helps sectors a little but fails the adoption rule; sector fans stay too narrow beyond a few weeks (product limits them).** Number of neighbours, volatility scaling, shrinkage, horizon, summary statistic. Select on earlier folds, report on an untouched later period, and keep the sweep log.

**5. Product (about 3-4 days). DONE 17 Nov 2026, see docs/product_forecast.md: Forecast, Replay and Accuracy sections on a precomputed pack (data/forecast, 7.4 MB), light theme, phone-checked; wording audited and code reviewed by independent subagents, findings fixed (including a point-in-time leak in replays).**** Upcoming-events calendar page; pick an event, a sector or a stock; fan chart plus probability of up; an honest "Accuracy" tab fed by Phase 3; precomputed results stored as parquet so the demo is fast; LLM used only to explain combinations in words, never to produce numbers. Deployable on the Streamlit app with secrets.

## Risks
- Three-star events are few per type, so many pairs will have thin evidence. Pooling by surprise size across event types is the main mitigation.
- Events overlap, so effective sample size is smaller than the count. Validation counts independent episodes.
- Honest outcome may be "limited skill". Then the deliverable is calibrated uncertainty and a clear accuracy page, which is still more defensible than a point forecast.
- FMP calendar quality (late revisions, missing forecasts) needs a data audit in Phase 0.

## Needs from you
- Confirm the India three-star events to include (RBI MPC decisions, CPI, GDP, PMI, budget), or let me pull them from FMP and show you the list.
- Confirm that the live-demo fallback stays (offline run if the AI model is slow).
