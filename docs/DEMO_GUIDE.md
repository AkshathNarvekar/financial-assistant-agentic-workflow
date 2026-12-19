# MiroFish live demo guide

For presenting the dashboard to the mentor. Read it once before, keep it open while presenting.
Numbers below are from the pack built on 4 Dec 2026. If the data date on screen is newer, numbers will differ a little.

---

## 1. Before you start

- [ ] Close any old Streamlit window (it locks the venv).
- [ ] Start the app in PowerShell, from the `mirofish` folder:

```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
$env:PYTHONPATH="src;app"
..\.venv\Scripts\python.exe -m streamlit run app\mirofish_dashboard.py --server.port 8750
```

- [ ] Open http://localhost:8750 . The nav strip at the top shows: Today, Explore, Calendar, Test a date, Trust, About.
- [ ] Check the data date: the grey footer on every page says "Data to the close of ...". It should be the last trading day.
      If a yellow note says the ranges start from an older close, say so up front.
- [ ] Click once through every page so charts are cached (first load of Test a date is the slowest).
- [ ] Open the Today page last, so it is on screen when the mentor joins.
- [ ] Have this guide and `docs/FOLLOWUPS.md` open in another window.

---

## 2. The 30-second pitch

What it is:
- A tool that shows how far the Nifty 50, a sector or a stock could move by any chosen day, up to 3 months ahead.
- Each range comes from 1,000 simulated paths built from real past returns.
- Scheduled events (Fed, US CPI, US jobs, India CPI, RBI and others) make their day's range wider or narrower, by what similar past days did.
- Every past date can be tested against what really happened, and every day's forecast is frozen before the outcome and scored later.

What it is not:
- Not a direction call. It does not say up or down.
- Not proven better than standard methods (GARCH, India VIX). It is a sound, honest spread.
- Not investment advice.

One line: "Last time it described the past. Now it forecasts a range for any date, and it is judged against what happened."

---

## 3. Page by page (demo order)

### 3.1 Today

What to click:
- Nothing at first. Point at "Nifty 50, next week", the two boxes "Middle half" and "Nine in ten", and the chart.
- Scroll to "The market now", then "Coming up". Click "Details" on one release.
- Come back with the nav strip.

What to say:
- "This is the Nifty's range for the next 5 trading days, from 1,000 simulated paths."
- "Middle half means half the paths end here. Nine in ten means 90% do."
- "Coming up is the scheduled calendar. Those days get a wider or narrower range."

What the mentor will see:
- A sentence with the range, two metric boxes, a price line with the blue band after the last close.
- A strip with the live record and "See the evidence" button.
- Market now: Nifty level, Recent turbulence, Past month, India VIX.

Likely question: "Why not one number?"
Answer: "One number would be a direction call, and our tests found no reliable direction skill. The range is what we can defend."

### 3.2 Test a date (the main part of the demo)

What to click:
- "1. Which date?" pick a date. "2. What happens that day?" choose under "Assume". "3. Which market?" choose under "Show".
- Past dates: "Draw the range using prices up to" (1 day / 1 week / 1 month / 3 months before).
- Past date choices: "Plain range", "An event of my choice".
- Future date choices: "Our forecast", "No events", "Scheduled events I pick", "An event of my choice".

What to say:
- "Any date. A past date is judged against what really happened. A future date is a forecast from the latest close."
- "I can switch events on and off, combine them, or add my own event with a size."

What the mentor will see:
- A quote header: price, change on the day, Open, High, Low, Prev close, 52-wk high, 52-wk low.
- A price line chart with hover, a dotted line at the last close, and the range band.
- Past date: an orange line of what really happened and a blue box saying where it landed.
- Future date: three boxes, "Middle half (50% of outcomes)", "Nine in ten (90% of outcomes)", "Compared with no events".

Likely question: "How early can I go?"
Answer: "From about Feb 2024 (21 Feb 2024 in this pack; it moves forward as data is added). Each range needs about 3 years of earlier prices plus up to 3 months of lead."

Scripts for this page are in section 4.

### 3.3 Calendar

What to click:
- "Show": "Upcoming". "Where from": All, then India, then US.
- Click a row in the table, or use "Open an event". Pick "Fed rate decision" on Thu 10 Dec.
- Inside the event: "Simulate this event on the market", then "See the simulated range around this date".
- Optional: "Show" → "Past events", pick one under "Past event" (a replay of a range built before that event).

What to say:
- "This is the economic calendar, US and India. Upcoming high-importance events were copied from investing.com and cross-checked with FMP."
- "For each event: what it is, how big the Nifty's move usually is on that day, and what happened after the last releases."
- "The chart shows the Nifty range with and without this one event."

What the mentor will see:
- A table of releases with expected and previous values.
- A with/without chart, a size chart against 1.0, a chart of past reactions, sector and closest-past-days tables in expanders.

Likely question: "Why is there no RBI date?"
Answer: "The investing.com list we copied had none in the window. RBI rate decisions are in the history and can be added with An event of my choice."

### 3.4 Explore

What to click:
- "Show": Nifty 50 index, Sector, Stock. "Horizon": 1 week, 1 month, 3 months.
- "Chart options": turn on "Simulated paths"; for a stock, "Compare with Nifty 50".
- "What if: with and without scheduled events": edit "Events to include".
- "Add a shock nobody scheduled (your assumption)".
- "Chance of crossing a level": type a % move.
- Expanders: "Numbers for a week, a month and three months", "Scheduled in this window".

What to say:
- "3 months is 63 trading days, the full window the mentor asked for."
- "Turn on Simulated paths: these grey lines are some of the 1,000 paths. The band is just their spread."
- "A stock is the Nifty path times its beta plus its own noise, so stock and index ranges always agree."

What the mentor will see:
- Fan chart, the with/without chart, three boxes ("Nine in ten, no events", "With chosen events", "With every event"), a bar chart "Which event day adds the most width".

Likely question: "Events barely change the 3-month range. Why?"
Answer: "Correct, and that is honest. An event matters on its day. Over weeks, ordinary volatility dominates."
Note: sectors stop at 21 trading days (they failed the 3-month test).

### 3.5 Trust

What to click:
- Read "The short version". Then scroll through the chart sections. Open "Show the numbers" only if asked.
- End on "What we do not claim".

What to say:
- "Ranges were about right overall, but not steady across periods." (Nifty 1 week: about 51% inside the middle half, 88% inside nine in ten.)
- "No proven edge over GARCH or India VIX at any horizon."
- "No evidence that events predict direction. They only change size: event days had about 14% larger Nifty moves."
- "One global cue is used: the last US session, for day 1 only."
- "The live record freezes forecasts before the outcome. This cannot be fitted to the past."

What the mentor will see:
- Coverage charts against the ideal 50% and 90%, a baseline bar chart, a sector warning, the evidence chart, the live record box (Forecasts frozen, Days stamped, Scored so far, Log intact).

Likely question: "Then why use it?"
Answer: "It is honest, tested on data from before each date, and it handles events and any date. The edge is the workflow, not a secret signal."

### 3.6 About

What to click:
- Scroll. Open "What this does not include".

What to say:
- "From prices to a range in seven steps. Step 6 is the frozen log, step 7 the score."
- "Grey lines are paths, bands are their spread. Ranges grow with time; stocks swing more than the index."

What the mentor will see:
- A flow diagram, a paths chart, a width chart, the event-size chart for the next scheduled days, the stock-follows-index diagram, the live record.

Likely question: "Where does the data come from?"
Answer: "NSE prices (Yahoo), FMP economic calendar, and the investing.com list for upcoming events. A scheduled GitHub Actions job refreshes prices, rebuilds the pack and stamps the ledger on weekdays."

---

## 4. Perfect scenarios for Test a date

### (a) Past date judged against what happened: election result, 4 Jun 2024

Steps:
1. Test a date → "Date": 4 Jun 2024.
2. "Draw the range using prices up to": "1 day before the date".
3. "Assume": "Plain range". "Show": "Nifty 50 index".

What happens: the Nifty fell 5.9% that day. The 1-day nine-in-ten range was about -1.8% to +1.5%. The blue box says "below the nine-in-ten range".
Say: "A clear miss, and we show it. Nobody's plain range catches an election shock. This is why one date is not a test."

4. Change to "1 month before". Now the range (about -4.5% to +6.4%) holds the -2.6% move, "inside the nine-in-ten range but outside the middle half".
5. Back to "1 day before", "Assume": "An event of my choice", "Event": "Election result" (size starts near 2.8), "Lands on" 4 Jun. The range widens a lot. Point at the what-if line under the chart.
6. Switch "Show" to "Stock", pick State Bank of India. SBI fell 14.4%: still far outside. Say: "Company-specific shocks are not modelled; that is listed on About."

Backup dates (also big moves, all inside the window): 7 Apr 2025 (tariff crash, -3.2%), 12 May 2025 (+3.8%).
With "1 month before", 7 Apr 2025 lands "inside the middle half": a good contrast.

### (b) Future date with "Scheduled events I pick": Fed, 10 Dec 2026

Steps:
1. "Date": Fri 18 Dec 2026 (10 trading days ahead).
2. "Assume": "No events". Note the nine-in-ten range (about -5.1% to +5.2%).
3. "Assume": "Scheduled events I pick". In "Events to include" pick "Thu 10 Dec · Fed rate decision + FOMC statement (+4 more)".
4. Add "Fri 11 Dec · US CPI..." and "Mon 14 Dec · India CPI...".
5. "Show": "Nifty 50 index", then "Stock" → HDFC Bank.

What happens: Fed alone makes the range about 4% wider; all three about 5%. Event days are marked on the chart.
Say: "Combinations work. The effect is modest because the Fed day's past moves were only about 1.1 times a normal day."
Then switch "Assume" to "Our forecast": every scheduled release up to that date is switched on.
Optional: pick Thu 28 Jan 2027 for the next Fed decision, about 38 trading days ahead.

### (c) "An event of my choice" on a stock

Steps:
1. "Date": Fri 11 Dec 2026 (5 trading days ahead).
2. "Assume": "An event of my choice". "Event": "Election result". "Lands on": Fri 11 Dec. Keep the size slider at its start (about 2.8).
3. "Show": "Stock" → State Bank of India.

What happens: SBI's nine-in-ten range goes from about -5.9%/+6.2% to about -7.4%/+7.8%. "Compared with no events" shows about +25% wider.
4. Move the size slider to 4.0: wider again. Move it to 1.0: back near plain.
Say: "The size starts from how big the Nifty's move was on past days like this. The stock follows through its beta (about 1.04) plus its own noise. This is an assumption, not a prediction that it happens."
Variant: pick "Fed rate decision" or "RBI rate decision" instead; the starting size is much smaller (about 1.1).

---

## 5. Follow-up scorecard

| Mentor ask | Where shown | Status | Honest line |
|---|---|---|---|
| More simulation numbers (~1,000 scenarios) | Footer on every page; Explore "Simulated paths"; About | Done | 1,000 paths per subject, 262 subjects (Nifty, 11 sectors, 250 stocks). |
| Economic calendar from investing.com in the output | Today "Coming up"; Calendar; Test a date "Our forecast" / "Scheduled events I pick" | Partly | Upcoming list was hand-copied from investing.com on 13 Nov 2026 and cross-checked with FMP. Not scraped (may break its terms). The daily job does not refresh the calendar. |
| Forecasts up to 3 months | Explore "Horizon" → 3 months; Test a date up to 63 trading days | Done | Stocks and index to 63 days; sectors stop at 21 (failed the longer test). |
| Accurate, not descriptive | Trust | Partly | It forecasts a range now. Ranges are about right overall, not steady across periods, no edge over GARCH / India VIX. |
| Any date | Test a date | Done | Past from about Feb 2024; future up to 63 trading days from the last close. |
| Scheduled events and combinations | Test a date "Scheduled events I pick"; Explore "What if" | Done | Events change size, not direction. A shock nobody scheduled is only your own assumption. |
| Judged against actuals | Test a date (past); Trust; live record | Done | Live record: 186 forecasts frozen on 3 days, 248 outcomes scored. Index groups are still below the 30-result reporting floor. |
| Event's own actual value (CPI print etc.) forecast | Not shown | Not done | We forecast market ranges, not the release numbers. |
| Direction from events | Trust "No evidence that events predict direction" | Not done | Tested and failed in both periods; we say so. |

---

## 6. Hard questions, honest answers

**"Is it accurate?"**
Ranges hold about the right share of outcomes on average (Nifty 1 week: about 51% in the middle half, 88% in nine in ten). They are not steady by period: the 3-month index range was too narrow in 2019-2022 and a bit too wide since 2023. No edge over GARCH, India VIX or a plain spread.

**"What does the live record say so far?"**
Only stocks have enough results. 1 day: 50% / 90%, right on target. 1 week: 59% / 94%, a bit wide. Against a plain 63-day spread it is slightly worse (about -1%). Too early to claim anything.

**"Why 186 frozen but 248 scored?"**
One frozen entry is one subject on one day with several horizons. Each horizon is scored separately.

**"Why no direction?"**
We tested it with a rule written down in advance. Events did not predict direction or which stocks beat the Nifty, in either period. The same test finds a planted effect on made-up data, so it can see one.

**"Why use the median, then?"**
The blue line is the median of the paths, drift is deliberately shrunk, so it sits near zero. Read the band, not the line.

**"Do events matter at all?"**
Yes, for size: event days had about 14% larger Nifty moves. Over weeks the effect is small next to normal volatility.

**"What about the global cue?"**
Only the last US session (S&P 500), only for day 1. It passed for day 1 only and is not yet confirmed on new data. India VIX and regime cues failed and are not used.

**"Data gaps?"**
- Calendar is fixed at the last manual build; no new releases are added by the daily job.
- The ledger has 3 stamp days (17 Nov, 19 Nov, 4 Dec), so the daily job has not run every weekday.
- No earnings dates, company news or splits in stock ranges.

**"Delisted stocks?"**
History holds only companies listed today, which flatters past stock results (survivorship). 20 old symbols with no Yahoo data since 2024 are on a skip list (`config/delisted_symbols.yaml`) so the refresh does not fail on them.

**"Is this AI?"**
The forecast is a statistical simulation (filtered historical simulation), not an AI model. The earlier AI workbench is hidden; it had no proven skill.
