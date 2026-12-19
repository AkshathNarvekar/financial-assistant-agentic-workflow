# The forecast product (Phase 5)

The dashboard (`app/mirofish_dashboard.py`) now opens on four sections: **Forecast**, **Replay a past event**, **Accuracy** and **Event analysis** (the earlier agent-based analysis, unchanged).
The first three read a precomputed *forecast pack* in `data/forecast/`, so the deployed app needs no price archive and loads instantly.

## What each section shows
- **Forecast.** Pick the Nifty 50 index, a sector or a stock (the Nifty 50 plus the most traded stocks, 257 subjects in all) and a horizon (1 week, 1 month, 3 months).
  A chart shows recent prices, the simulated range (darker band: middle half of paths; lighter: nine in ten), the median, and the scheduled events (Fed, CPI, jobs, RBI and more)
  as dotted lines. Under it: a plain-words paragraph, the ranges, the share of paths above the last close (not a probability of gain), how the stock compares with the Nifty 50,
  a "how far to trust this" box, the schedule with typical effects on swing size, how the range is built, and what it leaves out. A toggle draws a sample of the simulated paths.
- **Replay a past event.** The same range built with only the data from the day before a past event (14 large events since 2022, newest first), with what actually happened drawn over it, and where the outcome fell.
- **Accuracy.** The validation results in plain words, with every number read from the validation data in the pack: calibrated for the index and stocks, only roughly right and too narrow beyond a week for sectors,
  and no evidence that events predict direction or which stocks beat the Nifty 50.

## Refresh the data (about 15 minutes, on the machine with the price archive)
```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\refresh_prices.py            # keyless Yahoo prices, if the archive is stale
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\build_events_dataset.py     # calendar from FMP (1-2 requests)
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\build_situations.py         # situations and the regime
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\build_forecast_pack.py      # fans, paths, replays (about 11 minutes)
```
Then commit and push `mirofish/data/forecast/` (7.4 MB; `meta.json` says which close it is built to). The app warns on screen when the pack is more than a week old.
The validation files (`data/events/*.json`) are folded into the pack's `meta.json` when it is built; rerun `scripts/validate_forecast.py` and `scripts/calibrate_forecast.py` first if the model changes.

## Run it locally
```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
C:\Users\aarya\venvs\mirofish\Scripts\streamlit.exe run app/mirofish_dashboard.py
```

## Deploy (Streamlit Community Cloud)
- Repo `Aarya-Mhatre69/market-cycle`, branch `mirofish`, main file `mirofish/app/mirofish_dashboard.py`; dependencies from `mirofish/app/requirements.txt` (Streamlit 1.57 or newer, Altair).
- The forecast sections need no secrets. `GEMINI_API_KEY` (and `MIROFISH_LLM_PROVIDER=gemini`) in the app's secrets is only for the AI model in the Event analysis section; without it that section falls back to rule-based agents.
- After pushing, use Manage app, then Reboot app.

## Demo walkthrough (about 8 minutes)
1. **Framing (30 s).** "This shows how widely outcomes could spread for the index, a sector or a stock, using past behaviour and the events scheduled ahead. It does not call a direction, and we say what we tested."
2. **Forecast, index, 1 month (2 min).** Point at the dotted lines: "Fed decision, RBI decision, CPI: these days tend to swing more." Read the paragraph; toggle "Show simulated paths" for "a thousand scenarios, not one".
3. **A stock (1 min).** Pick HDFC Bank: "moves about 1.2 times as much as the Nifty 50", and the spread versus the Nifty 50. Switch to 3 months.
4. **A sector (30 s).** Pick a sector at 3 months to show the warning: "we flag where our tests found the range too narrow."
5. **Replay (2 min).** Choose an event (for example the 30 Oct 2026 core PCE and GDP day): "built the day before, with what happened drawn over it." Show a case that fell inside the range and one that did not.
6. **Accuracy (1.5 min).** "About half of outcomes landed in the middle-half range and about nine in ten in the wide range. We found no evidence that events predict direction, and we say so."
7. **Close (30 s).** "Next: connect more data feeds, refresh the pack daily, and extend to more stocks."

If asked about prediction: the system estimates a realistic spread and shows when and why the spread widens; it does not claim to know the direction, and the tests say direction is not predictable from events.

## Limits
- Earnings dates, company news and corporate actions are not modelled; stock results use only companies still listed today; less-traded stocks were not tested; sector ranges beyond a week are too narrow.
- The pack is a snapshot to one close. Index levels are not tradeable.
