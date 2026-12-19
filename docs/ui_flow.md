# Dashboard flow

One screen, coverage and context first, answer first. `streamlit run app/mirofish_dashboard.py` from the `mirofish` folder.
The page must be readable in about five seconds by someone who is not a finance specialist; analyst detail is one scroll or click away.
The product is research context, never advice. The price-path view is called **Scenario levels**.

## Top to bottom

1. **Honesty strip.** Always the first thing on the page, in every state (no run, no event, any coverage): "Tested: no
   better than 12-month momentum. Scenario context only, not a forecast." The text is the `ScenarioView.honesty_strip`
   default; when the producer of a view overwrites it (because the validation report changed) the page shows that wording.
2. **Ask panel.**
   - **Coverage** (segmented): *Nifty 50*, *Whole universe*, *A sector*, *One stock*. A sector adds a dropdown of the
     11 sectors; a stock adds a type-ahead over symbol and company name (the label carries both). Changing it only
     changes the view; the study is not rerun.
   - **The honest coverage line**, under the control: "Whole universe = the ~740 stocks with price history, not all 2,225
     classified."; "Nifty 50: N of 50 have prices." plus "The list is today's members applied to past dates, not the members
     of that day."; for a sector, how many of its classified stocks have prices; for a stock, whether it is in the study.
   - **Event cards**: RBI rate hike, Budget day, Hindenburg / Adani, COVID crash (catalogue presets) and Custom event.
     Custom opens the event form (title, type, date, description). Every other catalogue event is under Advanced.
   - **Horizon** (next day, next week, next month: 1, 5, 21 trading days) and **View** (versus the Nifty, or price levels).
   - **Advanced**: what to run (an event, or a market view for a date), browse all catalogue events, direction, tags,
     as-of date, minimum past events, liquid stocks only, live data and AI models (disabled without `GEMINI_API_KEY`).
     Direction is passed into `EventShock` and only picks same-direction past events. An as-of date before the event
     is ignored with a note. Fewer past events than the minimum shows the evidence as thin.
   - **Run full analysis** runs the pipeline (the analyst layer). The views below do not wait for it.
3. **In plain words** (Level 1), scoped to the coverage. One card written by Python templates (never a language model):
   the event, what the Nifty tended to do over the next day, week and month, and, by coverage, the most helped and most
   hurt sectors (whole market, Nifty 50), the sector and its best and worst stocks (a sector), or the stock itself and what
   its estimate rests on (one stock). Evidence badge (None, Thin, Some, Strong), the result of our own validation test, and
   a one-line caveat. "Not enough evidence to call it." opens the card when evidence is None or Thin, or the validation
   says "no evidence of skill". A validation labelled "useful" is never taken at face value: with a caveat, or an
   interval that reaches zero, the badge reads "Marginal: about as good as simple momentum". A badge says where the
   numbers come from when it is not the engine: **From the saved run**, or **SAMPLE view**.
4. **Context.** Five chips: Macro, Breadth, Cycle, Price band, Forensics, from `ContextBundle.chips()`. Each shows
   Connected, Sample or Not connected, one plain sentence, and (in an expander) source, date, quality and limits. A
   slice that is not connected stays "Not connected": it is never filled with a default. Context is display only and never
   changes a number. Slow sources load in the background; the chips read "Loading" and the page refreshes once.
5. **Who is affected** (Level 2), scoped. Whole market and Nifty 50: a sector tile map (colour is the typical move
   against the Nifty on a blue to red scale, size is the number of stocks or traded value, hatching is thin evidence), a
   sector picker, and the stock table. A sector: a tile map of its stocks. One stock: no map, only its table row. The table
   has search, sorting, hit rate, past events, evidence, Market Cycle phase; a row click selects that stock below.
6. **Scenario levels.** For the coverage itself (index, basket, sector or stock) or any sector or stock inside it: recent
   history, a shaded cone from the 25th to the 75th percentile of what happened after similar past events, the median,
   a normal-day band, and thin named past-event lines (drawn by `mf_scenario_chart`). If the chart module is absent a plain
   table of lower, median and upper levels is shown instead. Levels are illustrative, from past analogues.
7. **Compare.** Pin the shown subject as A, change the choices, pin another as B; `mf_compare` draws both rebased to 100.
   Without it, two tables.
8. **Details for analysts** (Level 3). The headline read, a run-record line (the first 12 characters of the run manifest
   hash, when the run has one) and tabs: Scenarios, Past events, Replay with outcome (past events with local price history),
   Experts and consensus, Evidence, Run details, Report, Scorecard, How it works.
   - **Report**: one-page HTML download with the honesty strip, the coverage line, the plain-words text and sector table,
     the context chips, the Scenario levels table for the selected subject, and the headline read.
   - **Scorecard**: the backtest scorecard plus the impact validation verdict and caveat, the exploratory
     type-plus-direction result (labelled as not part of the pre-registered test), or "Not validated yet".
9. **Sidebar.** Past-run picker (default: latest complete run; incomplete runs and test artifacts hidden unless the toggle
   is on; `*.manifest.json` files are never listed as runs) and status chips.
10. **Older runs.** A run without `outputs.event_impact` still renders: the coverage views then use the engine or a labelled
    sample, and Level 3 appears as before.

## Where the numbers come from

In order: the engine (`mirofish.impact.views.build_scope_overview` and `build_scenario_view`), the saved run when its
event is the one on screen (its `outputs.event_impact`, filtered to the coverage), then the shipped sample
(`tests/fixtures/*.json`, invented values, always labelled SAMPLE). An engine error falls back with a one-line note.
Context comes from `mirofish.context.builder.build_context_bundle`, or the sample bundle labelled SAMPLE.

## Speed

Listing reads only the `summary` block at the head of each artifact. Listing, loading, the validation report, the study
calls and local price history are cached on file mtime or on the call (caches carry a schema version). Heavy imports run on
a background thread after the first paint, and the context builder runs in a worker thread. The coverage views are one
fragment, so its own controls rerun only that section. A coverage, event card, horizon or view change never reruns the
pipeline. The pipeline runs inside `st.status` with per-wave progress.

## Wording

No instruction wording is ever shown: nothing that tells a reader to act on a stock, no price goals, no loss limits, no
sizing. Free text from artifacts, views and the validation report passes through the clean-up functions; tests scan every
rendered string (`tests/helpers/wording.py`) for every coverage and view.
