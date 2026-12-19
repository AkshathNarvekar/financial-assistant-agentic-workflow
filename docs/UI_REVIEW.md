# UI and workflow review: consolidated findings and fix plan (18 Nov 2026)

Sources: five read-only reviews (Today, Explore, Events, Trust plus workbench, and a live end-to-end walkthrough on desktop and a 375 px phone; no console errors anywhere). Findings below were reported by the reviewers; items marked (verify) should be re-checked when fixed.

## Verdict
The wording is honest and the engine is sound, but the product does not yet answer "what does it forecast and can I trust it" in the first screen, and several visible bugs cost credibility faster than the model does. The workbench contradicts the product. The strongest evidence (the forward record) is hidden and still empty.

## Themes, ranked

### 1. Credibility bugs (fix first, hours not days)
- **Today "Coming up"** takes the first six rows, not six families: PCE and core PCE twice, one India card of six, the RBI decision on 4 Dec pushed off. Past events (17 Nov) still listed as upcoming on Today, Events and Explore (verify).
- **Today text and chart disagree**: a 1-week sentence above a 3-month chart.
- **Sector fans ignore the 21-session cap**: the pack stores 63 sessions, `max_session` is read nowhere, and all 11 sector medians at 3 months are negative, which reads as a bearish call against "no direction view".
- **"Share of paths above the last close"** ranges 24% to 81% across stocks at 63 days: drift, not a view. Cut or demote.
- **Events detail**: column labelled "Next session" is the reacting session; "close to a coin toss" is hard-coded text; "Releases 72" against 12 listed rows; the 58% of 12 line may be shared across events (verify).
- **Trust headline** ("matched ... 47-54% and 84-91%") is not the plotted range: Nifty 2023 onward is about 61% and 96%, 2019-22 about 42%, sectors 37% and 77%. Stock "Outcomes tested 4,092" is 81 dates times 66 stocks; the event table shows 913-1,641 situations where the independent windows are 15-34.
- **Old names** ("Forecast page", "Accuracy page"), "mostly end between ... half of them" sentence, "How this is built" says no direction view while sector drift says otherwise, unformatted Fed values ("4", "3.75").
- **Missing data in copy**: text promises "Fed, CPI, jobs" but US CPI is not in the upcoming calendar.

### 2. The first screen does not answer the question
- "How to use this" box fills the phone's first screen; the headline range sits 1.5 screens down and is a dense paragraph.
- The forward record (62 frozen, 0 scored) is deep in Trust; the first accuracy a mentor finds is the replay of 30 Oct, the single worst miss, with no framing and a misleading "US core PCE + US GDP" label (the move was India-specific).
- The Trust page has no single verdict: a green check, a blue "little edge", a red "no evidence", an orange warning, in arbitrary order.

### 3. Things the mentors asked for that the UI cannot do
- A forecast for an arbitrary date, and forecast against actual for any past date.
- Event scenarios: with versus without the event, combinations of events, a "something else" bucket. Today "See the simulated range" drops the event and opens a generic page.
- India-first: the calendar is 93 US rows to 5 Indian, sectors are US-style GICS baskets (no Nifty Bank or IT), no Sensex or Bank Nifty.

### 4. Evidence presentation
- Tables where charts belong: event size (forest plot), past releases (event-study strip), sector gaps (diverging bar, or cut), closest past days (dot distribution), replay hit rates (cut or one interval chart), horizon table (small multi-horizon fan bar).
- Sector and closest-days sections add risk without evidence (about 0.1 point gaps, 451 uncorrected cells, weak flag false for all 24 dates); consider cutting.
- Event layer on the chart: 24 rules, most with a multiplier at or below the quiet-day level; draw only those at 1.05 or more, plus a swing-size strip.
- The Trust story should read: spread is honest (quoted from the plotted numbers), no proven edge over standard models (2 of 28 comparisons pass, uncorrected), no event direction skill (non-overlapping windows), live record (frozen, scored, next result due).

### 5. Workbench
- Contradicts the product: directional stances, LLM probabilities untested, silent SAMPLE fallbacks, "data stays local" false with a hosted model, "under 25 cents" is a cap, honesty strip says "no better than momentum" while the scorecard shows worse than always-up, hard-coded scorecard numbers.
- Recommended: remove from navigation; keep a cut-down "past reactions" view inside Events (no LLM, no stance); keep Scorecard and How-it-works as an About page; archive the rest behind a flag.

### 6. Phone
Navigation wraps and orphans "Analyst workbench"; calendar table cuts off after the event column; Explore fan squeezed into the right 15% under six months of history, event labels collide; Trust legends take half the plot; metric cards stack one per row; hover-only tooltips.

## Target flow
Four sections: **Answer, Events, Check, About** (workbench folded into About or removed). Rename Explore to Forecast.
1. **Answer**: subject and horizon chips with a date picker; one headline sentence and one chart that match; range cards; a scoreboard strip (live record: N frozen, N scored, first results on a date; one line of validation); a deduplicated "next 7 days" with India first. Intro text behind a popover.
2. **Events**: one row per reacting day, India pinned, US collapsed, past hidden, the row is the selector. Event page: what and why (labelled "commonly cited, not tested"), size strip with all families' intervals, past releases strip, and a scenario panel: fan with versus without the event, "combine with" multi-select, "show on forecast".
3. **Check**: verdict card first, then the live record, calibration gap chart with intervals, benchmark chart (add HAR, say "2 of 28 pass"), no-event-skill, replays last and labelled illustrative.

## Fix plan
**P0 (about 1 day, no new data)**: dedupe and filter Coming up and past events; match Today chart to its sentence; enforce the sector cap; demote the share-above tile; fix labels, captions, names, counts and the Trust headline; remove "CPI" from copy or add US CPI and jobs to the calendar.
**P1 (2-3 days)**: first screen restructure (answer, scoreboard, next 7 days); Trust verdict card and charts (coverage gap, forest plot, benchmark with HAR); event labels (multiplier at or above 1.05, staggered, three on phone); calendar as selector; pass the event to Forecast; hide the workbench and add the Events past-reactions view; phone fixes; sector defaults and basket definition.
**P2 (about 1 week)**: date picker with forecast against actual for any past date; with and without event overlay and combine-events; threshold probabilities in the pack (needs a rebuild); replay gallery.
**Later**: Indian sector indices and Sensex or Bank Nifty if data exists; experimental scenario narrative with numbers checked against the tables.

## Recommended order
P0, then Trust (the page mentors will judge), then the first screen, then the Events redesign, then the date picker and scenarios.
