# Five-minute demo script

For a mentor who is not a finance specialist. Run from the `mirofish` folder: `streamlit run app/mirofish_dashboard.py`.
Say the caveats yourself before anyone asks. If the numbers carry an orange **SAMPLE view** badge, say so: the study engine
is not connected on that machine and the figures are invented layout samples.

## Before you start (one minute, off screen)

- Open the page once and click **RBI rate hike**, then wait: the first study read takes about a minute, and context sources load in the background. Both are cached afterwards.
- Start the demo on **RBI rate hike** (nine past events). The default Hindenburg card has no comparable past events, which is itself an honest answer worth showing last.
- Leave the sidebar run on the latest complete run (the default).

## 0:00 to 0:40, the strip and the idea

- **Point at**: the orange strip at the very top.
- **Say**: "This tool shows what tended to happen to Indian stocks after similar past events. Before anything else: we tested it,
  and it is no better than a plain 12-month momentum rule. So this is scenario context, not a forecast, and never advice."
- **Volunteer**: it is research context. The strip stays on screen in every state on purpose.

## 0:40 to 1:40, coverage and event

- **Click**: the **Coverage** control, in order: Nifty 50, Whole universe, A sector (pick Technology), One stock (type "tcs").
- **Say**: "The same study, four ways to look at it. Nothing is recomputed when I switch, it is a view."
- **Point at**: the coverage line under the control.
- **Say**: "Whole universe means the stocks we have price history for (about 1,100 on the live study), not all 2,225 classified. For the Nifty 50 it tells
  you how many of the 50 have prices, and the list is today's members applied to past dates, not the members of that day."
- **Click**: the event cards: **RBI rate hike**, then **Hindenburg / Adani**, then back to **Hindenburg / Adani**.
- **Say**: "Each card is a real past event from our catalogue of dated, sourced events. Horizon is how far after the event we look:
  next day, week or month. View is relative to the Nifty or in price levels."
- **Volunteer**: the events are a small hand-built list, so evidence is thin for most event types.

## 1:40 to 2:30, the plain-words card

- **Set**: coverage to **Whole universe**, horizon **Next month**.
- **Point at**: the headline of the card, the evidence badge and the "Our own test" line.
- **Say**: "The card is written by templates, not by an AI. It says how the Nifty and the most helped and most hurt sectors tended to
  move, in points better or worse than the Nifty. The badge says how many past events stand behind it. When it says 'Not enough
  evidence to call it', that is the tool being honest, and that is most of the time."
- **Volunteer**: "Our own test says about as good as momentum, not better. The badge says Marginal, never Useful."

## 2:30 to 3:15, context chips

- **Point at**: the five chips: Macro, Breadth, Cycle, Price band, Forensics. **Click** one **Source and date** expander.
- **Say**: "These are other teams' readings shown next to the answer: rates and inflation, how broad the market is, where stocks are in
  their cycle. They are display only and never change a number. A grey chip means not connected, we do not fill it with a guess."
- **Volunteer**: "Orange 'Sample' means invented values while the real source is not connected."

## 3:15 to 4:15, who is affected and scenario levels

- **Point at**: the sector tile map. **Say**: "Blue did better than the market, red did worse, hatched tiles are the weakest evidence. Size is
  the number of stocks."
- **Click**: a sector pill (for example Financial Services), then a row in the stock table.
- **Point at**: the **Scenario levels** chart that follows.
- **Say**: "Recent price on the left. On the right, the shaded cone is the middle half of what happened after similar past events,
  and the line is the median. The thin lines are individual past events. These are illustrative levels, not predictions."
- **Click**: **Pin as A**, pick another stock or sector in the selector, **Pin as B**. **Say**: "Compare puts both on one axis, rebased to 100."

## 4:15 to 5:00, the receipts

- **Scroll**: to **Details for analysts**, open **Scorecard** and then **Report**.
- **Say**: "The scorecard is the honest test: leave-one-event-out, compared with momentum and with random shuffling. The report is one
  page you can save as a PDF, with the strip, the coverage line, the chips and the levels table."
- **Point at**: the **Run record** line in the sidebar: "Every saved run has a record of its inputs and a hash, so it can be replayed."
- **Close with**: "Whole workflow, end to end, with the limits on the front of the page."

## Caveats to volunteer (say each once)

1. Not better than 12-month momentum in our own test. The strip says so.
2. Thin evidence: a handful of past events per event type, so ranges are wide.
3. Only about half of the 2,225 classified stocks have price history (the page prints the live count). Only stocks that still trade are present, which flatters past returns.
4. The Nifty 50 list is the current list applied to past dates, not point-in-time. Few of the 50 have prices after early 2024.
5. Anything marked SAMPLE is invented: sample view, sample context. They show layout only and do not follow your choices.
6. Past moves are not caused by the event alone; other news moves markets at the same time.

## If something goes wrong

- A chip says **Loading**: wait a few seconds, the page refreshes once by itself.
- **SAMPLE view** appears when the study engine is off: carry on, and say what it means.
- The chart does not draw: a plain table of lower, median and upper levels is shown instead.
