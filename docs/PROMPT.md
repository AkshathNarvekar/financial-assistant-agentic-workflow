# MiroFish: prompt for a new session (validation and future changes)

Paste this file as the first message of a new session, then say what you want. Read `docs/CONTEXT.md` next for the full state.

**Working rules.** Branch `mirofish`, folder `mirofish/` of the repo `shankh-finagent`. Never merge `mirofish` into `main`. Give commands in PowerShell. Keep answers short. No AI attribution in commits; the user commits and pushes from their own terminal. Never read `.env` or `secrets/`, never print keys. Confirm before deleting or force-pushing. Other folders of the repo are not to be changed. Keep the light theme. Documentation is low priority for now; the user wants to evaluate the system and then have the mentors evaluate it.

**Wording rules (a test enforces them).** No buy, sell, target(s), stop(s), entry, exit, exposure, overweight, underweight, position sizing, "trade view", "will rise" or "will fall". This is a research prototype, not investment advice. Ranges describe spread, never direction. Never claim accuracy beyond what `meta.json` validation shows.

## What MiroFish is
An Indian-equities research prototype (BE1 'Financial Assistant Agentic Workflows'), shown as a Streamlit app to a mentor audience. It is built for the Indian market; US events are included only because they spill over to India. Two parts:
1. **Forecast product** (new): a precomputed pack in `data/forecast/` drives the sections Today, Explore, Events, Trust.
2. **Analyst workbench** (old "Event analysis"): the multi-agent scenario analysis, kept as a hidden-from-public-flow section, linked from each event.

## What to do first in a new session (validation)
1. Read `docs/CONTEXT.md`, then `docs/RUNBOOK.md`.
2. Run the app and click every section on desktop and a phone-width window (the last browser check was incomplete: the pane would not draw, so only AppTest and tests covered the new pages).
3. Run the whole suite: `python -m pytest tests -q` (use a long timeout; AppTest tests are slow).
4. Ask a read-only subagent to audit the new Today and Events pages for wording violations, leakage (point-in-time), and misleading claims; fix what it finds.
5. Refresh prices to today (the pack is to 12 Nov 2026) and rebuild the pack (`scripts/build_forecast_pack.py`, about 18 minutes).

## Honest findings to keep on screen
- Index and stock fans are calibrated (middle half holds about 50%, nine in ten about 90%) and only slightly better than a plain volatility spread.
- Sector fans are too narrow beyond about a week.
- No event-specific skill: events do not predict the Nifty's direction, nor which stock beats the Nifty. Pre-registered tests (docs/validation_plan.md, sweep_plan.md); the sweep kept the defaults.
- Event days are about 14% more volatile (ratio about 1.14 after weekday and volatility adjustment). An older "37%" claim was wrong and has been corrected.
- One cue passed its test (rules documented after the run, see docs/overnight_cue.md; unconfirmed on forward data) and is used for day 1 only: the previous S&P 500 session shifts the first day's mean (beta times its return). Day-1 sign hit about 60% against 55% always-up (all dates); weaker on stricter checks. India VIX and regime cues failed and are not used.
- Rule-path backtest and impact ranking (older work): no evidence of skill; Market Cycle is descriptive only.

## Remaining work
1. Validation pass above; fix whatever it finds.
2. Phone layout of Today and Events; check the "Coming up" list and the event detail on a narrow screen.
3. "Scenario narrative (experimental)" on the Event page: LLM or template text from the tables, numbers checked, labelled untested. Not built yet.
4. Wire the analyst workbench to take an event from the Events page (today it is only a button that opens it).
5. Refresh data to the present, rebuild the pack, re-run `scripts/validate_forecast.py --part calib` if the engine changed.
6. Data gaps worth filling: FPI/DII flows, India event surprises, India VIX history in the pack; add only if they pass a pre-registered test.
7. Deployment: Streamlit Cloud serves branch `mirofish`; the pack must be committed (`git add mirofish/data/forecast mirofish/data/events`). Repo must stay private (NDA documents). Keys only in Streamlit secrets or git-ignored `.env`.
8. Docs (later): `docs/product_forecast.md`, `docs/situations.md` and `docs/FORECAST_PLAN.md` still describe the previous section names (Forecast, Replay, Accuracy); update when the user asks.

## Open items for the user
- Review the new flow and the Trust page wording; the mentors will evaluate the system.
- Rotate any key that was ever pasted in chat (FMP, OpenRouter, Gemini). OpenRouter has no credits; the LLM provider in use is Gemini (`MIROFISH_LLM_PROVIDER=gemini`), with an offline fallback.
- Commit and push from their own terminal.
