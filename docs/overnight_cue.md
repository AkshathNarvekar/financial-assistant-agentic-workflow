# Overnight cue (previous US session for day 1)

**Status of this document.** Written on 17 Nov 2026, after the test had been run. It describes the rule as implemented in `src/mirofish/forecast/overnight.py` and the results as stored in `data/events/calibration_index.json`. It is not a time-stamped pre-registration; earlier wording in the code that said the rules were "fixed in advance" could not be proven from the repository history (nothing was committed then). Treat the result as an exploratory finding that has not yet been confirmed on forward data.

## Rule
Shift the centre of the Nifty's first-session return by `beta x (S&P 500 log return of the US day just ended)`. Beta is the slope of Nifty on S&P 500 returns over the last 750 Indian sessions, no shrinkage (shrink = 1.0). Only S&P 500 closes dated on or before the as-of date are used. Later sessions are unchanged. The cue is available only after the US close (about 02:30 IST); before that the shift is zero.

## Results (walk-forward, every 5 sessions, 388 dates; read the numbers from `calibration_index.json`, not from here)
- Day-1 sign hit about 60% against 55% for always-up over all dates; about 59% against 52% in 2023 onward (re-run 17 Nov after the seed fix; was 63% before).
- Pinball gain from the shift: about 3.9% in 2019-22, about 1.3% in 2023 onward, and 0.2 to 0.7% beyond day 1.
- The gain is shrinking over time, so it may not survive.

## Open checks
- Confirm on forward data through the forecast ledger (see the roadmap, item B6).
- Compare against an EWMA-normal baseline and against India VIX implied volatility, not only the trailing-63-day normal.
- Sign hit is not a proper scoring rule; judge by pinball/CRPS with a Diebold-Mariano test.
