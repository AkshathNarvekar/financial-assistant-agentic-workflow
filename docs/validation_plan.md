# Phase 3 validation: criteria fixed before the results were computed (16 Nov 2026)

Two questions, each with a pass rule written down first. Results go in `docs/validation_phase3.md`.

## A. Are the stock and sector fans calibrated?
Walk-forward (each fan uses only data before its date), about 60 liquid stocks spread over sectors and the 11 sector baskets, every 21st session from 2020, horizons 1, 5, 21, 63 sessions.
- **Pass:** the 25-75 band holds the outcome between 43% and 57% of the time, the 5-95 band between 83% and 97%, and the pinball-loss skill is not below 0 against both baselines (zero-mean bell curve with the stock's trailing 63-day volatility; the stock's own last 1,000 sessions of h-day returns).
- Reported by horizon and by group. A group that fails is shown as failing.

## B. Do stocks behave differently from the Nifty after specific events (is there anything to forecast beyond a spread)?
For every past situation (docs/situations.md) and every stock, the realized return minus the Nifty's over h sessions. The event-conditioned forecast is the weighted mean of the stock's relative return in the closest past situations (outcomes finished by then; never the situation itself).
- **Metric:** the cross-sectional rank correlation (IC) between forecast and realized relative return across stocks on each situation, minus the IC of the baseline "the stock's average relative return over all earlier situations" (what a stock did regardless of the event). The difference isolates event-specific information. Momentum (12 minus 1 month) is reported as a second reference.
- **Primary horizon:** 21 sessions. 5 and 63 are reported as secondary.
- **Pass (event-specific skill supported):** the mean IC difference is above 0 with a t-statistic of at least 2 on non-overlapping situations (spaced at least h sessions apart), **in both 2019-2022 and 2023 to now**, and the top-decile minus bottom-decile realized spread is positive in both periods.
- **Otherwise the verdict is "no evidence of event-specific skill"** and the product shows spreads only, with no event-specific tilt.
- **Families:** the same difference is computed per event family for context. With many families tested, only results that survive a Holm correction at 5% are called significant; the count that look significant before correction is reported beside it.

## Known biases (stated up front)
- Survivorship: the price panel holds stocks that exist now; delisted names are missing. This flatters any stock-level forecast.
- Overlapping windows inflate naive t-statistics; the non-overlapping t is the one that counts.
- Forward-filled prices (up to a few sessions) slightly understate the volatility of illiquid names.
