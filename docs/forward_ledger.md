# Forward ledger: rules written 18 Nov 2026, before the first stamp

Purpose: the only evidence that cannot be fitted to the past. Each day's forecast is frozen before its outcome exists, then scored against what actually happened. File: `data/ledger/forecast_ledger.jsonl` (committed, append-only). Git history gives an independent timestamp.

## What is recorded
For every subject stamped (default: the Nifty 50 index, the 11 sector baskets, the 50 Nifty 50 stocks) at the sessions 1, 5, 21 and 63 (sectors: 1, 5, 21): the 5, 25, 50, 75 and 95 percent quantiles of the cumulative return, the last close, and baseline quantiles computed from data on the same day (plain 63-day spread for everyone; EWMA-normal and the India VIX normal for the index). Each line carries the hash of the previous line, so editing or removing a line breaks the chain.

## Rules
1. **Forward only.** A stamp is accepted only when the as-of date is the latest session in the price data and has no entry yet for that subject. Past dates cannot be added.
2. **Append only.** Nothing is edited. A mistake is corrected by a new line that says so.
3. **Resolution.** A horizon resolves when the price series has h real sessions after the as-of date. The realised return is close at that session over the as-of close. Scores are derived from the ledger and prices, never stored in it.
4. **Scores.** Coverage of the 50% and 90% bands; pinball loss over the five quantiles; skill = 1 - (MiroFish loss / baseline loss).
5. **Reporting floor.** A cell (subject kind x horizon) is shown with numbers only once it has at least 30 resolved forecasts, with a binomial 95% interval for coverage; before that the page shows the count and the date the first results arrive. No claim of accuracy is made from fewer.
6. **Changes to the model** are recorded in the `model` field (pack build time and parameter hash) so results can be split by version. A version change does not reset the ledger.

## Not claimed
Overlapping horizons are not independent, so effective samples are smaller than the counts. The ledger is tamper-evident, not tamper-proof: someone who rewrites the whole file can recompute every hash, so the latest hash is printed by the stamp command and should be kept elsewhere (a commit does this).
