# Impact engine

How stocks, sectors and the Nifty moved after past events of the same type, with ranges,
hit rates and sample sizes. Agent `event_impact` (id 21, layer 3). Pure Python; no LLM
computes or edits a number. Output contract: `contracts/impact.py` (`outputs.event_impact`).

## Data

| Source | Used for |
|---|---|
| Archive (`LOCAL_HISTORY_PATH`): `<SYMBOL>.NS.csv`, `_NSEI.parquet` | stock and Nifty history up to 2024-02-23 |
| Panel cache (`..\data\panel_cache\prices`, env `MIROFISH_PANEL_CACHE`) | history after the archive ends |
| `..\data\universe_cycle\latest.csv` (env `MARKET_CYCLE_DATA_DIR`) | sector, Market Cycle phase, traded value (crore, converted to rupees) |

- The raw `Close` column of both sources is used (not `Adj Close`) so the two splice on one
  basis. Returns are price returns; dividends are excluded.
- De-duplicated by symbol and date; the archive row wins (the sources agree where they overlap).
- Session calendar is the Nifty's. Gaps of up to 5 sessions are forward filled.
- Point-in-time: no bar after `as_of` is ever loaded into the panel.
- A single-day move above 40% inside a stock-event window is treated as an unadjusted corporate
  action and that stock-event observation is dropped.
- The Nifty series starts 2017-01-02, so catalogue events before that cannot be measured.
- A missing `latest.csv` is tolerated: stocks are then "Unclassified", no sector view, shrunk to market.

## Event study

For an event type and `as_of`: catalogue events of the same type, realised by `as_of` (T0 plus
21 sessions exists), the shock itself excluded (same date or title). T0 is the last close before
`event_date` (`after_close`: the last close on or before it), as in `event_analogue`.

At 1, 5 and 21 sessions after T0: Nifty return; stock return minus Nifty return; sector =
equal-weight mean of member stock relative returns (at least 3 members with data). Summaries:
median, p25, p75 (linear interpolation), `hit_rate` (share of events whose value has the sign
of the median; 0.5 if the median is exactly 0) and `n_events`. An event is usable only if the
Nifty and at least 10 stocks have prices over the window.

Matching by direction and tags (shared with `event_analogue`, `impact.study.apply_matching`):

- Shock `direction` other than NONE/unset: analogues are the same-type, same-direction events
  if at least 3 exist; otherwise all events of the type and the warning
  `direction not matched: N same-direction events`. The count of same-direction events is
  published as the optional `n_events_same_direction` (null when no direction was given).
- `OTHER`: the mixed OTHER bucket is never used as is. Analogues are OTHER entries sharing at
  least one tag with the shock (no tags: at least one sector), and only if there are at least 3;
  otherwise no analogues (`NONE` evidence) with a warning.

`paths`: cumulative relative return (percent) per session 0..21 for the 60 most liquid stocks,
one entry per event; `sector_paths`: equal-weight sector average of member paths.

## Shrinkage

Relative returns are already measured against the market, so the market prior is 0.
With pseudo-count K = 5 and `w(n) = n / (n + K)`:

```
sector_est = w(n_sector) * sector_median
stock_est  = w(n_stock) * stock_median + (1 - w(n_stock)) * sector_est
```

Effective weights: stock `w(n_stock)`, sector `(1 - w_stock) * w(n_sector)`, market the rest.
`shrunk_to` is the largest (ties: stock, sector, market). A stock with no sector label uses
the market prior. p25 and p75 move by the same amount as the median; `hit_rate` and
`n_events` stay raw. Sector rows in the output are raw; the shrunk sector value is only the
prior for its stocks. Stocks with no observation for the type are not published.

## Evidence level

`NONE` (no usable events), `THIN` (fewer than 5), `SOME` (5 or more). `STRONG` only if
`docs/impact_validation.json` exists and `verdict.headline_passed` is true. Quality is
`LOCAL` with real prices and `MISSING` otherwise (no event, or no local price data); prices
are never fabricated, offline or not.

## Validation

`scripts/impact_validation.py` runs the pre-registered protocol in
`mirofish/impact/validation.py` (read its docstring; it was fixed before any result was seen)
and writes `docs/impact_validation.json`. Leave-one-event-out, 21-session purge, fallback same
type then all types then market; Spearman by event (stocks, sectors), sector sign hit rate,
top-minus-bottom quintile spread; baselines stock momentum, sector momentum and a
1,000-permutation shuffle; bootstrap over events (2,000 resamples, seed 20261029).
Headline: all types pooled, 21 sessions, stock Spearman; "useful" only if its CI excludes zero
and its mean beats stock momentum on the same events. The headline matches events by type only.

The report also carries an `exploratory` block (additive key): the same run with training
narrowed to same type and direction where the held-out event has a direction (at least 3 left
after the purge). It is labelled EXPLORATORY, is never the headline and never changes the
verdict. `verdict.caveat` is an additive plain-language flag (for example when the model's
margin over momentum is inside its own interval); it does not feed the decision rule.

Result on the 149-event catalogue (128 measurable against the Nifty, 124 evaluated at 21
sessions): the headline rule is met by its letter (stock Spearman 0.024, CI 0.008 to 0.039,
momentum 0.022) but the paired difference to momentum is -0.023 to +0.027, so the model is not
distinguishable from 12-month momentum, and the average rank correlation is small. Quintile
spread and sector Spearman at 21 sessions do not exclude zero. See the JSON for every row.

## Limitations

Survivorship (only stocks that still trade), small samples, overlapping events, index-relative
price-only returns, sector and phase labels from the latest snapshot rather than the event date,
and association rather than cause. The validation uses training events that can be later than the
held-out event (the purge removes window overlap, not look-ahead); the live agent never does.
