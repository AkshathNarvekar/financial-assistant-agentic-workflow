# Coverage options: notes

`config/coverage.yaml` holds the reference data behind the coverage choices
(Nifty 50, the 11 sectors, the priced universe). `scripts/verify_coverage.py`
checks it against the local data.

## Sources

Nifty 50 list, checked on 2026-11-12, after the September 2026 review
(effective 2026-09-30: BSE in, Wipro out):

- moneyworks4me Nifty 50 list (page dated 2026-11-12), 50 company names.
- stockmojo Nifty page (dated 2026-10-29), 50 NSE symbols.
- NSE Indices press release of 2026-08-10 announcing the change (found through
  search; the PDF could not be opened).

The first two contain the same 50 companies. NSE's own constituent file
(`ind_nifty50list.csv`) and factsheet timed out, so the list is a two-source
agreement, not a check against NSE itself.

Sector names and counts come straight from `data/universe_cycle/latest.csv`
(2,225 classified stocks, snapshot dated 2026-10-19).

## Limits

- **Not point-in-time.** The list is today's members applied to past dates.
  Earlier event dates include stocks that joined later (for example BSE) and
  leave out stocks that were members then (for example Wipro).
- **Renamed tickers.** `ETERNAL.NS` has archive history under `ZOMATO.NS` and
  `TMPV.NS` under `TATAMOTORS.NS`; both are declared as `price_aliases`.
  Neither alias is in the panel cache, so those two have no history after 2024-02.
- **Priced universe is far smaller than the classified one.** About 502 stocks
  in the archive (to 2024-02), about 355 in the panel cache (to 2026-10), about
  740 to 765 in the union, against 2,225 classified. A stock with a sector but no
  prices cannot enter an event study.
- **Panel cache is thin for the index.** Only 8 of the 50 have panel history, so
  for events after 2024-02 most of the Nifty 50 has no prices. `JIOFIN.NS` has no
  price history anywhere (listed in 2023; not in the archive or the cache).
- Only stocks that still trade are present, so past returns are flattered.

## Updating each March and September

1. After NSE Indices announces the review (about two to three weeks before the
   last trading day of March and September), open the Nifty 50 constituent list on
   niftyindices.com and a second source.
2. Edit `nifty50.constituents` in `config/coverage.yaml`: add or remove symbols
   in the `SYMBOL.NS` form used by `latest.csv`. For a renamed stock, keep the new
   symbol and add `price_aliases` with the old one.
3. Update `as_of`, `verified_on`, `last_review_effective`, `sources` and
   `verification`.
4. Refresh the `sectors` counts and `universe` approximate counts if the snapshot
   or price sources changed (the script prints live sector counts).
5. Run `python scripts/verify_coverage.py` and
   `python -m pytest tests/unit/test_coverage_config.py`.
