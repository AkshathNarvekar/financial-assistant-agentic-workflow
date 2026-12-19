# Market Cycle input (agent 19, `market_cycle`)

Context evidence from the Market Cycle project: the phase (Accumulation, Expansion, Distribution, Contraction) of the Nifty 50 and of each NSE stock. It is deterministic and offline.

**What the phase is.** A description of trend and momentum state. It is not a forecast: in the parent project's testing (336 stocks) the return gap between up and down phases was zero within noise. Confidence is a consistency score, not a probability, and Chance of change had AUC 0.53. The dependable early sign is a pending change (n/14 for stocks, n/15 for the Nifty 50). Every output carries these caveats in `limitations`. Downstream agents must not treat the phase as a directional signal.

**Data.** `MARKET_CYCLE_DATA_DIR`, else `../data/universe_cycle` relative to the MiroFish root. Files read: `latest.csv`, `index_state.json`. Missing or unreadable data gives quality `MISSING` with a warning; the agent never raises.

**Point in time.** The snapshot is valid only for `as_of >= snapshot date`. For an earlier `as_of` the output is `MISSING` with the warning `snapshot is newer than as_of`; present data is never used for a past date (so a backtest gets no cycle evidence until a history of snapshots exists). A snapshot more than 7 days older than `as_of` is used with a warning.

**Row handling.** As in the parent project: rows with an invalid phase, non-positive close, bad date or empty ticker are skipped; duplicate tickers keep the last row. Skips are counted in `rows_skipped` and warned.

**Symbols.** Read from `ctx.event` if present (`symbols`, `symbol`, `tickers`, `ticker`, `watchlist`, `sector`, `sectors`; object or dict). `.NS`/`.BO` suffixes and case are ignored; index symbols (`^...`) are skipped. The sectors of found symbols get a phase-mix summary.
