# Scenario levels and coverage views

Coverage (the whole market, the Nifty 50, one sector, one stock) is a VIEW over a universe
study that is computed once. Each view yields a `ScenarioView` (contract: `docs/contracts_v2.md`):
illustrative price levels read off what happened after past events of the same type. Descriptive
only: no forecast, no advice. Code: `src/mirofish/impact/{coverage,views,evidence,rows,loader}.py`.
Tests: `tests/unit/test_coverage_engine.py`, `tests/unit/test_scenario_levels.py`.

## Calls (for the UI)

```python
from mirofish.impact.views import build_scenario_view, build_scope_overview
from mirofish.impact.coverage import resolve, search

build_scenario_view(scope: Scope, event_type: str, as_of: date, event_date: date | None = None,
                    direction: str | None = None, tags: Sequence[str] = (), horizon: int = 21,
                    subject_id: str | None = None, *, event_title: str | None = None,
                    panel=None, catalogue=None, config=None, cache_dir=None, use_disk=True
                    ) -> ScenarioView

build_scope_overview(scope, event_type, as_of, event_date=None, direction=None, tags=(),
                     horizon=21, *, panel=None, catalogue=None, config=None, cache_dir=None,
                     use_disk=True) -> dict

resolve(scope: Scope, panel, config=None, members=None) -> Resolved
search(query: str, panel, limit=10, config=None) -> list[{"symbol", "name", "sector"}]
```

* `event_type` is the `ShockType` value (`"RATE_DECISION"`). `event_date` excludes a catalogue
  event on that date (the shock itself); `direction` / `tags` narrow analogues exactly as in
  `impact.study.apply_matching`. `horizon` is the last session drawn (levels are sessions
  `0..horizon`); `ScenarioView.horizons` is `[1, 5, 21]` cut at `horizon`, plus `horizon`.
* `subject_id` (optional) draws the levels of one member of the scope while `scope` stays as
  given: a stock symbol (any scope; must be in the scope, else `ValueError`) or a sector name
  (universe or Nifty 50 scope). For a STOCK scope it is ignored if it is that stock.
* `event_title` defaults to `"Rate Decision event"` style text; `panel`, `catalogue`, `config`,
  `cache_dir` are test hooks (default: `load_panel`, `config/events.yaml`, `data/cache/impact`).
* The functions are plain (no Streamlit). They load the price panel on first use (about 20 s cold
  for the full universe on OneDrive, then cached in memory per `as_of` and price-data stamp), so
  call them from a cache or a worker, not on every rerun.

### `ScenarioView` (frozen contract, produced here)

| Scope | `subject.kind` | Price drawn | `last_close` |
|---|---|---|---|
| STOCK | STOCK | real OHLC, last 120 sessions to `as_of` | stock's last close |
| NIFTY50 | INDEX | real Nifty (`_NSEI`) OHLC; the constituent table comes from the overview | index close |
| SECTOR | SECTOR | equal-weight basket of the sector's priced stocks, drawn from closes (open = previous close) | 100 (basket rebased so the latest close is 100) |
| UNIVERSE | BASKET | same, all priced stocks | 100 |

* `levels_abs`: per session `0..horizon`, p25 / median / p75 across analogue events of the
  subject's OWN cumulative percent move, applied to `last_close`. `levels_rel`: the same for the
  move relative to the Nifty (empty for the Nifty itself). `baseline_band`: `last_close * (1 +/-
  sigma * sqrt(session))`, sigma = the subject's own daily volatility over its last 252 sessions
  (empty when fewer than 60 daily returns).
* `analogues`: one line per past event the subject has data for (`path_abs` rebased to
  `last_close`, `path_rel`). A STOCK always gets all its own lines (no top-60 cap).
* `n_events` = events behind the study; `n_events_subject` = events with the subject's own data.
* `honesty_strip`, `validation_label`, `validation_caveat` come from `docs/impact_validation.json`
  (no report: "Not yet tested against simple baselines..."); `caption` is the contract default.
* An unknown or unpriced stock returns a valid empty view (`last_close None`, no levels,
  `evidence_level NONE`, a warning), never an exception.

### Thin evidence

A stock (or sector) with fewer than 5 own analogue events does not draw its cone from them. The
cone comes from the pooled stock-event observations of its sector (excluding itself; needs at
least 15 observations over 3 events), else of the whole market; a sector basket falls back to
the universe basket. `shrunk_to` is then `sector` or `market`, the stock's own lines stay, and a
warning says so. A cone is never one point after session 0: a stock's own cone is widened to at
least 25% of the pooled sector (else market) spread, and every cone has a last-resort minimum of
0.01 percentage points x sqrt(session). Evidence: own mode `evidence_level(n_own)` (STRONG only
if the validation headline passed); fallback mode THIN; then capped by `data_ceiling`.

### Data ceiling (`impact/evidence.py`)

`data_ceiling(present, total)` is a pure cap: nothing present gives NONE, under 25% present THIN,
under 50% SOME, otherwise no cap. Used for a stock (events with its data / events in the study),
a basket (members with prices / members requested) and, in the agent, sector rows and the whole
output (median stocks priced at an event / universe size). A last bar more than 10 sessions
before `as_of` caps a stock at THIN.

### `build_scope_overview` return shape (plain JSON types)

```
{"schema": "1.0", "scope": {...}, "scope_key": "nifty50", "label": "Nifty 50",
 "event_type", "as_of", "event_date", "direction", "horizons": [1, 5, 21],
 "n_events", "n_events_same_direction", "evidence_level",
 "market":  {"21": {"median", "p25", "p75", "n", "hit_rate"}},
 "sectors": [{"sector", "n_stocks", "evidence", "rel": {"21": {...}}}],   # outputs.event_impact shape
 "stocks":  [{"symbol", "name", "sector", "phase", "traded_value", "n_events_stock",
              "rel": {"21": {"median", "p25", "p75", "hit_rate", "n_events", "shrunk_to"}}}],
 "coverage": {"requested", "with_prices", "with_evidence", "text", "nifty_members_missing"},
 "warnings": [...], "notes": [...], "limitations": [...]}
```

Rows are the universe study's rows filtered to the scope, so a Nifty 50 or sector row equals
the same stock's or sector's universe row. Stocks are sorted by traded value. `phase` is hidden
for a replay older than the Market Cycle snapshot. Coverage text examples: `Nifty 50: 50 of 50
have prices`, `Whole market: 1121 of 2225 classified stocks have prices`.

## Study cache

One study per (event type, direction, tags, `as_of`, event date, max horizon, price-data stamp,
catalogue signature). Memory first (4 studies), then `data/cache/impact/study_<hash>.pkl`
(git-ignored; override with `MIROFISH_IMPACT_CACHE`). Switching scope never recomputes it
(`views.STATS` counts computes and hits).

## Coverage resolution (`impact/coverage.py`)

`resolve` returns `Resolved(symbols, sector_names, label, nifty_members_missing, notes, requested,
with_prices, coverage_text)`. NIFTY50 uses `config/coverage.yaml` (today's members applied to past
dates; not point-in-time), following `price_aliases`; SECTOR uses the panel's sector labels with
the classified count from `latest.csv`; STOCK accepts a symbol with or without `.NS`, in any case,
or a renamed ticker; UNIVERSE is every priced stock.

## Prices (`impact/loader.py`)

Sources, newest first: extension directory (`LOCAL_HISTORY_EXT_PATH`, default `history_ext` beside
the archive folder, if present), archive, panel cache. Extension rows replace archive rows on
overlapping dates. Where the extension's `_manifest.json` flags a basis shift (split, bonus,
demerger after the archive was cut), the archive rows are multiplied by its `level_ratio`; with no
manifest entry the ratio is estimated from the overlap (median close ratio, applied only when
more than 0.5% from 1), so the join carries returns, not a level jump. `price_aliases` fold an old
ticker's history into the new one for older dates (ETERNAL uses ZOMATO, TMPV uses TATAMOTORS) and
drop the old symbol from the universe. `panel.last_bar` and `panel.sources` hold each symbol's last
bar, source tags, rescale ratios and counts; `panel.stale_symbols()` lists names whose last bar is
over 10 sessions old.

## Limitations carried in every view

Survivorship (only stocks that still trade); few events per type; overlapping events; price-only
levels; sector labels from the latest snapshot; the equal-weight basket differs from a cap-weighted
index; the Nifty 50 list is current, not point-in-time; names with few own events borrow their
range from the sector, then the market.
