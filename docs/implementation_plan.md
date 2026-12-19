# Implementation plan: stock, sector and universe event impact

Status: agreed direction 2026-10-29. Branch `mirofish`. Nothing here changes the market-cycle code on `main`.

## Goal

Given an event (type, date), show how the market, each sector and each stock tended to move **relative to the Nifty** after similar past events, with a range, a hit rate, the number of past events behind it, and a plain-language reading. Then measure honestly whether that ranking beats simple baselines.

Principles
- Python computes, the LLM only translates and narrates. One LLM call per event, never per stock.
- Every number carries its sample size. Thin evidence is shown as thin.
- No buy, sell, target, stop or position-size wording anywhere. The "trade view" is a price-path scenario view.
- Validation protocol (below) is fixed before any result is looked at.

## Data facts (checked 2026-10-29)

| Source | Coverage | Note |
|---|---|---|
| Price archive `C:\Users\aarya\mirofish_data\history` | 502 stock files, mostly 2001 or 2018 to **2024-02-23** | 478 of them match the cycle universe (sector available) |
| Parent repo `data/panel_cache/prices` | 355 files incl. `_NSEI`, to 2026-10 | needed for events after Feb 2024; local, git-ignored |
| `data/universe_cycle/latest.csv` | 2,225 stocks, 11 sectors, phase, traded value | sector map and Market Cycle phase |

The loader must merge both price sources (archive for the past, panel cache for dates after the archive ends), de-duplicate by symbol and date, and report coverage per event. Survivorship: only stocks that still trade are present. State this in `limitations`.

## Output contract: `outputs.event_impact` in the run artifact (agent `event_impact`, id 21, layer 3)

```
{
  "agent_name": "event_impact", "agent_id": 21, "quality": "LOCAL|SYNTHETIC|MISSING",
  "warnings": [], "evidence": [], "limitations": [],
  "event_type": "RATE_DECISION", "as_of": "2026-10-09", "horizons": [1, 5, 21],
  "n_events_used": 5,
  "evidence_level": "NONE|THIN|SOME|STRONG",     // STRONG only if validation supports it
  "market":  {"21": {"median": 0.4, "p25": -1.2, "p75": 2.0, "n": 5, "hit_rate": 0.6}},   // Nifty, percent
  "sectors": [{"sector": "Financial Services", "n_stocks": 42, "evidence": "THIN",
               "rel": {"21": {"median": -1.1, "p25": -3.0, "p75": 0.8, "hit_rate": 0.6, "n_events": 5}}}],
  "stocks":  [{"symbol": "HDFCBANK", "name": "...", "sector": "...", "phase": "Expansion", "traded_value": 1.2e9,
               "n_events_stock": 4,
               "rel": {"21": {"median": -0.8, "p25": -2.5, "p75": 1.0, "hit_rate": 0.6, "n_events": 4,
                              "shrunk_to": "stock|sector|market"}}}],
  "paths": {"HDFCBANK": [{"event": "RBI hike 2022-05-04", "date": "2022-05-04", "path": [0.0, 0.1, ...]}]},
  "sector_paths": {"Financial Services": [ ... same shape, sector average ... ]},
  "validation_ref": "docs/impact_validation.json"
}
```
`rel` values are percent returns relative to the Nifty (stock return minus Nifty return) at that many sessions after the event close. `paths` hold cumulative relative return per session 0..max horizon for the 60 most liquid stocks only. Small-sample estimates are shrunk toward the sector, then the market (empirical-Bayes style, documented).

## Validation protocol (pre-registered, do not change after seeing results)

- Method: leave-one-event-out. For each catalogue event E of type T with enough stock history, predict every stock's and sector's relative return at 5 and 21 sessions using only other events, excluding events within 21 sessions of E (purge). Fallback order: same type, then all types, then market.
- Target: relative return = stock (or sector average) return minus Nifty return, over the horizon after the event close.
- Metrics: mean cross-sectional Spearman rank correlation of predicted vs realised (stocks, and sectors); sector direction hit rate; top-minus-bottom quintile spread of realised relative return.
- Baselines: stock 12-month momentum ranking, sector 12-month momentum ranking, and a no-skill shuffle (1,000 permutations).
- Unit of analysis is the event, not the stock (stocks move together). Confidence intervals by bootstrap over events.
- Headline: all event types pooled at 21 sessions. Per type and horizon results are reported in full, not selected.
- Decision rule: call the ranking "useful" only if the headline CI excludes zero and beats the best baseline on the same events. Otherwise report "no evidence of skill" and the UI shows the thin-evidence label everywhere.
- Report: `docs/impact_validation.json` (keys: generated_on, n_events, n_stocks, horizons, rows per metric and baseline with value and CI, verdict, notes) written by `scripts/impact_validation.py`, shown on the Scorecard tab.

## Workstreams (parallel, disjoint files)

| | Scope | Owns |
|---|---|---|
| W1 Impact engine | loader (merge price sources), per-stock/sector/market event study, shrinkage, agent `event_impact`, validation script and report | `src/mirofish/impact/*`, `contracts/impact.py`, `agents/layer3_intelligence/event_impact_agent.py`, `scripts/impact_validation.py`, `docs/impact_validation.json`, `docs/impact_engine.md`, `tests/unit/test_impact_*.py` |
| W2 Event catalogue | grow `config/events.yaml` from 40 to 100 to 150 web-verified events, add optional `direction`, `magnitude`, `tags`, `sectors`; prioritise types with fewer than 5 events | `config/events.yaml`, `contracts/shock.py`, `docs/event_catalogue.md`, catalogue tests |
| W3 Layered UI | Level 1 plain-language answer, Level 2 sector heatmap and stock table, stock price-path view, Level 3 existing analyst tabs, thin-evidence labelling | `app/*`, `tests/unit/test_dashboard_app.py`, `tests/fixtures/impact_fixture.json` |
| Lead | wire `event_impact` into `dag.yaml`, `agents.yaml`, `__init__` files; integration tests; review | shared config and init files |

Later (not in this round): free-text event to factor shocks (oil, USD/INR, rates, volatility), calibration of confidence as an observed hit rate, ablation of the LLM experts and of Market Cycle phase conditioning.

## Acceptance

- Offline tests pass; no test writes into `data/runs`; market-cycle CI tests unchanged.
- Validation report generated by the script, not typed by hand; UI states its verdict.
- The first screen is readable by a non-finance person in 5 seconds.
- No advice wording (a test scans all UI text and report output).
