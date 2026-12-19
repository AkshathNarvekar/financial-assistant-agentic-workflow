# MiroFish: context for a new session

State as of 18 Nov 2026. Forward ledger live (docs/forward_ledger.md): daily routine after the close = refresh prices, rebuild pack, `python scripts/forward_ledger.py stamp`, then `report`, then commit data/ledger/. First stamp 17 Nov; first 1-day results 18 Nov. B1 fair baselines done (docs/baselines_results.md: fan ties GARCH/HAR/India VIX since 2023). Phase A of the audit roadmap is done (holiday calendar, per-subject seeds, event floor, wording, pack rebuilt to 17 Nov). Pair with `docs/PROMPT.md` (rules and next steps) and `docs/RUNBOOK.md` (how to run).

## Paths
- Repo `C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent`, branch `mirofish`, folder `mirofish\`. Python: `C:\Users\aarya\venvs\mirofish\Scripts\python.exe`.
- Run the app (PowerShell): `cd mirofish; C:\Users\aarya\venvs\mirofish\Scripts\python.exe -m streamlit run app\mirofish_dashboard.py --server.port 8750`. Run from the `mirofish` folder.
- Keys are only in git-ignored `mirofish\.env` (FMP, OpenRouter, Gemini; `MIROFISH_LLM_PROVIDER=gemini`). Never read or print it.

## Product structure (app/)
- `mirofish_dashboard.py`: entry. Navigation `st.segmented_control` key `main_view` with Today, Explore, Events, Trust, Analyst workbench. With no pack there is only the workbench. The workbench's own honesty strip is drawn only there.
- `mf_forecast_home.py`: **Today** (market now, next-week range, "Coming up": Indian releases always, US only weight >= 2) and **Events** (India-first calendar, filter All/India/US, event detail: why it matters for India, size of reaction, past releases, sector gaps vs Nifty, closest past days, buttons to Explore/Trust/workbench; mode "Past events" = replay).
- `mf_forecast_pages.py`: Explore (`render_forecast`), replay, Trust (`render_accuracy`: calibration, overnight-cue note, sector warning, no-event-skill box, "Which events came with bigger Nifty moves" table, replay hit rates).
- `mf_forecast_view.py`: pack loading (cache_resource), `fan_chart` (zoom strip, percent mode, Nifty compare, event labels), chart options popover, controls, state keep/restore (`KEEP_KEYS`), `VIEW_*` constants (`VIEW_REPLAY` is legacy, now a mode of Events).
- `mf_forecast_text.py`: all wording and number formatting; validation numbers are read from the pack, never typed.
- Theme `.streamlit/config.toml`: light, one blue accent.

## Forecast engine (src/mirofish/forecast/)
- `simulate.py`: filtered historical simulation (decaying EWMA vol, resampled standardized shocks, event-day vol multipliers, half historical drift); stocks and sectors = beta x market + residual. `engine.py`: `ForecastEngine.from_disk()`. `overnight.py`: US previous-session cue for day 1. `events.py`: event multipliers, scheduled-only point-in-time rule. `calibration.py`, `validation.py`: walk-forward tests. `panel.py`: price series. `families_meta.py` + `config/event_families.yaml`: family labels, groups (India first), why-it-matters lines.
- `reactions.py` (new): `regime_row`, `past_reactions`, `sector_reactions` (relative to each sector's own usual gap), `neighbor_table`, `context_tables`, `india_first_order`.
- `pack.py`: `build_pack`, `save_pack`, `load_pack`, `PACK_TABLES` now includes regime, event_effects, reactions, sector_reactions, neighbors. Context tables are optional (wrapped in try/except).
- Events: `events/situations.py` (weights `_WEIGHTS`, `family_weight`, similarity search), `events/effects.py` (`family_effects`: size of the Nifty's move on reacting sessions vs normal, bootstrap interval), `events/families.py`.

## Data
- `data/forecast/` pack (17 files, 7.5 MB), built 17 Nov 2026 to the close of 12 Nov 2026; 257 subjects, 63-session horizon, 14 replay events. `data/events/` events, situations, global_markets (S&P 500, VIX, India VIX). Pack is stale versus "today"; refresh prices first (`scripts/refresh_global.py`, price refresh scripts), then `scripts/build_forecast_pack.py`.
- Scripts: `build_events_dataset.py`, `build_situations.py`, `calibrate_forecast.py`, `validate_forecast.py`, `sweep_forecast.py`, `refresh_global.py`.

## Tests
- `tests/unit/test_forecast_view.py` (32 tests, AppTest, synthetic world), `test_forecast_pack.py`, `test_forecast.py`, `test_forecast_engine.py`, `test_forecast_validation.py`, `test_event_effects.py`, `test_event_situations.py`, `test_families_meta.py`, `test_dashboard_app.py` (sets `main_view` to "Analyst workbench"). A wording test scans for forbidden words. Whole suite is slow; use long timeouts.
- Last status: view tests pass (32); the rest of the suite exited 0 before the last small edits to Today.

## Decisions made this session
- India-first: event families grouped India policy / India data / India political / US spillover / global shock; weights evidence-based.
- Sections renamed and flow simplified (Today, Explore, Events, Trust); replay moved into Events; old analysis kept as the "Analyst workbench".
- Overnight US cue adopted for day 1 only (passed the pre-registered test). VIX and regime cues rejected.
- No claim to have "cranked up accuracy": fitting to one replay (30 Oct 2026, Nifty +10-12% in nine sessions) is not honest; that move was India-specific news not visible in VIX or the US session.
- The "37%" event-day claim corrected to about 14%.
- Docs deprioritized by the user.

## Known issues and gaps
- The browser pane did not draw during the last check; the running Streamlit server also caches old modules, so start a fresh port. Phone layout of Today and Events unchecked.
- Pack is to 12 Nov; "Coming up" starts there until refreshed.
- Scenario narrative not built; workbench is not fed by the selected event.
- Minor US families (jobless 4w, housing) have no why-it-matters text.
- Several docs still use the old section names.
- Nothing from this work is committed (many untracked files under `mirofish/`, plus `data/forecast`).
