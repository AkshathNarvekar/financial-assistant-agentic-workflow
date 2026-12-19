# MiroFish runbook: what it is, how it works, how to run it locally

Research prototype for Indian equities. Not investment advice. Branch `mirofish`, folder `mirofish/`.

## 1. What the agent does
Input: an event (type, date, direction, symbols/sectors) plus a coverage (whole universe, Nifty 50, one sector, one stock) and an as-of date.
Output: how the market, sectors and stocks tended to move relative to the Nifty after similar past events (1, 5, 21 sessions), shown as plain words, a sector heatmap, a stock table and 'Scenario levels' (illustrative price levels from past events: median and 25th to 75th percentile band, never targets or stops). Every number carries its sample size and an evidence level (None, Thin, Some, Strong).

Honest result: the rule path was right 55.6% of the time vs 54.0% for 12-month momentum and 67.9% for always-up; the impact ranking shows no evidence of skill (forward-chained validation). The UI says so on every screen.

## 2. How it works (pipeline)
1. Context in (context/): macro, breadth, cycle, price_band, forensics envelopes from other agents; fallback chain http -> builtin -> fixture. Display only, never a signal.
2. Data (providers/): prices (archive + extension), macro, news, events, all cut off at the as-of date (providers/pit.py); future dates rejected.
3. Event study (impact/): 149 verified events (config/events.yaml) matched by type and direction; forward returns of every stock, sector and the Nifty; shrinkage of thin stocks toward sector then market; universe study computed once and cached.
4. Views (impact/views.py): build_scenario_view / build_scope_overview for the chosen coverage; Scenario levels with a cone that is never zero-width.
5. Optional LLM layer (agents/): regime, four expert personas, scenarios, consensus with disagreement; a contested swarm or confidence under 55% stands aside. Providers: gemini | openrouter | openai | auto; no key = offline rule-based fallbacks.
6. Governance: run manifest with hashes beside every artifact, forward ledger (not yet wired), wording scan, strict validation rule.
7. UI (app/mirofish_dashboard.py): coverage picker, presets, context chips, plain-words card, treemap and table, Scenario levels, compare, report download, scorecard, 'How it works'.

## 3. Key files
- docs/implementation_plan.md (plan and pre-registered validation), docs/contracts_v2.md, docs/scenario_levels.md, docs/context_api.md, docs/governance.md, docs/impact_engine.md, docs/llm_providers.md, docs/coverage_notes.md, docs/price_refresh_report.md, docs/PROMPT.md (status and remaining work).
- config/: events.yaml, coverage.yaml (Nifty 50), context.yaml, dag.yaml, agents.yaml, settings.yaml.

## 4. Run it locally (PowerShell)
Setup once (the venv already exists on this machine; do NOT run `python -m venv` over it):
```powershell
cd C:\Users\aarya\OneDrive\Desktop\InfinityPool\shankh-finagent\mirofish
C:\Users\aarya\venvs\mirofish\Scripts\pip.exe install -e ".[all]"
```
Keys and paths go in `mirofish/.env` (git-ignored, placeholders only here):
```
LOCAL_HISTORY_PATH=C:\Users\aarya\mirofish_data\history
LOCAL_HISTORY_EXT_PATH=C:\Users\aarya\mirofish_data\history_ext
FMP_API_KEY=
OPENROUTER_API_KEY=
MIROFISH_LLM_PROVIDER=auto
MIROFISH_LLM_MODEL=openai/gpt-4o-mini
```
Tests (offline, about 1 to 2 minutes):
```powershell
C:\Users\aarya\venvs\mirofish\Scripts\python.exe -m pytest -q
```
Dashboard:
```powershell
C:\Users\aarya\venvs\mirofish\Scripts\streamlit.exe run app/mirofish_dashboard.py
```
Offline demo run and an event run from code:
```powershell
C:\Users\aarya\venvs\mirofish\Scripts\python.exe -m mirofish.cli run --offline --report
```
Reproducible reports:
```powershell
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\impact_validation.py
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\backtest_scorecard.py
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\draw_workflow.py
```
Data refresh (needs network, keyless Yahoo; FMP fill needs the key and stops cleanly at the plan limit):
```powershell
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\refresh_prices.py
C:\Users\aarya\venvs\mirofish\Scripts\python.exe scripts\refresh_prices_fmp.py --dry-run
```
Stop any running streamlit before reinstalling packages (it locks the venv).

## 5. Rules
- Wording: no buy, sell, target, stop, trade view, exposure, position size. Use 'scenario levels', 'needs review'.
- Never hard-code or print keys; rotate any key that appeared in a file.
- Point in time: nothing after the as-of date; a missing input shows 'not connected', never a default.
- Commits: no AI attribution lines. Push the branch from your own terminal.

## 6. What remains
See docs/PROMPT.md section 'Remaining'.
