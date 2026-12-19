# Verify this build

Run these in order. Each one should pass before you present.

```bash
make install-dev
```

### 1. Does it import and register all 18 agents?

```bash
mirofish agents
```
Expect: 18 rows, IDs 1–18, "11 deterministic · 7 LLM-backed".

### 2. Is the dependency graph valid?

```bash
mirofish graph
```
Expect: 8 waves, max parallelism 6. Wave 1 is the four Layer 1 agents;
`explanation` is alone in wave 8.

### 3. Do the tests pass?

```bash
make test
```
Covers indicators, DAG resolution, contracts, schema repair, calibration, and a
full 18-agent integration run.

### 4. Does the whole pipeline run?

```bash
make demo
```
Expect: all 18 agents `ok`, 0 LLM calls, an HTML report path printed. Open the
report — it should carry the orange "offline / synthetic" and "uncalibrated"
banners.

### 5. What is actually live?

```bash
mirofish doctor
```
Honest inventory of providers, LLM key, local archive, calibration status.

### 6. With your data and keys

```bash
cp .env.example .env        # add GEMINI_API_KEY, FMP_API_KEY, LOCAL_HISTORY_PATH
python scripts/load_history.py /path/to/your/20yr/archive
mirofish doctor             # confirm the archive indexed
mirofish run --report --save
mirofish backtest --start 2010-01-01 --end 2024-12-31
```

The backtest is the one that matters for a panel: it produces the reliability
curve, the overconfidence gap, and the Brier skill score, then fits the
calibration model that flips `is_calibrated` to `True`.

---

## Likely first-run friction

| Symptom | Cause | Fix |
|---|---|---|
| `no agent registered under 'X'` | agent module not imported | check `agents/<layer>/__init__.py` exports it |
| `config file not found` | running outside the repo root | run from the repo root, or set the working directory |
| Backtest: "requires the local history archive" | `LOCAL_HISTORY_PATH` unset or empty | point it at your archive, then `mirofish doctor` |
| All reasoning agents report SYNTHETIC | no `GEMINI_API_KEY` | expected; set the key or accept rule-based fallbacks |
| India VIX missing on a live run | NSE endpoint blocked or rate-limited | expected; see `docs/data_sources.md` |
| Demo is slow on first run | synthetic generation builds ~45k bars | one-off; subsequent runs hit the cache |

## Demo tips

- Warm the cache before presenting (`mirofish run` once on the venue network),
  or just use `make demo`, which needs no network at all.
- `mirofish agent market_regime` runs a single agent live in front of the panel
  and prints its full JSON output — good for "show me how one of these works".
- `mirofish graph --mermaid` output pastes straight into a slide.
