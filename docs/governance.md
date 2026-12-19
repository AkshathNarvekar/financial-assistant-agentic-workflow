# Governance: what each control guarantees

Four controls, each small and mechanical. None of them makes the analysis correct; they make it
checkable.

| Control | Where |
|---|---|
| Run manifest | `core/manifest.py`, `governance/replay.py`, written by the orchestrator |
| Forward ledger | `governance/forward_ledger.py`, `data/ledger/forward_ledger.jsonl` (git-ignored) |
| Point-in-time guard | `providers/pit.py`, `core/context.py`, `core/orchestrator.py` |
| Wording scan | `tests/helpers/wording.py`, `tests/unit/test_wording_scan.py` |

## Run manifest

Every persisted run writes `<run_id>.manifest.json` next to its JSON artifact, and the artifact
summary carries `manifest: {file, manifest_hash}`. It records: run id, `as_of`, offline flag,
scope key and event if any, git commit, branch and dirty flag, sha256 of `config/events.yaml`,
`dag.yaml`, `agents.yaml`, `settings.yaml`, `docs/impact_validation.json` and
`docs/backtest_scorecard.json`, a digest of the local price sources (sorted file names, sizes and
modification times; no file is opened), Python and key library versions, random seeds, and for
each agent a sha256 of its canonical output JSON (`produced_at` removed, the run id replaced by a
placeholder). `manifest_hash` is the sha256 of the rest of the file.

Guarantees
- Edits to the manifest after writing are detectable (`verify_manifest`).
- Two offline runs of the same inputs give equal agent output hashes
  (`governance.replay.compare_hashes`, tested), so a change in output can be traced to a change in
  code, config or data.
- You can see which config and validation files a run used.

Does not guarantee
- That the run was correct, only that it can be compared and reproduced.
- Reproducibility of LLM-backed runs (the model is not deterministic).
- That price data is unchanged: the price digest uses names, sizes and times, so a same-size,
  same-time edit would not show. It is a cheap tripwire, not a content hash.
- Tamper-proofing: someone who rewrites a manifest can recompute its hash. Keep the top hash
  elsewhere (it is also in the artifact summary) if that matters.
- The manifest of a run in a dirty git tree names the commit but not the uncommitted changes.

## Forward ledger

Append-only JSON lines. An `issue` entry freezes one range (p25, median, p75) for one subject
(Nifty, a sector, a stock) and one horizon at issue time, with run id, `as_of`, event, scope key,
evidence level and `issued_at`. After the horizon has passed, `resolve` appends a `resolution`
with the realised return and whether it fell in the p25 to p75 range. Each line holds `prev_hash`
and `entry_hash`; `verify_chain` fails if any earlier line is edited, removed or re-ordered, and
nothing is appended onto a broken chain. `ledger_summary()` returns issued, resolved and
unresolved counts and, once resolutions exist, the share of outcomes inside the range (about
0.5 if the range is well calibrated). Only runs dated today whose horizon is still open are
accepted, so past replays cannot be recorded as forecasts.

Guarantees: ranges cannot be quietly changed after the outcome is known, and the hit rate
is computed on what was actually issued, including the misses.

Does not guarantee
- Tamper-proofing: someone who rewrites the whole file recomputes every hash. Pin the latest
  `entry_hash` somewhere else to close that.
- That the ranges are good: it records them, it does not validate the method.
- Exact resolution dates: the earliest date is computed on weekdays without exchange holidays,
  and the realised return is supplied by the caller from real prices.
- Anything until it is wired into runs and enough entries resolve; a handful of outcomes says
  little.

## Point-in-time guard

A run cannot be dated after today: `RunContext` and `Orchestrator.run` raise `ValueError`
(`FutureAsOfError`) for a future `as_of`, and `is_live_as_of` is false for future dates, so a
live snapshot is never stamped on a date that has not happened. Offline demos dated today remain
valid. This sits on top of the existing rules: bars, articles and series are cut at `as_of`, and
live-only sources are refused for older dates.

Does not guarantee that every provider and agent filters correctly (the leakage tests cover the
known ones), that vendor data was not revised after the fact, or that sector labels and
universe membership are those of the past (they come from the latest snapshot; see
`docs/impact_engine.md`).

## Wording scan

`FORBIDDEN` in `tests/helpers/wording.py` lists case-insensitive patterns for buy, sell, target
price, price target, stop loss, trade view, position size, exposure %, "we predict", "will rise",
"will fall" and "recommend". The test scans the string literals of `app/*.py`, the report
template, the decision and explanation prompts and `docs/ui_flow.md`; lines that forbid or
disclaim the words ("never give buy or sell...") and regexes that strip them are allowed. Other
tests can call `scan_text(rendered_text)` on live UI output.

Does not guarantee that no advice-like meaning is conveyed in other words, that LLM output is
clean (code strips known phrases, and that is separate), or compliance with any regulation. See
`docs/compliance.md`.
