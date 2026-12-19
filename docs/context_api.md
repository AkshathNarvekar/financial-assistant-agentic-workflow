# Context API: how other agents feed MiroFish

MiroFish takes **context** (macro, breadth, cycle, price band, forensics) from other agents instead of re-implementing them. Each slice is one JSON `Envelope` (see `docs/contracts_v2.md`, code in `src/mirofish/contracts/context_in.py`). Until an agent is a service, MiroFish computes what it can locally or shows a clearly labelled sample.

**Descriptive only.** Context is shown as chips next to the scenario levels and quoted in the narration. It never becomes a signal, never changes a computed number, never feeds a ranking, and never says buy, sell, target, stop-loss or trade view. Put no advice wording in `summary`, `tags`, `warnings`, `limitations` or `payload` text; the tests scan for it.

## The HTTP contract (what your agent implements)

Plain HTTP and JSON. No MCP, no fastmcp, no streaming.

### `POST {base_url}/context`

Request body:

```json
{"schema_version": "1.0", "slice": "cycle", "scope_key": "sector:Financial Services", "as_of": "2026-10-09"}
```

| field | meaning |
|---|---|
| `schema_version` | contract version the caller speaks. Currently `"1.0"`. |
| `slice` | `macro`, `breadth`, `cycle`, `price_band` or `forensics`. Serve only the slices you own. |
| `scope_key` | `universe`, `nifty50`, `sector:<Sector name>` or `stock:<SYMBOL>` (upper case, no `.NS`). Names as in `contracts.scope.Scope.key()`. |
| `as_of` | the run date, ISO `YYYY-MM-DD`. Answer as you would have known it on that date. |

Response, status **200**, body is one `Envelope` as JSON (the same model as `Envelope.model_dump(mode="json")`):

```json
{
  "schema_version": "1.0",
  "slice": "cycle",
  "status": "CONNECTED",
  "source": {"kind": "http", "name": "market_cycle_service", "version": "0.3"},
  "quality": "LIVE",
  "as_of": "2026-10-09",
  "fetched_at": "2026-10-09T10:00:00Z",
  "summary": "One plain sentence, one line, at most 300 characters.",
  "tags": ["expansion"],
  "scores": {"share_change_building": 0.12},
  "payload": {"phase_counts": {"Expansion": 26}},
  "warnings": [],
  "limitations": ["Descriptive trend state; did not predict returns in testing."],
  "max_age_days": 5
}
```

Rules the client enforces (a reply that breaks one is discarded and the next adapter in the chain is used):

- `schema_version` must equal `"1.0"`. Any other value, or none, is rejected. A changed shape is a new version, never a quiet edit.
- The body must validate as an `Envelope`. Extra fields are forbidden. `scores` hold finite numbers only; `payload` holds JSON-native values only (no dates, NaN, objects).
- `slice` must be the slice asked for.
- **Point in time.** `as_of` is required and must be on or before the request's `as_of` (a later date is look-ahead and is rejected). If you set `max_age_days`, an `as_of` older than that many days before the request is rejected. A `CONNECTED` envelope with quality `SYNTHETIC` is rejected.
- `status` is `CONNECTED` for real data. Use `SAMPLE` (quality `SYNTHETIC`) for canned data; it is shown as sample and never counted as connected. A real envelope needs `source`, `quality` (not `MISSING`) and a non-empty `summary`.
- **Nothing to say?** Answer 200 with `status: "NOT_CONNECTED"`, `quality: "MISSING"`, no `scores`, no `payload`, no `as_of`, and the reason in `warnings`. Never fill in a default or a zero. (A non-200 status works too; the effect is the same.)
- Honest `warnings` (data quirks seen this run) and `limitations` (what the reading cannot tell you) are expected on every envelope.

### Errors

| status | when |
|---|---|
| 200 | an envelope (including a NOT_CONNECTED one) |
| 400 | unsupported `schema_version` |
| 422 | unknown `slice`, bad `scope_key`, bad `as_of` |
| 5xx | your side failed |

Anything but 200 is treated as "not available": MiroFish records `"<base_url>: HTTP <code>"` as a warning and falls through. Timeouts (default 3 s), refused connections, non-JSON bodies and invalid envelopes are handled the same way. Nothing a service does can stop a run.

### `GET {base_url}/health`

Returns `{"status": "ok", "schema_version": "1.0", "slices": [...]}`. For humans and uptime checks; MiroFish does not call it.

## The fallback chain

Configured per slice in `config/context.yaml`. Default order, `http` off until switched on:

| slice | chain | max age (days) |
|---|---|---|
| macro | http, builtin, fixture | 45 |
| breadth | http, builtin, fixture | 3 |
| cycle | http, builtin, fixture | 5 |
| price_band | http, fixture | 3 |
| forensics | http, fixture | 30 |

For each slice `build_context_bundle(scope, as_of)` walks the chain and takes the first **real** envelope that passes the point-in-time checks (has `as_of`, not after the run date, not older than the slice's max age, not synthetic). Then:

- A rejected or failed adapter leaves a warning (`"http: ..."`, `"builtin: ..."`) on the envelope that is finally used, in chain order. This is how the UI can say why a sample is shown.
- `SAMPLE` data from the fixture adapter (or from a service that sends `status: "SAMPLE"`) never pre-empts a later real adapter. It is used only when nothing real is found.
- If nothing usable is left, the slice is `None` in the bundle (chip `NOT_CONNECTED`, quality `MISSING`). It is never defaulted.
- `status` is `CONNECTED` only for http or builtin data. A fixture, or any envelope that claims `CONNECTED` while synthetic, is shown as `SAMPLE`.
- Stale real data is dropped by default. `stale_policy: warn` on a slice keeps it with a warning instead.
- The builder never raises because of an adapter. A malformed `config/context.yaml` does raise `ValueError`.

Switch a service on:

```yaml
http:
  enabled: true
  base_url: "http://127.0.0.1:8765"
slices:
  cycle: { chain: [http, builtin, fixture], max_age_days: 5, http: { base_url: "http://127.0.0.1:9000" } }
```

Try the path without a teammate's agent: `python scripts/stub_context_server.py --port 8765` serves the sample envelopes (always `SAMPLE`).

## What each slice's payload should contain

`summary` and `scores` are what the chips and narration use. `payload` is producer-specific; these are the keys MiroFish's own builtin adapters fill, so other agents can match them. All of it is descriptive.

| slice | `scores` (floats) | `payload` keys | notes |
|---|---|---|---|
| `cycle` | `share_accumulation`, `share_expansion`, `share_distribution`, `share_contraction`, `share_change_building`; for one stock `consistency_score` | `scope_key`, `snapshot_date`, `universe_size`, `phase_counts` (`{"Expansion": 26, ...}`), `n_stocks`, `stocks_with_change_pending`, `index_phase`, `index_pending_phase`, `index_pending_progress` (`"9/15"`); stock scope: `symbol`, `phase`, `sector`, `pending_phase`, `pending_progress` (`"6/14"`); Nifty 50 scope: `members_found`, `members_total`; sector scope: `sector` | Phase is a trend and momentum state, not a forecast. State that in `limitations`. |
| `breadth` | `share_above_200dma` (0 to 1), `advance_decline_ratio` (omit when there are no decliners), `share_advancing` | `scope_key`, `basis` (what the stocks are), `last_session`, `n_stocks`, `n_above_200dma`, `advances`, `declines`, `unchanged` | A single stock has no breadth; give its sector's or the market's and say so in `warnings`. |
| `macro` | `policy_rate_pct`, `cpi_yoy_pct`, `gdp_yoy_pct`, `usdinr`, `gsec_10y_pct`, `brent_usd` (any subset) | `scope_key`, `decision_date`, `rate_cycle` (`TIGHTENING`, `EASING`, `ON_HOLD`), `inflation_regime` | Each figure must be the value knowable on `as_of`. Leave out what you do not have; do not guess. |
| `price_band` | `low_pct`, `high_pct` (range for the horizon, percent vs today's close) | `horizon_days`, `method`, `last_close` | The normal-day band, not a forecast and not a level to act on. |
| `forensics` | `flagged_share` (0 to 1) | `flagged_symbols` (list of symbols), `n_checked`, `checks` (names of the screens run) | A flag is a question about the accounts, not a verdict. Give the screen's false-alarm rate in `limitations`. |

Scope handling: for `universe` and `nifty50` describe the group, for `sector:<name>` the sector, for `stock:<SYMBOL>` the stock (or say what you substituted). If the scope is outside what you cover, return `NOT_CONNECTED` with the reason.

## What works locally today (builtin)

- **cycle**: the Market Cycle snapshot (`data/universe_cycle/latest.csv`, `index_state.json`), sliced to the scope. `NOT_CONNECTED` when the snapshot is newer than the run date.
- **breadth**: share above the 200-day average and advance/decline from the merged price panel, for the scope at the run date. `NOT_CONNECTED` when the panel cannot supply it.
- **macro**: only the RBI repo rate from a hand-kept table that ends at 2023-02-08. Beyond about four months after that date it returns `NOT_CONNECTED` rather than a stale number.
- **price_band**, **forensics**: `NOT_CONNECTED` (the other agents own these).

## Versioning

`schema_version` is `"1.0"` in the request and in every envelope. A breaking change to the envelope shape raises it, and both sides must agree; a mismatch is rejected, never coerced. Adding a new `payload` key is not a schema change.
