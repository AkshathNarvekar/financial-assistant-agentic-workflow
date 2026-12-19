# Data sources

An honest inventory. `mirofish doctor` prints the live version of this at runtime.

---

## Summary

| Source | Serves | Key | Reliability |
|---|---|---|---|
| Local 20yr archive | OHLCV | — | **highest**; primary source |
| FMP | OHLCV, fundamentals, earnings, FX | `FMP_API_KEY` | good for price; thin for Indian corporate actions |
| NSE | India VIX, indices, A/D, FII/DII | optional | **unofficial**; expect failures |
| RBI | repo rate, G-sec yields | — | static table + optional endpoint |
| MoSPI | CPI, GDP | — | optional endpoint; usually absent |
| RSS | news | — | good |
| Gemini | 7 reasoning agents | `GEMINI_API_KEY` | good |

---

## Local history — the primary source

`providers/local_history.py` is deliberately forgiving, because real archives
never arrive tidy. It handles:

- one file per symbol (`RELIANCE.csv`) or one combined file with a symbol column
- csv, tsv, parquet
- common column spellings: `Date` / `date` / `timestamp` / `trade_date`,
  `Close` / `close` / `Adj Close` / `adj_close`, and so on
- multiple date formats: ISO, `DD-MM-YYYY`, `DD/MM/YYYY`, `DD-Mon-YYYY`

Point `LOCAL_HISTORY_PATH` at it and run `mirofish doctor` to see what was
indexed, or `mirofish load-history <path>` to load it into DuckDB.

This provider is why the system works offline and why the backtest is
trustworthy — it never touches the network, so no revised data leaks into the
past.

---

## FMP

Real NSE coverage via the `.NS` suffix, but it is a **global-first vendor**:

| Endpoint | India coverage |
|---|---|
| Historical price | good |
| Earnings calendar | reasonable |
| Dividends | patchy |
| Splits | patchy |
| **Buybacks** | **effectively absent** |
| Fundamentals | reasonable for large caps |
| FX (USD/INR) | good |

Agent 2 handles this explicitly: when no buybacks are returned it emits
"absence of data, not absence of buybacks" rather than reporting zero activity.
Agent 15 is told the difference and lowers conviction accordingly.

**Recommendation:** pressure-test FMP against your actual ticker list before
relying on it for anything beyond OHLCV.

---

## NSE — no official API

NSE publishes no public API. `providers/nse.py` uses the website's internal JSON
routes, which require a session cookie primed from the homepage, are rate-limited,
and change without notice.

The provider therefore treats failure as normal: a circuit breaker opens after 5
consecutive failures, and every caller degrades cleanly. India VIX absent means
the feature vector records the gap; it does not mean volatility is zero.

**For production**, point `NSE_BASE_URL` at your own proxy or swap in a licensed
vendor. The rest of the system is unaffected because it depends only on this
class's method signatures:

- Kite Connect (Zerodha) — needs a broker account, good quality
- Trendlyne / Tijori — paid, good India coverage
- your own scraper behind a stable interface

---

## RBI and MoSPI

Both publish HTML, PDF and Excel — not JSON APIs.

**RBI** ships a curated, dated table of published policy repo rate decisions
inside `providers/rbi.py`. It is versioned in code and **must be updated after
each MPC meeting**. That is deliberately visible rather than hidden behind a
stale cache: a wrong repo rate should be obvious, not silent. A configured
endpoint is tried first and overrides the table when it responds.

**MoSPI** has no fallback table. If the configured endpoint is absent, CPI and
GDP are reported as missing, `feature_coverage` drops, and the Economist agent is
told to lower its conviction. Reporting "unknown" is correct; inventing a CPI
print is not.

---

## News

Four Indian market RSS feeds ship as defaults (Moneycontrol markets and economy,
Business Standard markets, Economic Times markets). Override with
`NEWS_RSS_FEEDS`.

Retrieval and judgement are deliberately separated: `news_rss.py` does dumb
keyword sector-tagging; Agent 4 does the scoring. Mixing the two is how you end
up unable to tell a data bug from a model bug.

---

## Gemini

Configured via `GEMINI_API_KEY`. Uses `google-generativeai` if installed,
otherwise falls back to the REST API over httpx — so there is no hard dependency
on the SDK.

Without a key, all seven reasoning agents use their rule-based fallbacks and the
pipeline still completes. Cost is capped per run by `llm.max_run_cost_usd`.

---

## Caching

Filesystem cache with per-category TTLs (`storage.cache_ttl_seconds`):

| Category | TTL |
|---|---|
| ohlcv | 1 hour |
| fundamentals | 24 hours |
| macro | 12 hours |
| news | 15 minutes |

Practical demo tip: warm the cache before presenting. The pipeline then becomes
immune to venue wifi and to NSE having a bad afternoon.

---

## Provenance grades

Every payload carries one, and it propagates through to the report:

| Grade | Meaning |
|---|---|
| `LIVE` | fetched from a real provider this run |
| `CACHED` | served from cache within TTL |
| `LOCAL` | from the 20-year archive |
| `SYNTHETIC` | generated for offline demo — **never valid for a real decision** |
| `MISSING` | unavailable |

`SYNTHETIC` anywhere in the decision path caps consensus confidence at 0.4,
triggers a banner on the report, and forces a mandatory caveat in the explanation.

---

## Point-in-time guarantees

A run with `as_of = D` is meant to see only what was knowable on D. What is and
is not enforced for Layer 1 (tests: `tests/unit/test_asof_leakage.py`):

**Guaranteed**

- **Macro series** (repo rate, CPI, GDP, USD/INR, G-sec, crude): every series is
  cut at `date <= as_of` before any headline value, rate cycle or trend is
  derived. The static repo-rate table is filtered the same way. CPI and GDP
  additionally respect a publication lag (45 and 90 days) so a print is not
  "known" on its period date.
- **OHLCV**: bars after `as_of` are dropped at the provider and again in the agent.
- **Corporate events**: only events dated `<= as_of` for a historical run;
  `is_upcoming` means `date > as_of`; reported figures on later-dated rows are
  blanked; dividends and splits are filtered by `as_of`.
- **EPS surprise**: `(actual - estimate) / |estimate|`, skipped when
  `|estimate| < 0.05`, each report capped at +/-100%, then averaged. The raw ratio
  divided by near-zero estimates and let one report dominate the mean.
- **Live-snapshot-only sources** (RSS news, NSE India VIX, indices, advance/decline,
  FII/DII, announcements, constituents): refused when `as_of` is more than
  `run.pit_live_window_days` (default 3) days before today. The agent reports
  `MISSING` with a warning; live data is never stamped on a past date.

**Not guaranteed**

- Inside the 3-day window a live snapshot is today's value, not the value on `as_of`.
- Vendor estimates (`epsEstimated`) and fundamentals are the vendor's current
  figures; later revisions or restatements may be present. Fundamentals/ownership
  are only lag-filtered when the caller passes `as_of`.
- The local archive may hold dividend/split-adjusted closes, which back-adjust past
  price levels using later corporate actions (returns are largely unaffected).
- The equal-weight composite benchmark and `NSE` index constituents use current
  members (survivorship bias).
- The repo-rate table is hand-maintained; for dates after its newest entry it is
  stale and the macro agent warns. Macro lags are fixed estimates, not release
  calendars.
- Layer 2+ agents that call providers directly (e.g. market breadth's NSE
  advance/decline overlay, the discovery screener) are outside this guarantee
  unless they pass `as_of`.
- LLM scoring cannot be made point-in-time: a model may know later events.
