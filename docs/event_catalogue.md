# Event catalogue

`config/events.yaml` is the list of dated, Indian-market-relevant events that the
event study (`event_analogue`) and the impact engine (`event_impact`) match
against. This page describes what is in it, how entries were checked, and where
it falls short. Schema: `CatalogueEvent` in `src/mirofish/contracts/shock.py`.

## Contents (checked 2026-10-29)

149 events, 2008-09-15 to 2026-10-28 (originally 40).

| Type | Before | After |
|---|---:|---:|
| REGULATORY | 3 | 25 |
| RATE_DECISION | 5 | 23 |
| GLOBAL_SHOCK | 9 | 21 |
| GEOPOLITICAL | 5 | 16 |
| CORPORATE_GOVERNANCE | 5 | 16 |
| BUDGET | 6 | 15 |
| ELECTION | 4 | 12 |
| OTHER | 0 | 9 |
| EARNINGS_SHOCK | 1 | 7 |
| SHORT_SELLER_REPORT | 2 | 5 |
| **Total** | **40** | **149** |

Coverage added: RBI repo decisions 2019 to October 2026 (hikes, cuts, holds, the
2025 easing, the October 2026 hike) and four US Fed decisions; state, exit-poll and
US election days; terror and border events, the 2025 India-Pakistan episode, the
Israel-Iran rounds and the 2026 Iran war; US tariff actions on India (autos,
reciprocal, 25% and 50%, H-1B fee, branded-drug tariff, the February 2026 trade
deal); sector rules (export bans on wheat and rice, steel export duty, windfall
tax, risk weights on unsecured loans, RBI curbs on Paytm, Kotak and Bajaj
Finance, F&O rules, GST 2025, online gaming ban, telecom AGR and relief,
RERA, USFDA import alert); NBFC and bank stress; short-seller reports; earnings
and guidance shocks; and large listings and index changes.

`OTHER` now holds nine market-structure and company-specific entries (IPO
listings, the HDFC merger, a telecom tariff hike, an index-inclusion
announcement, the 2026 AI-driven IT sell-off, the IndiGo disruption). It used to
be empty, so an `OTHER` event used to return no analogues by design; it now
returns these nine mixed cases and is still best treated as low evidence.

## Fields

Required: `id`, `title`, `event_type` (the existing `ShockType` enum),
`event_date`, `source_url`, `verified_on`. Defaults: `origin: IN`,
`after_close: false`. Optional descriptors, all unset by default so older
entries stay valid and each filled only where a source shows it:

| Field | Values | Used for |
|---|---|---|
| `direction` | `UP`, `DOWN`, `HOLD`, `NONE` | way a policy rate moved; filled for every `RATE_DECISION` |
| `surprise` | `EXPECTED`, `SURPRISE`, `UNKNOWN` | versus market expectation; `UNKNOWN` when no poll or comparable statement was found |
| `magnitude` | free text, e.g. `50 bp`, `25% tariff` | size of the move |
| `tags` | short lowercase strings | grouping, e.g. `rbi`, `tariff`, `nbfc` |
| `sectors` | the 11 project sectors | sectors the event mainly hit (Industrials, Basic Materials, Consumer Cyclical, Financial Services, Technology, Healthcare, Consumer Defensive, Real Estate, Communication Services, Energy, Utilities) |

`sectors` is a judgement from the cited coverage, not a measurement. It is set on
89 entries and left empty for broad market events.

## Verification approach

- Each candidate was searched for on the web and kept only if a news or official
  source returned the same event with a matching date. The sources are
  Business Standard, Business Today, Reuters (via syndication), The Week, PTI
  and IANS copy, Outlook, Deccan Chronicle, Upstox and similar, plus the
  Wikipedia list of Union Budget dates (for budget dates only) and the Wikipedia
  articles on the 2026 Iran war and Indian market crashes. Primary pages
  (RBI, SEBI, ECI, PIB, NSE) were rarely reachable, so the dates rest on press
  reports of those announcements.
- Where a search contradicted the intended date, the entry was corrected or
  dropped. Examples: the Viceroy report on Vedanta is July 2025, not June 2023;
  the 713-point Sensex fall before the December 2018 results was 10 December,
  not counting day; the US pharma tariff post was 25 September 2025.
- Event timing follows the existing convention: `after_close: true` only when
  the news clearly reached Indian investors after the NSE close, so the first
  affected session is the next one. For weekend news the flag is left false
  because the last session before the date is the baseline either way. When only
  the reaction day was documented (for example Asian Paints, Infosys April 2026,
  IndusInd), the entry is dated to that day, which costs at most one pre-event
  session.
- `verified_on` is the day the check was done, 2026-10-29. No entry is dated
  after the latest passed event (28 October 2026).
- Not added because a date or fact could not be confirmed to a reliable source:
  the 2026 re-imposition of fuel windfall duties (sources disagree on the first
  date) and the Maggi ban of June 2015 (date seen only on weak pages). Events
  judged not market-relevant (Hindenburg's closure, the farm-law repeal) were
  left out.

## Tests

`tests/unit/test_event_analogue.py` (class `TestCatalogue`) checks that every
entry has an http(s) `source_url`, a valid `ShockType`, a date that is not in
the future and not after `verified_on`, a unique id and a unique (date, title)
pair; that the optional fields are valid where given and rejected when not;
that every `RATE_DECISION` has a `direction`; and that each type except `OTHER`
has at least five entries.

## Limits

- **Hand-picked, memory-biased.** Events were chosen from what is well known and
  well reported, so the list skews to large shocks, to recent years (2022 to
  2026 is dense) and to events with a clean press trail. It is not a census and
  quiet but relevant events are missing.
- **Small samples per type.** `EARNINGS_SHOCK` (7), `SHORT_SELLER_REPORT` (5) and
  `OTHER` (9) remain thin and mix very different cases. Splits by sector or
  direction (for example RBI hikes only) leave 3 to 8 events.
- **Confounding and clustering.** Many events share a window (March 2020, the
  2022 hikes, the 2025 tariff sequence, the 2026 Iran war); returns after them
  are not independent and not causal.
- **Surprise is sparse.** `SURPRISE` or `EXPECTED` is set only where a source
  said so (11 of 23 rate decisions: 6 `SURPRISE`, 5 `EXPECTED`). `UNKNOWN` does not mean in line.
- **Dates rest on press reports.** A one-session error in `after_close` is
  possible where reports disagree on the hour. Some entries cite Wikipedia or
  syndicated copies rather than the issuing body.
- **Survivorship in the stock universe**, not the catalogue: the impact engine
  can only measure stocks that still trade.
