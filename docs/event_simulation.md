# Event simulation

MiroFish can be run on an event ("RBI surprise hike next week", "Budget day")
instead of only a date. The event conditions two things: which past events are
used as comparisons, and the scenario narratives. Magnitudes are never invented.

## How it works

1. **Input.** An `EventShock` (title, description, `event_type`, `event_date`,
   optional symbols, sectors, tags, direction, severity). UI entry point:

   ```python
   from mirofish.core.orchestrator import simulate_event
   ctx = simulate_event(event, as_of=None, offline=None, only=None, config=None)
   ```
   `event` is an `EventShock` or an equivalent dict. The event is available to
   every agent as `ctx.event`; `Orchestrator.run(..., event=...)` does the same.

2. **Event study (`event_analogue`, deterministic).** From `config/events.yaml`
   it takes the catalogue events with the same `event_type`, and measures the
   benchmark (`^NSEI`) forward return at 1, 5, 21 and 63 sessions after each.
   Reported per horizon: n, median, p25, p75, next to the same statistics for
   all days (the baseline) and the list of matched events with their returns.
   - T0 is the last close before `event_date` (events marked `after_close` use
     the close on or before the date).
   - Point-in-time: an analogue counts only if its 63-session window is complete
     at `as_of`. The shock itself is excluded. No later price is read.
   - Direction: if the shock has a `direction` other than NONE, analogues are
     narrowed to catalogue events of the same type and direction when at least 3
     exist (`n_same_direction` records the count). Otherwise all events of the type
     are used and the warning `direction not matched: N same-direction events` is
     added.
   - `OTHER`: the mixed OTHER bucket is never used as is. Analogues are OTHER events
     sharing at least one tag with the shock (or, if it has no tags, at least one
     sector), and only if there are at least 3; otherwise no analogues, `LOW_SAMPLE`
     and a warning.
   - Fewer than 3 analogues: `LOW_SAMPLE` in warnings and evidence.
   - No event supplied: no analogues, warning `no event supplied`, baseline only.

3. **Scenarios (`mirofish_scenario`).** The LLM returns probabilities, narrative,
   triggers and, for each branch, a band position (LOWER / CENTRAL / UPPER). The
   schema has no magnitude field. Python sets `expected_move_pct` from the band
   and clips it into it:
   - analogue p25 / median / p75 when there are at least 3 analogues;
   - otherwise the all-days median plus or minus one horizon standard deviation;
   - otherwise a band from realised volatility in the feature vector.
   The offline fallback uses the same bands instead of the old sigma formula.

## Limits

- **Small samples.** The catalogue has 149 events. Some types still have few
  entries once realised events and direction are accounted for (a type with fewer
  than 3 matching analogues is `LOW_SAMPLE`). Quantiles of a handful of points are
  descriptive, not a forecast.
- **Overlapping windows.** Baseline windows overlap, so its n is not the number
  of independent observations. Clustered events (March 2020) share returns.
- **Confounding.** Events coincide with other news (demonetisation and the US
  election result, the 2020 budget and early COVID). Returns are not causal.
- **Hand-picked catalogue.** 149 events people remember, each date checked
  against its `source_url`; unverifiable entries were left out. It is not a
  census and skews toward large, memorable shocks.
- **Benchmark only (this agent).** Nothing is estimated for single stocks or
  sectors here, and the benchmark itself has survivorship and composition drift. If the archive
  has no `^NSEI` series the agent uses a synthetic series offline (quality
  SYNTHETIC, numbers meaningless) and refuses to fabricate one on a live run.
- **Timing conventions.** Intraday vs after-close reaction is a per-event flag
  and sometimes a judgement; a one-session error is possible.
- An unknown event type (`OTHER`) has analogues only through tag or sector overlap
  (see above); the 9 OTHER catalogue entries are a mixed bucket, not comparable events.
- **Stocks and sectors.** Per-stock and per-sector impact is the separate
  `event_impact` agent (docs/impact_engine.md).
