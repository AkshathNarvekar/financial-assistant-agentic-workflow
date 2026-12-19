# Compliance and intended use

## What MiroFish is

A research and engineering system that collects market data, computes analytics,
and produces a documented, auditable market view with an explicit statement of
how much that view should be trusted.

## What it is not

- Not investment advice
- Not a forecast that has been shown to beat a naive baseline
- Not a recommendation to buy or sell any security
- Not registered with SEBI in any capacity
- Not a substitute for a licensed adviser

The disclaimer in `config/settings.yaml` is rendered on every report and attached
to every `ExplanationOutput`. `compliance.require_disclaimer` should stay `true`.

---

## The SEBI question

This matters and is worth stating clearly.

Under the **SEBI (Investment Advisers) Regulations, 2013**, providing investment
advice to others for consideration generally requires registration. "Investment
advice" is defined broadly and includes advice on buying, selling or otherwise
dealing in securities, and on investment portfolios.

There is a meaningful distinction between:

| Use | Position |
|---|---|
| Running this on your own capital | personal research; generally outside the IA regime |
| Sharing output with others, free or paid | approaches the definition of investment advice |
| Charging for it, or hosting it as a service | very likely requires registration |
| Publishing recommendations publicly | may also engage the Research Analyst regulations |

Output such as *"favour Banking and Capital Goods, reduce IT"* is precisely the
kind of statement that reads as advice when shown to a third party — regardless of
how many disclaimers surround it. MiroFish therefore no longer emits that kind of
statement: Layer 5 produces no exposure percentages, position-sizing multipliers,
OVERWEIGHT/UNDERWEIGHT labels or action lists. It states a market stance, sector
leans (STRONGER / NEUTRAL / WEAKER relative to the market) and watch items, which
are things to monitor rather than things to do. Descriptive wording lowers the
risk; it does not remove it, so the advice above still applies.

**If you intend to share, publish, or commercialise this, take qualified legal
advice first.** The author of this document is not a lawyer and this is not legal
advice.

---

## Design choices that support responsible use

These are engineering decisions, not just paperwork:

1. **Uncalibrated confidence is labelled as such** in the report, the explanation,
   and the decision output. The system cannot present a self-assessment as a
   probability.
2. **The system can decline to state a view.** Below `min_confidence_to_act`
   (55%), Agent 17 returns `acted=False` with a stated reason.
3. **Synthetic data is impossible to mistake for real.** Offline runs are stamped
   `SYNTHETIC`, capped at 0.4 confidence, banner-flagged on the report, and given
   a mandatory caveat.
4. **Every claim is traceable** to the agent that produced it, with a provenance
   grade and an as-of date.
5. **Failures are disclosed, not hidden.** Failed agents, skipped agents, missing
   data, and budget exhaustion all appear as mandatory caveats.
6. **Descriptive language is enforced in code.** The Layer 5 prompts forbid
   buy/sell/size/exposure instructions, code strips any such wording from the LLM
   output and logs a warning, and the explanation always carries a code-appended
   disclaimer: not advice, and not shown to beat a plain 12-month momentum
   baseline.
7. **Every directional claim is held to a naive baseline.** `mirofish backtest`
   compares the rule-based path with trailing 12-month momentum and the always-up
   base rate, gives a block-bootstrap interval for the accuracy gap, and prints a
   verdict. Current result: it beats neither (see README).
8. **No execution.** MiroFish has no broker integration and places no orders. It
   produces analysis; a human decides.

---

## Data licensing

Check the terms of every source you enable:

- **FMP** — commercial terms depend on your plan; redistribution is generally
  restricted.
- **NSE** — the website's internal endpoints are not a licensed API. Scraping may
  breach terms of use. For anything beyond personal research, license the data
  properly.
- **RBI / MoSPI** — public data, but check reuse terms.
- **RSS feeds** — headlines and summaries only. Do not redistribute full article
  text.

The repository ships no market data. `data/` is gitignored.

---

## Operational notes

- API keys live in `.env`, which is gitignored. Never commit them.
- Run artifacts under `data/runs/` contain your full analysis; treat as private.
- The DuckDB file contains your forecast history; treat as private.

---

## Summary

Personal research use: proceed. Anything involving other people's money or other
people's eyes: get legal advice before you do it.
