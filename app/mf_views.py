"""Result views for the MiroFish dashboard: one function per tab, each answering one question.

Native Streamlit elements only (no chart library on the first screen), so the page stays quick.
"""

from __future__ import annotations

import streamlit as st

import mf_data as mf
import mf_impact_views
import mf_report
import mf_scorecard

GATE_DEFAULT = 55  # percent; the decision layer's stand-aside gate (min_confidence_to_act)
WORKFLOW_IMAGE = mf.PROJECT_ROOT / "docs" / "mirofish_workflow.png"
HORIZON_NAMES = {1: "1 day", 5: "5 days", 21: "21 days", 63: "63 days"}


def na(what: str) -> None:
    st.caption(f"{what}: {mf.NA}.")


def chip(label: str, color: str = "gray", icon: str | None = None) -> None:
    st.badge(label, color=color, icon=icon)


# ---------------------------------------------------------------------------
# Headline card
# ---------------------------------------------------------------------------

def question_line(art: dict) -> str:
    s = mf.summary_of(art)
    ev = mf.event_of(art)
    if ev:
        return (f"**{mf.safe_text(ev.get('title'))}**  \n{mf.title(ev.get('event_type'))}, event date {ev.get('event_date')}, "
                f"run as of {s.get('as_of') or 'unknown'}")
    return f"**Market view**  \nNo event supplied, run as of {s.get('as_of') or mf.get(art, 'outputs', 'decision_intelligence', 'as_of') or 'unknown'}"


def render_headline(art: dict) -> None:
    decision, consensus = mf.output(art, "decision_intelligence"), mf.output(art, "swarm_consensus")
    explanation, summary = mf.output(art, "explanation"), mf.summary_of(art)
    conf_label, calibrated = mf.confidence_kind(decision, consensus)
    quality = mf.quality_counts(art)

    with st.container(border=True):
        st.markdown(question_line(art))
        if not decision:
            st.info(f"Decision: {mf.NA}. The decision agent did not produce output.")
        elif decision.get("acted") is False:
            reason = mf.safe_text(decision.get("stand_aside_reason")) or "Confidence is below the gate required to state a view."
            st.warning(f"**Standing aside.** No directional view is stated for this run.\n\n{reason}", icon=":material/pause_circle:")
            if consensus.get("direction"):
                st.caption(f"The swarm's raw lean was {mf.direction_word(consensus.get('direction')).lower()}. "
                           "It is shown for transparency and is not a stated view.")
        else:
            st.success(f"**{mf.direction_word(decision.get('market_stance'))}.** A descriptive stance on the evidence, not a forecast.",
                       icon=":material/check_circle:")

        if decision:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Conviction", mf.pct(decision.get("conviction")), help="The swarm's own strength of lean, 0% to 100%.")
            c2.metric("Confidence used", mf.pct(decision.get("confidence_used")),
                      help=f"The number the {GATE_DEFAULT}% stand-aside gate is applied to.")
            c3.metric("Gate", f"{GATE_DEFAULT}%", help="Below this the system states no view.")
            horizon = decision.get("time_horizon_days")
            c4.metric("Horizon", f"{horizon} sessions" if horizon else "n/a")

        with st.container(horizontal=True):
            chip(conf_label, "green" if calibrated else "orange", ":material/rule:")
            chip(mf.run_mode(summary), "blue")
            chip(f"REAL {len(quality['REAL'])}", "green")
            chip(f"SYNTHETIC {len(quality['SYNTHETIC'])}", "orange" if quality["SYNTHETIC"] else "gray")
            chip(f"MISSING {len(quality['MISSING'])}", "red" if quality["MISSING"] else "gray")

        if explanation.get("executive_summary"):
            st.write(mf.safe_text(explanation["executive_summary"]))
        if quality["SYNTHETIC"]:
            st.caption(f"SYNTHETIC means generated demo data or a rule-based stand-in: {', '.join(quality['SYNTHETIC'][:6])}"
                       + (" and more." if len(quality["SYNTHETIC"]) > 6 else "."))
        if quality["MISSING"]:
            st.caption(f"MISSING: no usable input for {', '.join(quality['MISSING'])}.")
        failed, skipped = mf.as_dict(summary.get("agents_failed")), mf.as_dict(summary.get("agents_skipped"))
        if failed:
            st.error("Agents that failed: " + "; ".join(f"{k} ({mf.safe_text(v)[:100]})" for k, v in failed.items()))
        if skipped:
            st.caption("Agents skipped: " + "; ".join(f"{k} ({mf.safe_text(v)[:100]})" for k, v in skipped.items()))


# ---------------------------------------------------------------------------
# Tab: Scenarios
# ---------------------------------------------------------------------------

def render_scenarios(art: dict) -> None:
    out, analogue = mf.output(art, "mirofish_scenario"), mf.output(art, "event_analogue")
    decision = mf.output(art, "decision_intelligence")
    scenarios = [s for s in mf.as_list(out.get("scenarios")) if isinstance(s, dict)]
    if not scenarios:
        st.info(f"Scenarios: {mf.NA}.")
        return
    st.caption("Probabilities are the swarm's own estimates (a language model, or a rule-based fallback). They are not forecasts "
               "and have not been tested against outcomes.")

    probs = [mf.num(s.get("probability")) for s in scenarios]
    moves = [mf.num(s.get("expected_move_pct")) for s in scenarios]
    weighted = mf.num(out.get("expected_value_move_pct"))
    if weighted is None and all(p is not None for p in probs) and all(m is not None for m in moves):
        weighted = sum(p * m for p, m in zip(probs, moves))
    dispersion = mf.num(out.get("scenario_dispersion"))
    a, b, c = st.columns(3)
    a.metric("Probability-weighted move", "n/a" if weighted is None else f"{weighted:+.2f}%",
             help="Each scenario's assumed move times its probability, summed.")
    b.metric("Dispersion", "n/a" if dispersion is None else f"{dispersion:.2f} pp",
             help="How far apart the scenario outcomes are. Bigger means less certainty about the move.")
    c.metric("Base case", mf.safe_text(out.get("base_case")) or "n/a")
    if out.get("key_uncertainty"):
        st.caption(f"Key uncertainty: {mf.safe_text(out['key_uncertainty'])}")

    for s in sorted(scenarios, key=lambda x: -(mf.num(x.get("probability")) or 0)):
        p = mf.num(s.get("probability"))
        band = mf.scenario_band(analogue, s)
        with st.container(border=True):
            top = st.columns([3, 1])
            top[0].markdown(f"**{mf.safe_text(s.get('name')) or 'Scenario'}**  :{mf.DIRECTION_COLORS.get(str(s.get('market_direction')), 'gray')}-badge[{mf.direction_word(s.get('market_direction'))}]")
            top[1].markdown(f"**{mf.pct(p)}**")
            st.progress(min(max(p or 0.0, 0.0), 1.0), text=" ")
            line = [f"Assumed move over {s.get('horizon_days') or '?'} sessions: {mf.signed(s.get('expected_move_pct'))}"]
            if band:
                line.append(f"{band[2]}: {mf.band_text(band)}")
            st.caption("  |  ".join(line))
            with st.expander("Narrative, triggers and early signs"):
                if s.get("narrative"):
                    st.write(mf.safe_text(s["narrative"]))
                for label, key in [("Triggers", "triggers"), ("Early warning indicators", "early_warning_indicators"),
                                   ("Sectors likely to hold up", "winning_sectors"), ("Sectors likely to lag", "losing_sectors"),
                                   ("Experts in support", "expert_support")]:
                    vals = mf.safe_lines(s.get(key))
                    if vals:
                        st.markdown(f"**{label}:** " + ", ".join(vals))

    watch, change = mf.safe_lines(decision.get("watch_items")), mf.safe_lines(decision.get("what_would_change_my_mind"))
    if watch or change:
        left, right = st.columns(2)
        with left:
            if watch:
                st.markdown("**What to watch**")
                st.markdown("\n".join(f"- {w}" for w in watch))
        with right:
            if change:
                st.markdown("**What would change this read**")
                st.markdown("\n".join(f"- {w}" for w in change))
    views = [v for v in mf.as_list(decision.get("sector_views")) if isinstance(v, dict)]
    if views:
        with st.expander("Sector reads (relative to the market, descriptive)"):
            st.dataframe([{"Sector": mf.title(v.get("sector")), "Relative to market": mf.title(v.get("lean")),
                           "Conviction": mf.num(v.get("conviction")), "Why": mf.safe_text(v.get("rationale"))} for v in views],
                         hide_index=True, width="stretch", alt="Sector reads",
                         column_config={"Conviction": st.column_config.NumberColumn(format="percent")})


# ---------------------------------------------------------------------------
# Tab: Past events
# ---------------------------------------------------------------------------

def render_past_events(art: dict) -> None:
    ea = mf.output(art, "event_analogue")
    event = mf.event_of(art)
    if not ea:
        st.info(f"Past-event study: {mf.NA}. Test an event to see how the benchmark behaved after similar past events.")
        return
    if not event:
        st.info("No event was supplied, so there are no matched past events. The all-days baseline is shown for reference.")
    else:
        st.caption(f"What the benchmark (`{ea.get('benchmark') or 'index'}`) did after past events of the same type "
                   f"({mf.title(ea.get('matched_event_type') or event.get('event_type'))}), from a hand-picked catalogue of "
                   f"{ea.get('catalogue_size') or 'n/a'} events. Point-in-time: only outcomes complete at the run date are counted.")
        if ea.get("low_sample"):
            st.warning(f"LOW_SAMPLE: only {ea.get('n_analogues', 0)} matched event(s), fewer than the {ea.get('min_analogues', 3)} needed. "
                       "The figures are illustrative and do not bound the scenarios.")
        matches = [a for a in mf.as_list(ea.get("analogues")) if isinstance(a, dict)]
        st.markdown("**Matched past events**")
        if matches:
            def ret(a, h):
                r = mf.as_dict(a.get("returns_pct"))
                return mf.num(r.get(str(h), r.get(h)))
            st.dataframe([{"Date": str(a.get("event_date")), "Event": mf.safe_text(a.get("name")),
                           **{f"{HORIZON_NAMES[h]} (%)": ret(a, h) for h in mf.HORIZONS}, "Source": a.get("source_url") or None}
                          for a in matches], hide_index=True, width="stretch", alt="Matched past events and the benchmark return after each",
                         column_config={**{f"{HORIZON_NAMES[h]} (%)": st.column_config.NumberColumn(format="%+.1f") for h in mf.HORIZONS},
                                        "Source": st.column_config.LinkColumn("Source", display_text="link")})
        else:
            st.caption("No matched past events were complete at the run date.")
        if ea.get("n_not_yet_realised"):
            st.caption(f"{ea['n_not_yet_realised']} same-type event(s) left out because their 63-session window was not complete at the run date.")

    st.markdown("**Forward-return bands: after past events vs all days**" if event else "**Forward-return bands: all days**")
    rows = []
    for h in mf.HORIZONS:
        e_, b_ = mf.stat_at(ea.get("analogue_stats"), h), mf.stat_at(ea.get("baseline_stats"), h)
        rows.append({"Horizon": HORIZON_NAMES[h], "Past events (n)": e_.get("n"), "Past events median (%)": mf.num(e_.get("median")),
                     "Past events middle half": mf.band_text((e_["p25"], e_["p75"])) if mf.num(e_.get("p25")) is not None else "n/a",
                     "All days median (%)": mf.num(b_.get("median")),
                     "All days middle half": mf.band_text((b_["p25"], b_["p75"])) if mf.num(b_.get("p25")) is not None else "n/a"})
    st.dataframe(rows, hide_index=True, width="stretch", alt="Forward-return bands after past events and on all days",
                 column_config={"Past events median (%)": st.column_config.NumberColumn(format="%+.2f"),
                                "All days median (%)": st.column_config.NumberColumn(format="%+.2f")})
    st.caption("Middle half means the 25th to 75th percentile. All-days windows overlap, so their count overstates independent evidence. "
               "Events coincide with other news; returns are not caused by the event alone.")
    for w in mf.safe_lines(ea.get("warnings")):
        if "LOW_SAMPLE" not in w:
            st.caption(w)


# ---------------------------------------------------------------------------
# Tab: Replay with outcome
# ---------------------------------------------------------------------------

def render_replay(art: dict, replay: dict) -> None:
    st.warning("**Hindsight, single case.** This shows what the benchmark actually did after the event. It is one outcome seen afterwards "
               "and does not validate the probabilities or the bands.", icon=":material/history:")
    if not replay.get("clean"):
        st.caption("This run was made as of a date after the event, so the pipeline may have seen part of the outcome.")
    ea, out = mf.output(art, "event_analogue"), mf.output(art, "mirofish_scenario")
    st.caption(f"`{replay['benchmark']}` from the last close before the event ({replay['t0_date']}, level {replay['t0_close']:,.1f}); "
               f"archive runs to {replay['last_date']}.")
    cols = st.columns(len(mf.HORIZONS))
    for col, h in zip(cols, mf.HORIZONS):
        r = replay["returns"].get(h)
        col.metric(f"After {HORIZON_NAMES[h]}", "not yet" if r is None else f"{r:+.2f}%")

    rows = []
    for h in mf.HORIZONS:
        r = replay["returns"].get(h)
        ev, base = mf.stat_at(ea.get("analogue_stats"), h), mf.stat_at(ea.get("baseline_stats"), h)
        bands = [(ev, "past events"), (base, "all days")]
        where = []
        for stat, label in bands:
            lo, hi = mf.num(stat.get("p25")), mf.num(stat.get("p75"))
            if r is None or lo is None or hi is None:
                where.append("n/a")
            else:
                where.append("inside" if lo <= r <= hi else "above" if r > hi else "below")
        rows.append({"Horizon": HORIZON_NAMES[h], "Actual (%)": r,
                     "Past-event middle half": mf.band_text((ev["p25"], ev["p75"])) if mf.num(ev.get("p25")) is not None else "n/a",
                     "Actual vs past events": where[0],
                     "All-days middle half": mf.band_text((base["p25"], base["p75"])) if mf.num(base.get("p25")) is not None else "n/a",
                     "Actual vs all days": where[1]})
    st.dataframe(rows, hide_index=True, width="stretch", alt="Actual benchmark return against the bands, by horizon",
                 column_config={"Actual (%)": st.column_config.NumberColumn(format="%+.2f")})

    scenarios = [s for s in mf.as_list(out.get("scenarios")) if isinstance(s, dict)]
    if scenarios:
        st.markdown("**Scenarios next to the actual move**")
        table = []
        for s in sorted(scenarios, key=lambda x: -(mf.num(x.get("probability")) or 0)):
            h = mf.nearest_horizon(ea, s.get("horizon_days")) or 21
            actual = replay["returns"].get(h)
            move = mf.num(s.get("expected_move_pct"))
            table.append({"Scenario": mf.safe_text(s.get("name")), "Probability": mf.num(s.get("probability")),
                          "Assumed move (%)": move, "Horizon": HORIZON_NAMES.get(h, f"{h} days"), "Actual (%)": actual,
                          "Gap (points)": None if actual is None or move is None else actual - move})
        st.dataframe(table, hide_index=True, width="stretch", alt="Each scenario's probability and assumed move next to the actual move",
                     column_config={"Probability": st.column_config.NumberColumn(format="percent"),
                                    "Assumed move (%)": st.column_config.NumberColumn(format="%+.2f"),
                                    "Actual (%)": st.column_config.NumberColumn(format="%+.2f"),
                                    "Gap (points)": st.column_config.NumberColumn(format="%+.2f")})
    st.caption("One event cannot show whether the system is reliable. The backtest in the Scorecard tab is the broader check.")


# ---------------------------------------------------------------------------
# Tab: Experts and consensus
# ---------------------------------------------------------------------------

def render_experts(art: dict) -> None:
    consensus, decision = mf.output(art, "swarm_consensus"), mf.output(art, "decision_intelligence")
    if not consensus:
        st.info(f"Swarm consensus: {mf.NA}.")
        return
    votes = [v for v in mf.as_list(consensus.get("votes")) if isinstance(v, dict)]
    disagreement = mf.as_dict(consensus.get("disagreement"))
    entropy = mf.num(disagreement.get("entropy"))
    raw, cal = mf.num(consensus.get("raw_confidence")), mf.num(consensus.get("calibrated_confidence"))
    conf_label, _ = mf.confidence_kind(decision, consensus)

    a, b, c, d = st.columns(4)
    a.metric("Swarm direction", mf.direction_word(consensus.get("direction")))
    b.metric("Weighted score", "n/a" if mf.num(consensus.get("numeric_score")) is None else f"{consensus['numeric_score']:+.2f}",
             help="Conviction-weighted average of the votes, from -1 (all strongly negative) to +1 (all strongly positive).")
    c.metric("Confidence", mf.pct(cal if consensus.get("is_calibrated") and cal is not None else raw), help="Before the gate is applied.")
    c.caption(conf_label)
    d.metric("Disagreement", "n/a" if entropy is None else f"{entropy:.2f}",
             help="Entropy of the votes: 0 means everyone points the same way, 1 means opinions are spread as widely as they can be.")
    if entropy is not None:
        st.progress(min(max(entropy, 0.0), 1.0), text="Agreement (0) to split (1)")
    if disagreement.get("is_contested"):
        st.warning("The swarm is contested: the experts split enough that this direction should not be read as a consensus.")
    dissent = mf.safe_lines(disagreement.get("dissenting_experts"))
    if dissent:
        st.caption(f"Dissenting: {', '.join(dissent)}. {mf.safe_text(disagreement.get('dissent_summary'))}")

    if votes:
        st.dataframe([{"Voter": mf.title(v.get("author")), "Direction": mf.direction_word(v.get("direction")),
                       "Conviction": mf.num(v.get("conviction")), "Weight": mf.num(v.get("weight")),
                       "Contribution": mf.num(v.get("contribution"))} for v in votes],
                     hide_index=True, width="stretch", alt="Each expert's vote, weight and contribution",
                     column_config={"Conviction": st.column_config.NumberColumn(format="percent"),
                                    "Weight": st.column_config.NumberColumn(format="%.1f"),
                                    "Contribution": st.column_config.NumberColumn(
                                        format="%+.3f", help="Direction score x conviction x weight share")})
    else:
        na("Individual votes")
    if consensus.get("synthesis"):
        st.markdown(f"**Synthesis.** {mf.safe_text(consensus['synthesis'])}")
    if consensus.get("confidence_rationale"):
        st.caption(mf.safe_text(consensus["confidence_rationale"]))
    st.markdown("**Expert opinions**")
    shown = False
    for name in ("economist", "quant_trader", "fundamental_analyst", "institutional_behavior"):
        op = mf.as_dict(mf.output(art, name).get("opinion"))
        if not op:
            continue
        shown = True
        with st.expander(f"{mf.title(name)}: {mf.direction_word(op.get('direction'))} at {mf.pct(op.get('conviction'))}"):
            st.write(mf.safe_text(op.get("rationale")))
            drivers, risks = mf.safe_lines(op.get("key_drivers")), mf.safe_lines(op.get("risks_to_view"))
            if drivers:
                st.markdown("**Key drivers:** " + "; ".join(drivers))
            if risks:
                st.markdown("**Risks to this view:** " + "; ".join(risks))
    if not shown:
        na("Expert opinions")


# ---------------------------------------------------------------------------
# Tab: Evidence
# ---------------------------------------------------------------------------

def _var_row(risk: dict, confidence: float, horizon: int) -> dict:
    for row in mf.as_list(risk.get("var")):
        if isinstance(row, dict) and mf.num(row.get("confidence")) == confidence and row.get("horizon_days") == horizon:
            return row
    return {}


def render_evidence(art: dict) -> None:
    regime, risk = mf.output(art, "market_regime"), mf.output(art, "risk_assessment")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Market regime**")
        if regime:
            a, b = st.columns(2)
            a.metric("Regime", mf.title(regime.get("regime")))
            b.metric("Regime confidence", mf.pct(regime.get("confidence")), help="Raw model confidence, not calibrated.")
            if regime.get("invalidation_trigger"):
                st.caption(f"What would invalidate it: {mf.safe_text(regime['invalidation_trigger'])}")
            for line in mf.safe_lines(regime.get("supporting_signals"))[:3]:
                st.markdown(f"- {line}")
        else:
            na("Regime")
    with right, st.container(border=True):
        st.markdown("**Risk**")
        if risk:
            a, b = st.columns(2)
            a.metric("Risk level", mf.title(risk.get("risk_level")), help="Composite of volatility, drawdown, tail and liquidity measures.")
            score = mf.num(risk.get("risk_score"))
            b.metric("Risk score", "n/a" if score is None else f"{score:.2f}", help="0 is calm, 1 is stressed.")
            var = _var_row(risk, 0.95, 1)
            if mf.num(var.get("var_pct")) is not None:
                st.caption(f"1-day VaR (95%): {var['var_pct']:.2f}%, a loss the index exceeded on about 1 day in 20 historically.")
            for line in mf.safe_lines(risk.get("top_risks"))[:3]:
                st.markdown(f"- {line}")
        else:
            na("Risk")

    chain = mf.evidence_chain(art)
    st.markdown("**Evidence chain**")
    if not chain:
        st.info(f"Evidence chain: {mf.NA}.")
        return
    rows = [{"Agent": e.get("source_agent"), "Claim": mf.safe_text(e.get("claim")),
             "Value": "" if e.get("value") is None else mf.safe_text(e.get("value")),
             "As of": e.get("as_of") or "", "Data quality": str(e.get("provenance") or "")} for e in chain]
    f1, f2, f3 = st.columns([3, 2, 2])
    agents = f1.multiselect("Agent", sorted({str(r["Agent"]) for r in rows}), key="evidence_agents")
    quality = f2.multiselect("Data quality", sorted({r["Data quality"] for r in rows}), key="evidence_quality")
    query = f3.text_input("Search claims", key="evidence_search").strip().lower()
    shown = [r for r in rows if (not agents or str(r["Agent"]) in agents) and (not quality or r["Data quality"] in quality)
             and (not query or query in r["Claim"].lower() or query in r["Value"].lower())]
    st.caption(f"{len(shown):,} of {len(rows):,} evidence items. Every number in the summary traces back to a row here.")
    st.dataframe(shown, hide_index=True, width="stretch", alt="Evidence items with their source agent and data quality")


# ---------------------------------------------------------------------------
# Tab: Run details
# ---------------------------------------------------------------------------

def render_run_details(art: dict) -> None:
    s = mf.summary_of(art)
    a, b, c, d = st.columns(4)
    a.metric("Duration", "n/a" if mf.num(s.get("duration_seconds")) is None else f"{s['duration_seconds']:.1f} s")
    b.metric("Agents run / failed", f"{len(mf.as_list(s.get('agents_succeeded')))} / {len(mf.as_dict(s.get('agents_failed')))}")
    c.metric("Language-model calls", int(mf.num(s.get("llm_calls")) or 0))
    d.metric("Estimated cost", f"${mf.num(s.get('llm_cost_usd')) or 0:.4f}")
    st.caption(f"Run {s.get('run_id', 'unknown')}  |  as of {s.get('as_of') or 'unknown'}  |  started {s.get('started_at') or 'unknown'}")
    if s.get("budget_exhausted"):
        st.warning("The language-model cost ceiling was reached; later reasoning agents used rule-based fallbacks.")
    for note in mf.safe_lines(s.get("notes")):
        st.caption(note)

    telemetry = [t for t in mf.as_list(art.get("telemetry")) if isinstance(t, dict)]
    quality = mf.quality_by_agent(art)
    if telemetry:
        st.markdown("**Agents**")
        st.dataframe([{"Agent": t.get("agent_name"), "Layer": mf.LAYER_NAMES.get(t.get("layer"), t.get("layer")), "Status": t.get("status"),
                       "Data": quality.get(str(t.get("agent_name")), ""), "Time (ms)": mf.num(t.get("duration_ms")),
                       "LLM calls": t.get("llm_calls"), "Cost (USD)": mf.num(t.get("estimated_cost_usd")),
                       "Error": mf.safe_text(t.get("error"))} for t in telemetry],
                     hide_index=True, width="stretch", alt="Per-agent status, data quality, time and cost",
                     column_config={"Time (ms)": st.column_config.NumberColumn(format="%.1f"),
                                    "Cost (USD)": st.column_config.NumberColumn(format="$%.4f")})
        note = mf.get(art, "telemetry_summary", "wall_clock_note")
        st.caption(f"Time is {mf.safe_text(note)}." if note else "Agent times are summed; agents in a wave run together, so wall-clock time is shorter.")
    else:
        na("Agent telemetry")
    waves = [w for w in mf.as_list(art.get("execution_plan")) if isinstance(w, list)]
    if waves:
        st.markdown("**Execution waves** (agents in a wave run at the same time)")
        st.markdown("\n".join(f"{i}. {', '.join(str(x) for x in w)}" for i, w in enumerate(waves, 1)))
    caveats = mf.safe_lines(mf.get(art, "outputs", "explanation", "caveats"))
    if caveats:
        with st.expander("Caveats recorded by this run"):
            st.markdown("\n".join(f"- {c}" for c in caveats))


# ---------------------------------------------------------------------------
# Tab: Report
# ---------------------------------------------------------------------------

def render_report(art: dict, replay: dict | None) -> None:
    st.write("A one-page summary of this run as a single HTML file: the question, the headline read or the reason for standing aside, "
             "the plain-words summary and sector table when the run has them, the scenarios with their reference bands, matched past events, what to watch, and the limits. "
             "Open it in a browser and print it, or save it as a PDF.")
    run_id = str(mf.summary_of(art).get("run_id") or "run")
    st.download_button("Download the one-page report", data=mf_report.build_report_html(art, replay), file_name=f"mirofish_{run_id}.html",
                       mime="text/html", icon=":material/download:", key="report_download", on_click="ignore")
    if replay:
        st.caption("The hindsight outcome is included and labelled as a single case.")


# ---------------------------------------------------------------------------
# Tab: Scorecard
# ---------------------------------------------------------------------------

def render_scorecard() -> None:
    _render_backtest()
    st.divider()
    mf_impact_views.render_validation()


def _render_backtest() -> None:
    card = mf_scorecard.load()
    if not card:
        st.info(mf_scorecard.MISSING)
        return
    period = mf.as_dict(card.get("period"))
    bits = [str(card.get("benchmark") or "")]
    if period.get("start") or period.get("end"):
        bits.append(f"{period.get('start', '?')} to {period.get('end', '?')}")
    if card.get("horizon_days"):
        bits.append(f"{card['horizon_days']}-session horizon")
    st.caption("Walk-forward backtest of the directional read against two plain rules. " + ", ".join(b for b in bits if b) + ".")
    a, b, c = st.columns(3)
    a.metric("Directional calls", "n/a" if mf.num(card.get("n_calls")) is None else f"{int(card['n_calls'])}")
    b.metric("Effective independent samples", "n/a" if mf.num(card.get("n_effective")) is None else f"{card['n_effective']:.0f}",
             help="Overlapping horizons mean the calls are not independent, so the evidence is smaller than the call count.")
    if card.get("generated_on"):
        c.metric("Generated", str(card["generated_on"]))
    if card.get("verdict"):
        st.warning(f"**Verdict.** {mf.safe_text(card['verdict'])}", icon=":material/fact_check:")

    rows = mf_scorecard.rows(card)
    if rows:
        st.markdown("**Accuracy by method** (share of directional calls that were right)")
        st.bar_chart(rows, x="Method", y="Accuracy (%)", horizontal=True, height=40 + 52 * len(rows), alt="Accuracy of each method in the backtest")
        st.dataframe(rows, hide_index=True, width="stretch", alt="Accuracy and Brier score by method",
                     column_config={"Accuracy (%)": st.column_config.NumberColumn(format="%.1f"),
                                    "Brier score": st.column_config.NumberColumn(format="%.3f", help="Lower is better.")})
    else:
        na("Accuracy by method")
    sentences = [mf_scorecard.difference_sentence("12-month momentum", mf.as_dict(card.get("vs_momentum"))),
                 mf_scorecard.difference_sentence("always predicting up", mf.as_dict(card.get("vs_always_up")))]
    sentences = [x for x in sentences if x]
    if sentences:
        st.markdown("**In plain words**")
        st.markdown("\n".join(f"- {x}" for x in sentences))
    notes = mf.safe_lines(card.get("notes"))
    if notes:
        with st.expander("Notes on the method"):
            st.markdown("\n".join(f"- {n}" for n in notes))


# ---------------------------------------------------------------------------
# Tab: How it works
# ---------------------------------------------------------------------------

def render_limits_box() -> None:
    with st.container(border=True):
        st.markdown("**Honest limits**")
        st.markdown(
            "- **Confidence is uncalibrated.** Unless a run says CALIBRATED, it is the swarm's own self-assessment. 40% does not mean the read is right 40% of the time.\n"
            "- **The directional read did not beat simple baselines.** In the walk-forward backtest it was right 55.6% of the time, against 54.0% for 12-month momentum and 67.9% for always predicting up.\n"
            "- **Scenarios from a language model are not forecasts.** Their probabilities have not been tested against outcomes.\n"
            "- **Offline fallbacks are rule-based.** Without a key, the reasoning agents use fixed rules and offline data can be synthetic demo data.\n"
            "- **Research prototype. Not investment advice.**")


def render_how_it_works() -> None:
    left, right = st.columns([5, 6])
    with left:
        if WORKFLOW_IMAGE.is_file():
            st.image(str(WORKFLOW_IMAGE), caption="The MiroFish workflow, from data to explanation", alt="Flowchart of the MiroFish pipeline: data, analytics, past-event study, expert personas, scenarios, consensus, decision with a stand-aside gate, explanation")
        else:
            st.info("Workflow diagram (docs/mirofish_workflow.png) is not available. In short: data, then analytics, then a past-event study, "
                    "four expert personas, scenarios, a consensus that records disagreement, a decision with a 55% stand-aside gate, and an explanation.")
    with right:
        render_limits_box()
        st.markdown("**The flow in one paragraph.** You give MiroFish an event (or just a date). It gathers prices and context, computes indicators, "
                    "and studies what the benchmark did after similar past events. Four expert personas each give a view, scenarios are laid "
                    "out with probabilities, and a consensus step records how much the experts disagree. A decision step states a descriptive "
                    "stance, but only when confidence clears a 55% gate; otherwise it stands aside and says why. An explanation ties each "
                    "statement back to its evidence.")
        guide = {
            "Standing aside": f"When the confidence used is below the {GATE_DEFAULT}% gate, no view is stated. This is intended for weak or contested evidence, not a failure.",
            "Conviction and confidence used": "Conviction is how strongly the swarm leans. Confidence used is what the gate is applied to. RAW means it has not been mapped to how often such reads were right.",
            "Scenario probability and assumed move": "The swarm's estimate of each branch and the benchmark move assumed for it. Moves are placed inside a band computed in code from past data, never invented by the model.",
            "Past-event bands": "The 25th to 75th percentile of what the benchmark did 1, 5, 21 and 63 sessions after past events of the same type, next to the same figures for all days.",
            "Disagreement": "A 0 to 1 measure of how split the experts are. A contested swarm should not be read as a consensus.",
            "Data quality tags": "REAL is local, cached or live data. SYNTHETIC is generated demo data or a rule-based stand-in. MISSING means no usable input.",
            "Replay with outcome": "For a past event, the dashboard can show what the benchmark actually did next. It is one case seen in hindsight, not validation.",
        }
        for heading, body in guide.items():
            with st.expander(heading):
                st.write(body)
