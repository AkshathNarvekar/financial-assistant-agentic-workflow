"""Level 1 (plain words) and Level 2 (who is affected) of the MiroFish dashboard, scoped to a coverage, plus the Scenario
levels section and the Compare control.

Level 1 is one card a non-specialist can read in a few seconds. Level 2 is the tile map and the stock table. Scenario
levels draws the price-path view for one subject; Compare puts two pinned subjects on one axis. Everything reads the
overview and the views that `mf_coverage` returns (engine, saved run or sample) and says in one line which it is.
"""

from __future__ import annotations

import streamlit as st

import mf_coverage as cov
import mf_data as mf
import mf_impact as imp

SIZE_OPTIONS = {"stocks": "Number of stocks", "traded": "Traded value"}
NOT_IN_RUN = ("There is no sector and stock study for this event yet, so the plain-words summary and the sector map are "
              "hidden.")
SCOPE_SUBJECT = "__scope__"
BASIS_REL, BASIS_ABS = "Versus the Nifty", "Price levels"
TOP_STOCK_CHOICES = 40
MAX_SECTOR_STOCK_CHOICES = 150
CHART_KINDS = ("candles", "line")


# ---------------------------------------------------------------------------
# Level 1
# ---------------------------------------------------------------------------

def source_badge(source: str) -> None:
    """A badge for where the numbers come from. The engine needs none."""
    label = cov.SOURCE_BADGE.get(source)
    if label:
        st.badge(label, color="orange" if source == cov.SOURCE_SAMPLE else "blue",
                 icon=":material/science:" if source == cov.SOURCE_SAMPLE else ":material/history:",
                 help={cov.SOURCE_SAMPLE: "Invented numbers shipped with the app, shown while the study is not connected. "
                                          "They do not follow your choices.",
                       cov.SOURCE_RUN: "Figures read from the saved run for this event, restricted to the chosen coverage."}.get(source, ""))


def render_plain_card(art: dict | None, *, ei: dict | None = None, event: dict | None = None, scope=None, source: str | None = None,
                      min_analogues: int | None = None) -> bool:
    """The card. Returns False (after one note) when there is nothing usable to say."""
    report = imp.load_validation()
    card = imp.plain_card(art or {}, report, ei=ei, event=event, scope=scope, min_analogues=min_analogues)
    if card is None:
        st.caption(NOT_IN_RUN)
        return False
    with st.container(border=True):
        st.caption("IN PLAIN WORDS" + (f"  |  {card['scope_label'].upper()}" if card["scope_label"] else ""))
        st.markdown(f"#### {card['event_line']}")
        body = card["why"]
        if card["status"] == "weak":
            st.warning(body, title=card["headline"], icon=":material/help:")
        elif card["status"] == "some":
            st.info(body, title=card["headline"], icon=":material/insights:")
        else:
            st.success(body, title=card["headline"], icon=":material/check_circle:")
        st.markdown("\n".join(f"- {b}" for b in card["bullets"]))
        table = ["| " + " | ".join(card["headers"]) + " |", "|" + "---|" * len(card["headers"])]
        table += ["| " + " | ".join(str(r.get(c, "")) for c in card["columns"]) + " |" for r in card["rows"]]
        st.markdown("\n".join(table))
        st.caption(card["points_note"])
        with st.container(horizontal=True):
            st.badge(f"Evidence: {card['level_word']}", color=card["level_color"], icon=":material/fact_check:",
                     help="How much past data stands behind this. None, Thin, Some or Strong.")
            st.badge({"no_skill": "Test: no evidence it works", "useful": "Test: did better than simple rules",
                      "marginal": imp.MARGINAL_BADGE}.get(card["validation_kind"], "Not tested yet"),
                     color="green" if card["validation_kind"] == "useful" else "orange")
            if source:
                source_badge(source)
        st.caption(f"{card['based_on']} {card['direction_line']}".strip())
        if card["extra_line"]:
            st.caption(card["extra_line"])
        st.caption(card["validation_line"])
        if card["validation_caveat"]:
            st.caption(f"Caveat from our test: {card['validation_caveat']}")
        st.caption(card["caveat"])
        if card["past_events"]:
            with st.expander("Which past events?"):
                st.markdown("\n".join(f"- {n}" for n in card["past_events"]))
        notes = card["warnings"] + card["limitations"]
        if notes:
            with st.expander("Known limits of this study"):
                st.markdown("\n".join(f"- {n}" for n in notes))
    return True


# ---------------------------------------------------------------------------
# Level 2
# ---------------------------------------------------------------------------

def _show_map(fig, alt: str) -> None:
    st.plotly_chart(fig, key="impact_map", width="stretch", config={"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]},
                    alt=alt)


def _evidence_badge(level: str) -> None:
    st.badge(f"Evidence: {imp.LEVEL_WORD[level]}", color=imp.LEVEL_COLOR[level])


def render_who_is_affected(ctx: dict) -> list[dict]:
    """The tile map and the stock table for the coverage. Returns the stock rows (all of them, unfiltered) for the next section."""
    ei, scope = ctx["ei"], ctx["scope"]
    kind = scope.kind.value
    st.subheader("Who is affected")
    if ei is None:
        st.caption(NOT_IN_RUN)
        return []
    report = imp.load_validation()
    run_level = imp.effective_level(ei, report)
    if ctx.get("min_analogues") and imp.n_events(ei) < ctx["min_analogues"]:
        run_level = imp.cap(run_level, "THIN")
    hs = imp.horizons(ei)
    h = ctx["horizon"] if ctx["horizon"] in hs else hs[-1]
    sectors_raw = [s for s in mf.as_list(ei.get("sectors")) if isinstance(s, dict) and s.get("sector")]
    all_rows = imp.stock_rows(ei, h, run_level)
    if not sectors_raw and not all_rows:
        st.info("The study has no sector or stock figures for this coverage, so there is nothing to map.")
        return []
    if run_level in ("NONE", "THIN"):
        st.warning("Thin evidence: only a few similar past events stand behind these numbers. Faded, hatched tiles and rows "
                   "are the weakest. Read them as a rough hint.", icon=":material/help:")

    liquid = bool(st.session_state.get("impact_liquid"))
    chosen = None
    if kind in ("UNIVERSE", "NIFTY50"):
        rows = imp.sector_rows(ei, h, run_level)
        size_by = st.segmented_control("Tile size", list(SIZE_OPTIONS), default="stocks", key="impact_size", required=True,
                                       format_func=SIZE_OPTIONS.get)
        names = [r["sector"] for r in rows]
        if size_by == "traded" and not any(r["traded"] > 0 for r in rows):
            size_by = "stocks"
            st.caption("The study has no traded-value figures, so tiles are sized by the number of stocks.")
        if rows:
            st.caption("Blue: did better than the market. Red: did worse. Hatched or faded: little evidence. Tile size follows "
                       f"{'traded value' if size_by == 'traded' else 'the number of stocks'}. Hover a tile for details.")
            _show_map(imp.treemap_figure(rows, h, size_by or "stocks"),
                      "Sector map: colour shows how each sector tended to move compared with the Nifty after similar past events")
            movers = [r for r in rows if r["median"] is not None]
            default = max(movers, key=lambda r: abs(r["median"]))["sector"] if movers else names[0]
            if st.session_state.get("impact_sector") not in names:
                st.session_state["impact_sector"] = default
            st.pills("Pick a sector to see its stocks", names, key="impact_sector", required=True)
            chosen = st.session_state["impact_sector"]
            row = next(r for r in rows if r["sector"] == chosen)
            with st.container(horizontal=True):
                _evidence_badge(row["evidence"])
                st.badge(f"{row['n_stocks']:,} stocks", color="gray")
                if row["median"] is not None:
                    st.badge(f"Typical move: {row['median']:+.1f} pts vs market", color="blue" if row["median"] >= 0 else "red")
            st.caption(imp.clean(chosen) + ": " + (imp.rel_phrase(row) + (f", in {row['n']} similar past events." if row["n"] else "."))
                       if row["median"] is not None else imp.clean(chosen) + ": no similar past events to learn from.")
        else:
            st.caption("No sector figures for this coverage. Stock figures are below.")
    elif kind == "SECTOR":
        tiles = imp.stock_tile_rows([r for r in all_rows if r["liquid"] or not liquid])
        if tiles:
            st.caption("One tile per stock (the most traded first). Blue: did better than the market. Red: did worse. Hatched or "
                       "faded: little evidence. Tile size follows traded value.")
            _show_map(imp.treemap_figure(tiles, h, "traded"),
                      f"Stock map for {scope.sector}: colour shows how each stock tended to move compared with the Nifty after similar past events")
    else:
        st.caption("One stock: there is no map to draw. Its figures are in the table.")

    render_stock_table(all_rows, ei, chosen, h)
    return all_rows


def render_stock_table(all_rows: list[dict], ei: dict, sector: str | None, h: int) -> None:
    st.markdown(f"**Stocks in {sector}**" if sector else "**Stocks**")
    if not all_rows:
        st.caption("No stock figures for this coverage.")
        return
    liquid = bool(st.session_state.get("impact_liquid"))
    f1, f2 = st.columns([3, 3], vertical_alignment="bottom")
    query = f1.text_input("Search", key="impact_q", placeholder="Symbol or company name")
    sort = f2.selectbox("Sort by", list(imp.SORTS), key="impact_sort")
    shown = imp.filter_stock_rows(all_rows, sector, query, liquid, sort)
    if not shown:
        st.info("No stocks match. Clear the search, or switch off the liquid-stocks filter under Advanced.")
        return
    table = [{"Symbol": r["symbol"], "Company": r["name"], "Typical move vs market (pts)": r["median"],
              "Middle half of cases": imp.range_text(r), "Beat the market in": r["hit_rate"],
              "Past events": r["own_events"] if r["own_events"] is not None else r["n"], "Evidence": imp.LEVEL_WORD[r["evidence"]],
              "Estimate from": r["based_on"], "Market Cycle phase": r["phase"], "Traded (Rs crore a day)": r["traded_cr"]}
             for r in shown[:500]]
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=min(35 * len(table) + 38, 330), key="impact_table",
        on_select="rerun", selection_mode="single-row", alt="Stocks in the chosen coverage with their typical move compared with the market",
        column_config={"Typical move vs market (pts)": st.column_config.NumberColumn(format="%+.1f"),
                       "Beat the market in": st.column_config.NumberColumn(format="percent", help="Share of past events in which it did better than the Nifty."),
                       "Traded (Rs crore a day)": st.column_config.NumberColumn(format="%.0f")})
    st.caption(f"{len(shown):,} stock(s). Click a row to draw its scenario levels below. Click a column heading to sort.")
    picked = None
    try:
        idx = event.selection.rows
        picked = table[idx[0]]["Symbol"] if idx and idx[0] < len(table) else None
    except (AttributeError, TypeError, IndexError):
        pass
    if picked and picked != st.session_state.get("_impact_row"):
        st.session_state["lvl_subject"] = f"stock:{picked}"
    st.session_state["_impact_row"] = picked


# ---------------------------------------------------------------------------
# Scenario levels
# ---------------------------------------------------------------------------

def subject_choices(ctx: dict, all_rows: list[dict]) -> dict[str, str]:
    """{choice: label} for the Scenario levels subject: the coverage itself, then sectors, then the most traded stocks."""
    scope, ei = ctx["scope"], ctx["ei"] or {}
    kind = scope.kind.value
    by = {r["symbol"]: r for r in all_rows}
    top = sorted(all_rows, key=lambda r: -(r["traded_rs"] or 0.0))[:TOP_STOCK_CHOICES]
    stocks = {f"stock:{r['symbol']}": f"Stock: {r['symbol']}  {r['name']}".strip() for r in top}
    if kind == "STOCK":
        return {SCOPE_SUBJECT: scope.label()}
    if kind == "SECTOR":
        return {SCOPE_SUBJECT: f"The whole {scope.sector} sector", **stocks}
    head = "The Nifty 50 (the index)" if kind == "NIFTY50" else "All stocks (an equal-weight basket)"
    sectors = {f"sector:{imp.clean(s['sector'])}": f"Sector: {imp.clean(s['sector'])}" for s in mf.as_list(ei.get("sectors"))
               if isinstance(s, dict) and s.get("sector")}
    picked = imp.clean(st.session_state.get("impact_sector"))
    in_sector = {f"stock:{r['symbol']}": f"Stock: {r['symbol']}  {r['name']}".strip() for r in all_rows if picked and r["sector"] == picked}
    out = {SCOPE_SUBJECT: head, **sectors, **stocks, **dict(list(in_sector.items())[:MAX_SECTOR_STOCK_CHOICES])}
    chosen = st.session_state.get("lvl_subject")
    if isinstance(chosen, str) and chosen.startswith("stock:") and chosen not in out and chosen[6:] in by:
        out[chosen] = f"Stock: {chosen[6:]}  {by[chosen[6:]]['name']}".strip()
    return out


def subject_id_of(choice: str | None) -> str | None:
    """The sector name or symbol the engine wants for a subject choice; None for the coverage itself."""
    if not choice or choice == SCOPE_SUBJECT or ":" not in choice:
        return None
    return choice.split(":", 1)[1] or None


def current_subject_id(scope) -> str | None:
    """The subject the page has selected for this coverage (None when it is the coverage itself)."""
    if scope is None or scope.kind.value == "STOCK":
        return None
    return subject_id_of(st.session_state.get("lvl_subject"))


def _fallback_levels(view, basis: str) -> None:
    """Plain table instead of the chart (the chart module is missing or failed)."""
    st.markdown(f"**{imp.clean(view.subject.name)}**: {imp.clean(view.event_title)}")
    use, rows = imp.levels_table(view, basis)
    if rows:
        st.caption("Chart not available, so the levels are shown as a table. "
                   + ("Percent versus the Nifty." if use == "relative" else "Price levels."))
        st.table(rows)
    else:
        st.info("No scenario levels are available for this selection: there is no price or no comparable past event behind it.")
    st.info(imp.clean(view.honesty_strip), icon=":material/info:")
    st.caption("Illustrative scenario levels from past events. Not a forecast.")


def _pin(slot: str, dump: dict, label: str) -> None:
    st.session_state[f"pin_{slot}"] = {"view": dump, "label": label}


def _unpin(slot: str) -> None:
    st.session_state.pop(f"pin_{slot}", None)


def render_levels(ctx: dict, all_rows: list[dict]) -> None:
    scope, req = ctx["scope"], ctx["req"]
    st.subheader("Scenario levels")
    if st.session_state.get("_lvl_scope") != scope.key():
        st.session_state["_lvl_scope"] = scope.key()
        st.session_state["lvl_subject"] = SCOPE_SUBJECT
    choices = subject_choices(ctx, all_rows)
    if st.session_state.get("lvl_subject") not in choices:
        st.session_state["lvl_subject"] = SCOPE_SUBJECT
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    if len(choices) > 1:
        c1.selectbox("Show scenario levels for", list(choices), key="lvl_subject", format_func=lambda c: choices.get(c, c))
    else:
        c1.markdown(f"**{choices[SCOPE_SUBJECT]}**")
    c2.segmented_control("Chart", list(CHART_KINDS), default="candles", key="lvl_chart", required=True, format_func=str.capitalize)
    info = cov.get_view(scope, req, subject_id_of(st.session_state.get("lvl_subject")) if scope.kind.value != "STOCK" else None)
    view = info["view"]
    if info["note"]:
        st.caption(info["note"])
    if view is None:
        st.info("No scenario levels are available for this selection yet. Nothing is drawn rather than a guess.", icon=":material/help:")
        return
    if info["source"] == cov.SOURCE_SAMPLE:
        with st.container(horizontal=True):
            source_badge(cov.SOURCE_SAMPLE)
        st.caption("Sample levels are invented and stay the same whatever you choose. They show the layout only.")
    basis = "relative" if ctx["basis"] == BASIS_REL else "absolute"
    try:
        from mf_scenario_chart import render_scenario_levels
        render_scenario_levels(view, basis=basis, chart=st.session_state.get("lvl_chart") or "candles", key="lvl")
    except Exception:
        _fallback_levels(view, basis)
    render_pins(view, info["source"])


def render_pins(view, source: str) -> None:
    label = f"{imp.clean(view.subject.name)}" + (" (sample)" if source == cov.SOURCE_SAMPLE else "")
    dump = view.model_dump(mode="json")
    with st.container(horizontal=True):
        st.button("Pin as A", key="pin_a_btn", icon=":material/push_pin:", on_click=_pin, args=("a", dump, label),
                  help="Keep this subject so it can be compared with another one.")
        st.button("Pin as B", key="pin_b_btn", icon=":material/push_pin:", on_click=_pin, args=("b", dump, label))
    with st.expander("Compare two subjects", expanded=bool(st.session_state.get("pin_a") or st.session_state.get("pin_b"))):
        render_compare_section()


def render_compare_section() -> None:
    a, b = st.session_state.get("pin_a"), st.session_state.get("pin_b")
    st.subheader("Compare")
    if not a and not b:
        st.caption("Pin one subject as A, change the choices above, then pin another as B to compare them on one axis.")
        return
    with st.container(horizontal=True):
        for slot, pinned in (("a", a), ("b", b)):
            if pinned:
                st.badge(f"{slot.upper()}: {pinned['label']}", color="blue", icon=":material/push_pin:")
                st.button(f"Clear {slot.upper()}", key=f"unpin_{slot}", on_click=_unpin, args=(slot,))
            else:
                st.badge(f"{slot.upper()}: not pinned", color="gray")
    if not (a and b):
        st.caption("Pin a second subject to see the comparison.")
        return
    from mirofish.contracts.scenario_view import ScenarioView

    try:
        va, vb = ScenarioView.model_validate(a["view"]), ScenarioView.model_validate(b["view"])
    except Exception:
        st.caption("The pinned views could not be read. Clear them and pin again.")
        return
    try:
        from mf_compare import render_compare
        render_compare(va, vb, key="cmp")
    except Exception:
        basis = "relative" if st.session_state.get("basis") == BASIS_REL else "absolute"
        for slot, v in (("A", va), ("B", vb)):
            st.markdown(f"**{slot}: {imp.clean(v.subject.name)}**")
            _, rows = imp.levels_table(v, basis)
            st.table(rows) if rows else st.caption("No levels for this subject.")


@st.fragment
def render_scope_sections(ctx: dict) -> None:
    """Who is affected, Scenario levels and Compare, as one fragment: its own controls rerun only this part."""
    chart_slot = st.container()                       # drawn first on the page: the picture is the answer
    with st.expander("Which sectors and stocks moved most", expanded=False):
        rows = render_who_is_affected(ctx)            # runs first (it feeds the stock choices), shown below the chart
    with chart_slot:
        render_levels(ctx, rows)


# ---------------------------------------------------------------------------
# Report tab
# ---------------------------------------------------------------------------

def render_report(art: dict, replay: dict | None, extras: dict | None = None) -> None:
    import mf_report

    st.write("A one-page summary as a single HTML file: the question, the coverage, the plain-words summary and sector table, the "
             "context chips, the scenario levels for the chosen subject, the headline read or the reason for standing aside, the scenarios "
             "with their reference bands, matched past events, what to watch, and the limits. Open it in a browser and print it, or save it as a PDF.")
    run_id = str(mf.summary_of(art).get("run_id") or "run")
    st.download_button("Download the one-page report", data=mf_report.build_report_html(art, replay, extras),
                       file_name=f"mirofish_{run_id}.html", mime="text/html", icon=":material/download:", key="report_download",
                       on_click="ignore")
    if replay:
        st.caption("The hindsight outcome is included and labelled as a single case.")


# ---------------------------------------------------------------------------
# Scorecard: validation verdict
# ---------------------------------------------------------------------------

def render_validation() -> None:
    st.markdown("**Event impact: does the ranking beat simple rules?**")
    report = imp.load_validation()
    if not report:
        st.caption("Not validated yet. The report docs/impact_validation.json has not been generated.")
        return
    kind = imp.verdict_kind(report)
    text = imp.verdict_text(report) or "The report has no verdict."
    if kind == "marginal":
        st.warning(f"**Verdict.** {text}. **{imp.MARGINAL_BADGE}.**", icon=":material/fact_check:")
        if imp.verdict_caveat(report):
            st.markdown(f"**Caveat.** {imp.verdict_caveat(report)}")
    else:
        (st.warning if kind in ("no_skill", "unclear") else st.success)(f"**Verdict.** {text}", icon=":material/fact_check:")
    bits = [f"{k.replace('_', ' ')}: {report[k]}" for k in ("generated_on", "n_events", "n_stocks") if report.get(k) is not None]
    hz = [h for h in mf.as_list(report.get("horizons")) if isinstance(h, (int, float))]
    if hz:
        bits.append("horizons: " + ", ".join(str(int(h)) for h in hz))
    if bits:
        st.caption(" | ".join(bits))
    line = imp.headline_sentence(report)
    if line:
        st.markdown(line)
    rows = imp.validation_rows(report)
    if rows:
        groups = list(dict.fromkeys(r["Group"] for r in rows))
        group = st.selectbox("Event group", groups, index=groups.index("ALL") if "ALL" in groups else 0, key="impact_val_group",
                             help="ALL pools every event type; the others are one event type each.") if len(groups) > 1 else groups[0]
        shown = [{k: v for k, v in r.items() if k != "Group"} for r in rows if r["Group"] == group]
        st.dataframe(shown, hide_index=True, width="stretch", alt="Validation measures with their ranges, for the ranking and the simple rules",
                     column_config={"Value": st.column_config.NumberColumn(format="%.3f"), "Low": st.column_config.NumberColumn(format="%.3f"),
                                    "High": st.column_config.NumberColumn(format="%.3f"),
                                    "Ahead of the simple rule": st.column_config.NumberColumn(format="%+.3f")})
        st.caption("Low and High are the plausible range across events. A rule that matches random shuffling shows no skill.")
    notes = imp.clean_lines(report.get("notes"))
    if notes:
        with st.expander("Notes on the validation"):
            st.markdown("\n".join(f"- {n}" for n in notes))
    render_exploratory(report)


def render_exploratory(report: dict) -> None:
    """The type-plus-direction run, kept apart from the verdict: it is not part of the pre-registered test."""
    ex = imp.exploratory_block(report)
    if not ex:
        return
    st.markdown("**Exploratory: type plus direction**")
    st.info("Exploratory, not part of the pre-registered test. It does not change the verdict above.", icon=":material/science:")
    bits = []
    if mf.num(ex.get("n_events")) is not None:
        bits.append(f"{int(ex['n_events'])} past events")
    if mf.num(ex.get("n_events_with_direction")) is not None:
        bits.append(f"{int(ex['n_events_with_direction'])} of them with a direction")
    if ex.get("would_pass_headline_rule") is not None:
        bits.append("would " + ("pass" if ex["would_pass_headline_rule"] else "not pass") + " the headline rule")
    if bits:
        st.caption(", ".join(bits) + ".")
    line = imp.headline_text(ex.get("headline"), "Exploratory result")
    if line:
        st.markdown(line)
    if ex.get("description"):
        st.caption(imp.clean(ex["description"]))
    rows = imp.validation_rows(ex)
    if rows:
        with st.expander("Exploratory rows (ALL event types)"):
            shown = [{k: v for k, v in r.items() if k != "Group"} for r in rows if r["Group"] == "ALL"] or \
                    [{k: v for k, v in r.items() if k != "Group"} for r in rows]
            st.dataframe(shown, hide_index=True, width="stretch", alt="Exploratory validation measures, type plus direction",
                         column_config={"Value": st.column_config.NumberColumn(format="%.3f"), "Low": st.column_config.NumberColumn(format="%.3f"),
                                        "High": st.column_config.NumberColumn(format="%.3f"),
                                        "Ahead of the simple rule": st.column_config.NumberColumn(format="%+.3f")})
