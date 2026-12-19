"""The three pages of the forecast section: Forecast, Replay a past event, Accuracy.

Helpers (data, chart, controls) live in mf_forecast_view.py; text in mf_forecast_text.py. Accuracy claims are read from the validation
numbers stored in the pack, never typed in.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

import mf_forecast_text as tx
import mf_event_charts as ec
import mf_explain as ex
import mf_trust_charts as tc
from mf_forecast_view import chart_options, fan_chart, horizon_control, is_mobile, subject_controls, trust_box, _dates, _show_chart


def footer(pack: dict) -> None:
    m = pack["meta"]
    st.caption(f"Data to the close of {m['as_of']}. {m['params'].get('n_paths', 1000)} simulated paths per subject, from past returns; the past may not repeat. "
               "Ranges show spread, not direction. Research prototype, not investment advice.")


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------

def render_forecast(pack: dict) -> None:
    st.caption("Simulated ranges for the index, a sector or a stock, from past market behaviour and the events scheduled ahead.")
    note = tx.stale_note(pack["meta"]["as_of"])
    if note:
        st.warning(note, icon=":material/schedule:")
    key = subject_controls(pack, "fc", ["index", "sector", "stock"])
    subjects = pack["subjects"].set_index("key")
    cap_h = int(pack["meta"]["horizon"])
    if key in subjects.index and "max_session" in subjects.columns and pd.notna(subjects.loc[key, "max_session"]):
        cap_h = min(cap_h, int(subjects.loc[key, "max_session"]))      # sector ranges are not shown beyond what they were tested for
    h = horizon_control("fc", cap_h)
    if key is None:
        st.info("No subjects in the forecast pack.")
        return
    if key not in subjects.index:
        st.info("That subject is not in the pack.")
        return
    s = subjects.loc[key].to_dict() | {"key": key}
    s_kind = s["kind"]
    fans = pack["fans"]
    fan = fans[(fans["key"] == key) & (fans["session"] <= h)].sort_values("session").copy()
    fan["date"] = fan["session"].map(_dates(pack))
    ev = pack["events"]
    ev_h = ev[ev["offset"] <= h] if len(ev) else ev
    phone = is_mobile()
    opts = chart_options(s_kind != "index", phone, h)
    all_hist = pack["history"][pack["history"]["key"] == key].sort_values("date")
    hist = all_hist.tail(opts["window"])
    lab = tx.pick_event_labels(ev_h, max_labels=2 if phone else 4, min_gap=6 if phone else 3) if len(ev_h) and opts["events"] else None
    compare = None
    if opts["compare"]:
        compare = pack["history"][pack["history"]["key"] == "index:NIFTY"].sort_values("date").tail(opts["window"])
    paths = None
    if opts["paths"]:
        paths = pack["paths"][(pack["paths"]["key"] == key) & (pack["paths"]["session"] <= h)].copy()
        paths["date"] = paths["session"].map(_dates(pack))
    top = tx.row_at(fans, key, h)
    name = s["name"]
    st.subheader(name)
    cap = f"Last close {tx.level(s['last_close'])} on {pd.Timestamp(s['last_date']).strftime('%d %b %Y')}"
    if s["kind"] != "index":
        cap += f" · moves about {s['beta']:.1f} times as much as the Nifty 50"
    st.caption(cap + (f" · typical yearly swing about {s['vol_today_ann'] * 100:.0f}%" if math.isfinite(s["vol_today_ann"]) else ""))
    alt_text = (f"Fan chart for {name}: after {tx.HORIZONS[h]} the median is {tx.level(s['last_close'] * (1 + top['p50']))} and half of simulated paths end between "
                f"{tx.level(s['last_close'] * (1 + top['p25']))} and {tx.level(s['last_close'] * (1 + top['p75']))}.")
    _show_chart(fan_chart(hist, fan, s["last_close"], paths, lab, height=300 if phone else 380, mode=opts["mode"], compare=compare, zoom=opts["zoom"]), alt_text)
    st.caption("Blue band: simulated range (darker is the middle half, lighter is nine in ten). Blue line: median. Dotted orange lines: scheduled events.")

    with st.container(border=True):
        st.markdown(tx.fan_sentence(name, s["kind"], s["last_close"], top, h))
        with st.container(horizontal=True):
            st.metric("Middle half", f"{tx.pct(top['p25'])} to {tx.pct(top['p75'])}", border=True, help="Half of the simulated paths end in this range.")
            st.metric("Nine in ten", f"{tx.pct(top['p05'])} to {tx.pct(top['p95'])}", border=True, help="Nine in ten simulated paths end in this range.")
            if s["kind"] != "index" and math.isfinite(top.get("rel_p25", math.nan)):
                st.metric("Vs Nifty 50, middle half", f"{tx.pp(top['rel_p25'])} to {tx.pp(top['rel_p75'])} pts", border=True,
                          help="The gap to the Nifty 50 in percentage points: a spread, not a call on which does better.")
    trust_box(s, h, ev_h)
    render_scenarios(pack, h, key)

    with st.expander("Numbers for a week, a month and three months"):
        st.dataframe(tx.horizon_table(fans, key, s["last_close"], s["kind"] != "index", s["kind"]), hide_index=True)
    with st.expander(f"Scheduled in this window ({len(ev_h)} busy days)"):
        render_schedule(pack, h)
    st.caption("How the ranges are made, and what they leave out: see the About page.")
    footer(pack)


def render_about(pack: dict) -> None:
    with st.container(border=True):
        st.markdown("**What it is.** A research tool that shows how far the Nifty 50, a sector or a stock could move by a chosen day, "
                    "allowing for the scheduled events in between.")
    with st.container(border=True):
        st.markdown(":blue[:material/account_tree:] **From prices to a range**")
        st.graphviz_chart(ex.pipeline_dot(), width="stretch")
        st.caption("Each step uses only data available on the day. The step 6 log cannot be edited, so the step 7 score is honest.")
    with st.container(border=True):
        st.markdown(":blue[:material/stacked_line_chart:] **Many possible paths make one range**")
        ch = ex.paths_chart(pack)
        if ch is not None:
            _show_chart(ch, "A few simulated Nifty 50 paths in grey over the middle-half range (dark band) and nine-in-ten range (light band)")
        st.caption("Grey: a few simulated paths. Dark band: the middle half of all paths; light band: nine in ten.")
    with st.container(border=True):
        st.markdown(":blue[:material/open_in_full:] **Ranges grow with time, and stocks swing more than the index**")
        ch = ex.width_chart(pack)
        if ch is not None:
            _show_chart(ch, "Width of the nine-in-ten range by trading days ahead for the Nifty 50, the typical sector and the typical stock")
    with st.container(border=True):
        st.markdown(":blue[:material/event:] **Scheduled days get a bigger or smaller range**")
        ch = ex.multiplier_chart(pack)
        if ch is not None:
            _show_chart(ch, "Next scheduled days and how many times a normal day's move the model allows on each, against 1.0")
        st.caption("Orange: a bigger move than a normal day; blue: a quieter one. Each size comes from how the Nifty moved on similar past days.")
    with st.container(border=True):
        st.markdown(":blue[:material/hub:] **Stocks and sectors follow the index paths**")
        st.graphviz_chart(ex.stock_dot())
        st.caption("So a stock's range always agrees with the Nifty's range on the same day.")
    with st.expander("What this does not include"):
        st.markdown(
            "- **Earnings dates, company news and sudden jumps.** A stock can move far outside its range on a surprise.\n"
            "- **Splits and bonus issues**, which can distort a stock's history.\n"
            "- **Companies no longer listed.** Only companies listed today are in the history, which flatters stock results.\n"
            "- **Less-traded stocks.** Tests used the Nifty 50 and liquid stocks.\n"
            "- **Shocks the data has never seen.** The past may not repeat.")
    _live_record(pack)
    footer(pack)


@st.cache_data(show_spinner=False)
def _effects(as_of: str, h: int, key: str, _state: pd.DataFrame, _events: pd.DataFrame, _meta: dict, _members: pd.DataFrame | None = None) -> pd.DataFrame:
    from mirofish.forecast import scenario

    return scenario.event_effects(_state, as_of, h, _events, _meta, _members, key)


def render_scenarios(pack: dict, h: int, key: str = "index:NIFTY") -> None:
    """The range of the Nifty, a sector or a stock re-run with chosen scheduled event days switched on or off, plus each day's own effect."""
    from mirofish.forecast import scenario

    state, ev, meta = pack.get("nifty_state"), pack.get("events"), pack["meta"]
    members = pack.get("member_state")
    is_member = not key.startswith("index:")
    if state is None or len(state) == 0 or ev is None or len(ev) == 0:
        return
    if is_member and (members is None or len(members) == 0 or key not in set(members["key"])):
        return
    ev_h = ev[ev["offset"] <= h].sort_values("offset")
    if ev_h.empty:
        return
    labels = {pd.Timestamp(r["date"]).strftime("%Y-%m-%d"): f"{pd.Timestamp(r['date']).strftime('%a %d %b')} · {r['title']}" for _, r in ev_h.iterrows()}
    biggest = ev_h.sort_values("mult", ascending=False)["date"].iloc[0]
    st.session_state.setdefault("sc_pick", [pd.Timestamp(biggest).strftime("%Y-%m-%d")])
    st.session_state["sc_pick"] = [k for k in st.session_state["sc_pick"] if k in labels]      # the window changes with the horizon
    with st.container(border=True):
        st.markdown(":blue[:material/compare_arrows:] **What if: with and without scheduled events**")
        st.caption("The same simulation re-run with only the event days you pick switched on.")
        pick = st.multiselect("Events to include", list(labels), key="sc_pick", format_func=labels.get, help="Combine as many event days as you like.")
        dates = _dates(pack)
        mem, mkey = (members, key) if is_member else (None, None)
        q = scenario.compare(state, meta["as_of"], h, ev, pick, meta, mem, mkey)
        shock_dates: list[str] = []
        with st.expander("Add a shock nobody scheduled (your assumption)"):
            st.caption("A what-if, not a forecast: one extra day with bigger moves, such as a surprise policy move.")
            use = st.checkbox("Include a shock in the chosen-events range", key="sc_shock")
            day = st.number_input("On session", 1, h, min(3, h), key="sc_shock_day", help="1 is the next trading day.")
            size = st.slider("How many times a normal day's move", 1.5, 6.0, 3.0, 0.5, key="sc_shock_size")
            if use and int(day) in dates:
                row = {"offset": int(day), "date": pd.Timestamp(dates[int(day)]), "title": "Shock (your assumption)", "mult": float(size)}
                ev_run = pd.concat([ev[ev["offset"] != int(day)][["offset", "date", "title", "mult"]], pd.DataFrame([row])], ignore_index=True)
                shock_dates = [pd.Timestamp(dates[int(day)]).strftime("%Y-%m-%d")]
                q["picked"] = scenario.runner(mem, mkey)(state, meta["as_of"], h, ev_run, list(pick) + shock_dates, meta)
        subj = pack["subjects"].set_index("key").loc[key]
        last, name = float(subj["last_close"]), str(subj["name"])
        ch = ec.scenario_chart(q["none"], q["picked"], dates, last, [pd.Timestamp(k) for k in list(pick) + shock_dates], hist=ec.recent(pack, key))
        if ch is not None:
            _show_chart(ch, f"{name} nine-in-ten range with no scheduled events versus with the chosen event days, with the chosen days marked")
        st.markdown("**Chance of crossing a level**")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            move = st.number_input("Change from the last close (%)", -50.0, 50.0, 2.0, 0.5, key="sc_level", help="Positive tests for being above, negative for being below.")
        keep: list = []
        run_fn = scenario.runner(mem, mkey)
        run_fn(state, meta["as_of"], h, ev, [], meta, keep)
        picked_ev, picked_pick = (ev_run, list(pick) + shock_dates) if shock_dates else (ev, list(pick))
        run_fn(state, meta["as_of"], h, picked_ev, picked_pick, meta, keep)
        above = move >= 0
        p_none, p_pick = (scenario.prob_beyond(r, h, move / 100.0, above) for r in keep)
        word = "above" if above else "below"
        st.caption(f"Chance of finishing {word} {move:+.1f}% ({tx.level(last * (1 + move / 100.0))}) after {h} sessions: "
                   f"**{p_none * 100:.0f}%** with no scheduled events, **{p_pick * 100:.0f}%** with the chosen events (share of simulated paths).")
        none, got, full = (scenario.summary_numbers(q[k], h) for k in ("none", "picked", "all"))
        with st.container(horizontal=True):
            st.metric("Nine in ten, no events", f"{tx.pct(none['p05'])} to {tx.pct(none['p95'])}", border=True)
            st.metric("With chosen events", f"{tx.pct(got['p05'])} to {tx.pct(got['p95'])}", border=True,
                      delta=f"{(got['width90'] / none['width90'] - 1) * 100:+.1f}% wider", delta_color="off")
            st.metric("With every event", f"{tx.pct(full['p05'])} to {tx.pct(full['p95'])}", border=True,
                      delta=f"{(full['width90'] / none['width90'] - 1) * 100:+.1f}% wider", delta_color="off")
        eff = _effects(meta["as_of"], h, key, state, ev, meta, members if is_member else None)
        ch2 = ec.effects_chart(eff)
        if ch2 is not None:
            st.markdown("**Which event day adds the most width**")
            _show_chart(ch2, "How much wider the nine-in-ten range is at the chosen horizon when only that event day is switched on")
        if is_member:
            st.caption("Event days reach a stock or sector through the Nifty; company or sector news (earnings, a sector ruling) is not included.")
        st.caption("Ordinary surprises are in the ranges; a one-off shock is not, unless you add one above.")


def render_schedule(pack: dict, h: int) -> None:
    ev, cal = pack["events"], pack["calendar"]
    if ev is None or ev.empty:
        st.caption("No scheduled events in this window.")
        return
    e = ev[ev["offset"] <= h].copy()
    e["Typical effect"] = e["mult"].map(tx.swing_text)
    e["Date"] = pd.to_datetime(e["date"]).dt.strftime("%a %d %b")
    st.caption("Days with major releases. The effect is on swing size, learned from similar past days.")
    st.dataframe(e[["Date", "title", "Typical effect"]].rename(columns={"title": "What lands"}), hide_index=True)
    if cal is not None and len(cal):
        c = cal[pd.to_datetime(cal["reaction_date"]) <= pd.to_datetime(e["date"]).max()].copy()
        c["When (IST)"] = pd.to_datetime(c["event_ist"]).dt.strftime("%a %d %b %H:%M")
        c["Market expectation"] = c["forecast"].map(lambda v: "" if pd.isna(v) else f"{v:g}")
        c["Previous"] = c["previous"].map(lambda v: "" if pd.isna(v) else f"{v:g}")
        st.caption("The individual releases. Market expectation is the published consensus, not our estimate.")
        st.dataframe(c[["When (IST)", "country", "event_name", "Market expectation", "Previous"]].rename(columns={"country": "Country", "event_name": "Event"}), hide_index=True)


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

def render_replay(pack: dict) -> None:
    st.caption("Each range was built with only what was known before the event; the orange line is what happened next.")
    re_ev, re_fans, re_hist = pack["replay_events"], pack["replay_fans"], pack["replay_history"]
    if re_ev is None or re_ev.empty or re_fans is None or re_fans.empty:
        st.info("This pack has no replays. Build it with scripts/build_forecast_pack.py without --no-replays.")
        return
    titles = dict(zip(re_ev["event_id"], re_ev["title"]))
    st.session_state.setdefault("rp_event", re_ev["event_id"].iloc[0])
    if st.session_state["rp_event"] not in titles:
        st.session_state["rp_event"] = re_ev["event_id"].iloc[0]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        eid = st.selectbox("Past event", list(titles), key="rp_event", format_func=titles.get)
    have = pack["subjects"][pack["subjects"]["key"].isin(set(re_fans["key"]))]
    key = subject_controls(pack, "rp", ["index", "sector", "stock"], restrict=have)
    h = horizon_control("rp", int(pack["meta"]["horizon"]))
    ev = re_ev[re_ev["event_id"] == eid].iloc[0]
    f = re_fans[(re_fans["event_id"] == eid) & (re_fans["key"] == key)].sort_values("session")
    hh = re_hist[(re_hist["event_id"] == eid) & (re_hist["key"] == key)].sort_values("date")
    if f.empty or hh.empty:
        st.info("This subject has no replay for that event (not enough price history at the time).")
        return
    as_of = pd.Timestamp(ev["as_of"])
    pre = hh[hh["date"] <= as_of]
    post = hh[hh["date"] > as_of].iloc[: int(f["session"].max())]
    last_close = float(pre["close"].iloc[-1])
    fan = f[f["session"] <= h].copy()
    post_dates = list(post["date"])
    fan["date"] = [post_dates[i - 1] if i - 1 < len(post_dates) else pd.Timestamp(as_of) + pd.offsets.BDay(i) for i in fan["session"]]
    realized = post.iloc[:h][[c for c in ("date", "open", "high", "low", "close") if c in post]]
    subs = pack["subjects"].set_index("key")
    name, kind = subs.loc[key, "name"], subs.loc[key, "kind"]
    st.subheader(name)
    st.caption(f"{ev['title']} · range built with data to {as_of.strftime('%d %b %Y')}, the close before the event")
    row = tx.row_at(f, key, h) if h in set(f["session"]) else None
    _show_chart(fan_chart(pre.tail(60), fan, last_close, None, None, realized, pd.Timestamp(ev["event_date"])),
                f"Replay for {name}: the range built before {ev['title']} with the actual path overlaid in orange.")
    if row is not None and len(realized) >= h:
        _, sentence = tx.replay_outcome(row, float(f.sort_values("session").iloc[h - 1]["realized"]))
        with st.container(border=True):
            st.markdown(f":blue[:material/insights:] {sentence}")
    elif row is not None:
        st.caption(f"Only {len(realized)} of {h} sessions have passed, so this outcome is not final; the orange line shows what has happened so far.")
    line = tx.hit_rate_sentence(pack["meta"].get("replay_hit_rates", {}), kind, h)
    if line:
        st.caption(line)
    with st.expander("How did every replayed event do for this subject?"):
        rows = []
        mine = re_fans[re_fans["key"] == key]
        for _, e in re_ev.iterrows():
            g = mine[mine["event_id"] == e["event_id"]].sort_values("session")
            if len(g) >= h and pd.notna(g.iloc[h - 1]["realized"]):
                r = g.iloc[h - 1]
                band, _ = tx.replay_outcome(r, float(r["realized"]))
                rows.append({"Event": e["title"], "Outcome": tx.pct(float(r["realized"])), "Median was": tx.pct(float(r["p50"])), "Where it fell": band})
        st.dataframe(pd.DataFrame(rows), hide_index=True) if rows else st.caption("No finished replays for this horizon yet.")
    footer(pack)


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------

def _cal_rows(v: dict, kind: str) -> pd.DataFrame:
    rows = []
    for h, lab in ((1, "1 day"), (5, "1 week"), (21, "1 month"), (63, "3 months")):
        r = (v.get("calibration") or {}).get(str(h), {}).get(kind)
        if r:
            sk = r.get("skill_vs_normal")
            rows.append({"Horizon": lab, "Overlapping outcomes": r["n"], "Inside the middle half (ideal about 50%)": f"{r['coverage_50'] * 100:.0f}%",
                         "Inside nine in ten (ideal about 90%)": f"{r['coverage_90'] * 100:.0f}%",
                         "Improvement over a simple spread estimate": tx.pct(sk) if sk is not None else "n/a", "Passed our rule": "yes" if r["pass"] else "no"})
    return pd.DataFrame(rows)


def _event_size_table(pack: dict) -> None:
    """Which releases came with bigger Nifty moves than a normal day, by family and group. Size only, never direction."""
    e = pack.get("event_effects")
    if e is None or e.empty:
        return
    fam = e[~e["pool"]]
    n_distinct, n_all = int(fam["distinct"].sum()), len(fam)
    with st.container(border=True):
        st.markdown(":blue[:material/bar_chart:] **Which events came with bigger Nifty moves**")
        st.caption(f"The Nifty's move after each release as a multiple of a normal day (1.00 is normal). {n_distinct} of {n_all} types sit wholly above 1.00; "
                   "with this many tested, a few would by chance.")
        ch = tc.forest_chart(e)
        if ch is not None:
            _show_chart(ch, "Each release type's move on reacting sessions as a multiple of a normal day, with its interval, against 1.0")
            if n_all > 16:
                st.caption(f"The chart shows the 16 release types with the largest ratios; all {n_all} are in the table below.")
        show = e.sort_values(["pool", "ratio"], ascending=[False, False])
        t = pd.DataFrame({"Release": show["label"], "Region": show["origin"].where(~show["pool"], "Group"), "Sessions": show["n"],
                          "Times a normal day": show["ratio"].map(lambda v: f"{v:.2f}"),
                          "Interval": [f"{a:.2f} to {b:.2f}" for a, b in zip(show["ci_low"], show["ci_high"])],
                          "Reliably bigger": show["distinct"].map({True: "yes", False: "no"})})
        with st.expander("Show the numbers"):
            st.dataframe(t, hide_index=True)


def _ledger_summary() -> dict | None:
    """The live record's summary (data/ledger/forecast_summary.json), or None before the first stamp or when the file is unreadable."""
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "data" / "ledger" / "forecast_summary.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _live_record(pack: dict) -> None:
    """Forecasts frozen before their outcome and scored afterwards: the evidence that cannot be fitted to the past."""
    s = _ledger_summary()
    if not s or not s.get("entries"):
        return
    with st.container(border=True):
        st.markdown(":green[:material/verified:] **Live record: forecasts frozen before the outcome, scored after**")
        st.caption("Ranges are locked in an uneditable log before the result is known, so this test cannot be fitted to the past. "
                   "Scores show once a group has " + str(s.get("min_cell", 30)) + " or more results.")
        a, b, c, d = st.columns(4)
        a.metric("Forecasts frozen", f"{s['entries']:,}")
        b.metric("Days stamped", len(s.get("stamps", [])))
        c.metric("Scored so far", f"{s.get('resolved', 0):,}")
        d.metric("Log intact", "yes" if s.get("verified") else "NO")
        sd = pack.get("session_dates")
        if sd is not None and s.get("first_stamp"):
            ch = tc.maturity_chart(s["first_stamp"], sd)
            if ch is not None:
                st.markdown("**When the first results arrive**")
                _show_chart(ch, "Timeline from the day the first forecasts were frozen to the day each horizon can first be scored")
        ready = {k: v for k, v in (s.get("cells") or {}).items() if v.get("ready")}
        for h, lab in ((1, "1 day"), (5, "1 week"), (21, "1 month"), (63, "3 months")):
            ch = tc.live_chart((s.get("timeline") or {}).get(f"index|{h}", []))
            if ch is not None and f"index|{h}" in ready:
                st.markdown(f"**Nifty 50 index, {lab}: share of scored forecasts inside the range**")
                _show_chart(ch, f"Running share of scored {lab} index forecasts inside the middle-half and wide ranges against the ideal 50% and 90%")
        if ready:
            rows = [{"Group": k.replace("|", ", horizon "), "Scored": v["n"], "Inside middle half": f"{v['coverage_50'] * 100:.0f}%", "Inside nine in ten": f"{v['coverage_90'] * 100:.0f}%",
                     "Better than plain spread": f"{v['skill_vs_normal63'] * 100:+.1f}%" if "skill_vs_normal63" in v else "n/a"} for k, v in ready.items()]
            with st.expander("Show the numbers"):
                st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.caption("No group has enough scored results yet, so no live accuracy is shown.")


def render_accuracy(pack: dict) -> None:
    v = pack["meta"].get("validation") or {}
    cs = tx.calibration_summary(v)
    st.caption("How well the ranges matched what happened, using only data from before each date.")
    ee_ = pack.get("event_effects")
    nd, nt = (int(ee_[~ee_["pool"]]["distinct"].sum()), int((~ee_["pool"]).sum())) if ee_ is not None and len(ee_) else (None, None)
    icons = {"ok": ":green[:material/check_circle:]", "mixed": ":orange[:material/rule:]", "none": ":red[:material/cancel:]", "wait": ":blue[:material/hourglass_top:]"}
    with st.container(border=True):
        st.markdown("**The short version**")
        for status, head, det in tx.trust_verdict(v, _ledger_summary(), nd, nt):
            st.markdown(f"{icons[status]} **{head}.** {det}")
    with st.container(border=True):
        st.markdown(":blue[:material/account_tree:] **How every test was run**")
        st.graphviz_chart(ex.test_dot(), width="stretch")
    if "stock" in cs or "index" in cs:
        c50 = [x for k in ("stock", "index") if k in cs for x in cs[k]["c50"]]
        c90 = [x for k in ("stock", "index") if k in cs for x in cs[k]["c90"]]
        scope = []
        if cs.get("n_stocks") and cs.get("n_dates"):
            scope.append(f"{cs['n_stocks']} liquid stocks on {cs['n_dates']} dates since 2020")
        if cs.get("index_dates"):
            scope.append(f"the Nifty 50 index on {cs['index_dates']} dates since 2019")
        with st.container(border=True):
            st.markdown(":blue[:material/fact_check:] **Ranges were about right overall, but not steady across periods**")
            st.caption(f"Tested on {' and '.join(scope) or 'past outcomes'}. The middle-half range held {tx.span((min(c50), max(c50)))} of outcomes (ideal about 50%), "
                       f"the wide range {tx.span((min(c90), max(c90)))} (ideal about 90%). The green dashed line is ideal.")
            c90, c50 = tc.coverage_chart(v, "coverage_90", phone=is_mobile()), tc.coverage_chart(v, "coverage_50", phone=is_mobile())
            if c90 is not None and c50 is not None:
                st.markdown("**Wide range (nine in ten should land inside)**")
                _show_chart(c90, "Share of past outcomes inside the wide range by horizon for the index, stocks and sectors, against the ideal 90%")
                st.markdown("**Middle-half range (half should land inside)**")
                _show_chart(c50, "Share of past outcomes inside the middle-half range by horizon, against the ideal 50%")
            st.caption("Watch-outs: the three-month index range was too narrow in 2019-2022 and a little too wide since 2023. Stock results use only companies still listed today, "
                       "which flatters them. Overlapping test windows make the counts look more certain than they are.")
            idx = v.get("index_calibration") or {}
            t = _cal_rows(v, "stock")
            with st.expander("Show the numbers"):
                if len(t):
                    st.markdown("Stocks")
                    st.dataframe(t, hide_index=True)
                if idx:
                    rows = [{"Horizon": lab, "Inside the middle half (ideal about 50%)": f"{idx[str(h)]['coverage_50'] * 100:.0f}%",
                             "Inside nine in ten (ideal about 90%)": f"{idx[str(h)]['coverage_90'] * 100:.0f}%",
                             "Improvement over a simple spread estimate": tx.pct(idx[str(h)].get("skill_vs_normal", math.nan))}
                            for h, lab in ((1, "1 day"), (5, "1 week"), (21, "1 month"), (63, "3 months")) if str(h) in idx]
                    st.markdown("**Nifty 50 index**")
                    st.dataframe(pd.DataFrame(rows), hide_index=True)
    _live_record(pack)
    brows = tx.baseline_rows(v)
    if brows:
        with st.container(border=True):
            st.markdown(":blue[:material/balance:] **Compared with standard methods, the index range has little or no edge**")
            ch = tc.skill_chart(v)
            if ch is not None:
                _show_chart(ch, "Bars show how much better or worse the index range scored than three benchmarks, by horizon, over all dates and since 2023")
            st.caption("Above zero means our range scored better on the same dates. The gaps are small and within chance.")
            with st.expander("Show the numbers"):
                st.dataframe(pd.DataFrame(brows), hide_index=True)
    sec = cs.get("sector", {}).get("rows", {})
    with st.container(border=True):
        st.markdown(":orange[:material/warning:] **Sector ranges are only roughly right, and too narrow beyond a week**")
        ch = ex.sector_chart(v)
        if ch is not None:
            _show_chart(ch, "Share of sector outcomes inside each range by horizon, solid, against the ideal, dashed")
        parts = [f"at {lab} the middle half held {sec[h]['coverage_50'] * 100:.0f}%" for h, lab in ((21, "a month"), (63, "three months")) if h in sec]
        st.caption("Solid lines below the dashed ideal mean the range is too narrow" + (" (" + ", ".join(parts) + ")" if parts else "") + ".")
        t = _cal_rows(v, "sector")
        if len(t):
            with st.expander("Show the numbers"):
                st.dataframe(t, hide_index=True)
    with st.container(border=True):
        st.markdown(":red[:material/cancel:] **No evidence that events predict direction, or which stocks will beat the Nifty 50**")
        ch = ex.evidence_chart(v)
        if ch is not None:
            _show_chart(ch, "Strength of evidence that past events help pick which stocks beat the Nifty 50, by horizon and period, against the level of 2 needed to pass")
        st.caption("To pass, a bar had to clear the green line in both periods. None of these differs reliably from zero. "
                   "The same test does find a planted effect in made-up data.")
        ratio = v.get("event_day_ratio")
        if ratio:
            st.caption(f"What does hold: days with scheduled events had about {abs(ratio - 1) * 100:.0f}% larger Nifty moves, so the range widens on them.")
        f = ex.evidence_frame(v)
        if len(f):
            with st.expander("Show the numbers"):
                st.dataframe(f.rename(columns={"Evidence": "Strength of evidence (needs 2 or more)"}), hide_index=True)
    _event_size_table(pack)
    with st.container(border=True):
        st.markdown(":blue[:material/public:] **One global cue is used, for the first day only**")
        st.caption("The last S&P 500 session tends to carry into India's next open, so the first day's range leans slightly that way. "
                   "It passed for the first day only and is not yet confirmed on new data. India VIX and market-mood cues did not pass and are not used.")
    rates = pack["meta"].get("replay_hit_rates") or {}
    if rates:
        with st.container(border=True):
            st.markdown(":blue[:material/history:] **Replays of past events (illustrations, not a test)**")
            ch = ex.replay_chart(rates)
            if ch is not None:
                _show_chart(ch, "Share of replayed outcomes inside the middle-half and nine-in-ten ranges for the Nifty, sectors and stocks, against the ideal")
            st.caption("The events were picked for being large and are few, so this illustrates rather than tests.")
    with st.expander("What we do not claim"):
        st.markdown("- Which direction any stock, sector or the index will take.\n- That an event will move one stock more than another.\n"
                    "- That the ranges are tight: they are honest about how wide outcomes tend to be.\n"
                    "- That less-traded stocks behave like the ones we tested.")
    footer(pack)
