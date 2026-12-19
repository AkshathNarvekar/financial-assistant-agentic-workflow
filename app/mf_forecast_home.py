"""Today and Events pages: what the Indian market looks like now, what is scheduled, and what past releases did.

Everything shown here describes the past or the present; the forecast itself is on the Explore page. Tables come from the pack
(regime, calendar, reactions, sector_reactions, neighbors, event_effects).
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

import mf_forecast_text as tx
import mf_event_charts as ec
import mf_trust_charts as tc
from mf_forecast_pages import footer, render_replay
from mf_forecast_view import VIEW_ACCURACY, VIEW_TESTDATE, VIEW_EVENTS, VIEW_FORECAST, _dates, _goto, _show_chart, fan_chart, is_mobile
from mirofish.forecast import families_meta as fm

REGIME_WORDS = {"Calm": "Calmer than usual", "Normal": "About normal", "Stressed": "More turbulent than usual", "Unknown": "Not enough history"}


def _has(pack: dict, name: str) -> bool:
    t = pack.get(name)
    return t is not None and len(t) > 0


def _num(v, fmt: str = "{:.1f}") -> str:
    return fmt.format(v) if v is not None and isinstance(v, (int, float)) and math.isfinite(v) else "n/a"


def _signed(v: float) -> str:
    return "n/a" if v is None or not math.isfinite(v) else f"{v * 100:+.1f}%"


def _intro() -> None:
    with st.popover("How to use this", icon=":material/help:"):
        st.markdown("1. **Today**: the Nifty 50's range for the next week and what is coming.\n"
                    "2. **Calendar**: each scheduled release and what happened after similar ones.\n"
                    "3. **Explore**: the range for the Nifty 50, a sector or a stock.\n"
                    "4. **Trust**: how well the ranges matched reality.")


def _scoreboard(pack: dict) -> None:
    """One strip answering 'can I trust this': the frozen live record and the one-line validation, all read from data."""
    from mf_forecast_pages import _ledger_summary

    v = pack["meta"].get("validation") or {}
    led = _ledger_summary()
    lines = []
    if led and led.get("entries"):
        sd = pack.get("session_dates")
        due = ""
        if sd is not None and led.get("first_stamp") and not led.get("resolved"):
            r = sd[sd["session"] == 1]
            if len(r):
                due = f"; the first results are due {pd.Timestamp(r['date'].iloc[0]).strftime('%d %b')}"
        lines.append(f":blue[:material/verified:] **Live record:** {led['entries']:,} forecasts frozen before their outcome, {int(led.get('resolved', 0)):,} scored so far{due}.")
    rows = tx.trust_verdict(v, None)
    if rows:
        lines.append(f":orange[:material/rule:] **Tested on the past:** {rows[0][1].lower()}; no proven edge over standard methods.")
    if lines:
        with st.container(border=True):
            for ln in lines:
                st.markdown(ln)
            st.button("See the evidence", icon=":material/fact_check:", key="today_trust", on_click=_goto, args=(VIEW_ACCURACY,))


# ---------------------------------------------------------------------------
# Today
# ---------------------------------------------------------------------------

def render_today(pack: dict) -> None:
    note = tx.stale_note(pack["meta"]["as_of"])
    if note:
        st.warning(note, icon=":material/schedule:")
    reg = pack["regime"].iloc[0].to_dict() if _has(pack, "regime") else {}
    fans = pack["fans"]
    subs = pack["subjects"].set_index("key")
    nifty = subs.loc["index:NIFTY"]
    phone = is_mobile()
    head, tip = st.columns([5, 2], vertical_alignment="center")
    head.subheader("Nifty 50, next week")
    with tip:
        _intro()
    top = tx.row_at(fans, "index:NIFTY", 5) if (fans["key"] == "index:NIFTY").any() else None
    if top is not None:
        with st.container(border=True):
            if not phone:
                st.markdown(tx.fan_sentence("The Nifty 50", "index", nifty["last_close"], top, 5))
            else:
                st.caption("Simulated range for the next 5 trading days.")
            with st.container(horizontal=True):
                st.metric("Middle half", f"{tx.pct(top['p25'])} to {tx.pct(top['p75'])}", border=True, help="Half of the simulated paths end in this range.")
                st.metric("Nine in ten", f"{tx.pct(top['p05'])} to {tx.pct(top['p95'])}", border=True, help="Nine in ten simulated paths end in this range.")
    f = fans[(fans["key"] == "index:NIFTY") & (fans["session"] <= 5)].sort_values("session").copy()      # same week the sentence describes
    f["date"] = f["session"].map(_dates(pack))
    hist = pack["history"][pack["history"]["key"] == "index:NIFTY"].sort_values("date").tail(40)
    _show_chart(fan_chart(hist, f, nifty["last_close"], None, None, height=260 if phone else 320),
                "Nifty 50 recent price and the simulated range for the next five sessions.")
    _scoreboard(pack)
    st.button("Explore other horizons, sectors and stocks", icon=":material/arrow_forward:", key="today_explore", on_click=_goto, args=(VIEW_FORECAST,))

    st.subheader("The market now")
    with st.container(horizontal=True):
        st.metric("Nifty 50", tx.level(nifty["last_close"]), border=True, help=f"Close on {pd.Timestamp(nifty['last_date']).strftime('%d %b %Y')}.")
        if reg:
            st.metric("Recent turbulence", REGIME_WORDS.get(reg.get("label", "Unknown")), border=True,
                      help="The Nifty's swings over the last three months compared with the last five years.")
            st.metric("Past month", _signed(reg.get("ret21", math.nan)), border=True, help="The Nifty's change over the last 21 sessions.")
            if "india_vix" in reg:
                st.metric("India VIX", _num(reg["india_vix"]), border=True, help="The market's own measure of expected swings over the next month.")
    if reg and "us_session_return" in reg and math.isfinite(reg["us_session_return"]):
        d = pd.Timestamp(reg["us_session_date"]).strftime("%d %b") if pd.notna(reg.get("us_session_date")) else "the last session"
        st.caption(f"Global cue: the S&P 500 moved {_signed(reg['us_session_return'])} on {d}, so the first day's range leans slightly that way.")

    st.subheader("Coming up")
    cal = pack.get("calendar")
    if cal is None or cal.empty:
        st.caption("No major releases are scheduled in the window.")
    else:
        from mirofish.forecast import reactions

        from mirofish.events import situations as sit

        c = reactions.india_first_order(cal)
        major = c[[fm.info(f)["is_india"] or sit.family_weight(f) >= 2.0 for f in c["family"]]]      # Indian releases always; US ones only the major ones
        c = _upcoming(major if len(major) else c, pack["meta"]["as_of"]).head(6)
        for i, r in c.iterrows():
            info = fm.info(r["family"])
            with st.container(border=True):
                left, right = st.columns([5, 2], vertical_alignment="center")
                left.markdown(f"**{info['label']}** · {pd.Timestamp(r['event_ist']).strftime('%a %d %b, %H:%M')} IST")
                left.caption(f"{info['group_label']}" + (f" · {info['why']}" if info["why"] else ""))
                right.button("Details", key=f"today_ev_{i}", on_click=_open_event, args=(r["family"], pd.Timestamp(r["reaction_date"])))
        st.button("See the full calendar", key="today_cal", on_click=_goto, args=(VIEW_EVENTS,))
    footer(pack)


def _upcoming(c: pd.DataFrame, as_of, limit: int | None = 3) -> pd.DataFrame:
    """Releases that react after the pack date, one row per release family (the soonest), in the incoming order."""
    c = c[pd.to_datetime(c["reaction_date"]) > pd.Timestamp(as_of).normalize()]
    c = c.drop_duplicates(["family", "reaction_date"] if limit is None else "family")
    if limit is None:
        india = pd.Series([fm.info(f)["is_india"] for f in c["family"]], index=c.index)
        return pd.concat([c[india], c[~india]])      # Indian releases first, each group in date order
    india = pd.Series([fm.info(f)["is_india"] for f in c["family"]], index=c.index)
    return pd.concat([c[india].head(limit), c[~india].head(limit)]).sort_values("event_ist")      # up to three Indian and three US, by date


def _open_event(family: str, date: pd.Timestamp) -> None:
    st.session_state["ev_mode"] = "Upcoming"
    st.session_state["ev_pick"] = _event_key(family, date)
    _goto(VIEW_EVENTS)


def send_to_testdate(keys: list[str], sim_dates: set[str]) -> None:
    """Open Test a date with these calendar events switched on ("Scheduled events I pick") and the date set to the last of them.
    Only days inside the simulated window can be picked there, so the rest are dropped."""
    days = sorted({k.split("|", 1)[0] for k in keys} & set(sim_dates))
    if not days:
        st.session_state["ev_multi_note"] = "None of those events falls inside the simulated window (about three months), so there is nothing to test."
        return
    st.session_state.pop("ev_multi_note", None)
    st.session_state["td_what"] = "Scheduled events I pick"
    st.session_state["td_pick"] = days
    st.session_state["td_date"] = pd.Timestamp(days[-1]).date()
    st.session_state.pop("td_shown", None)          # show the result straight away, no need to press Check results
    _goto(VIEW_TESTDATE)


def _event_key(family: str, date: pd.Timestamp) -> str:
    return f"{pd.Timestamp(date).strftime('%Y-%m-%d')}|{family}"


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def render_events(pack: dict) -> None:
    st.caption("Scheduled releases that move Indian markets: Indian ones first, then US ones that spill over.")
    st.session_state.setdefault("ev_mode", "Upcoming")
    mode = st.segmented_control("Show", ["Upcoming", "Past events"], key="ev_mode", required=True,
                                help="Past events replays a range built before the event against what actually happened.")
    if mode == "Past events":
        render_replay(pack)
        return
    st.button("Test a date or an event", icon=":material/science:", key="open_td", on_click=_goto, args=(VIEW_TESTDATE,),
              help="Pick any date and what happens that day, then see the range.")
    cal = pack.get("calendar")
    if cal is None or cal.empty:
        st.info("No major releases are scheduled in the window.")
        footer(pack)
        return
    from mirofish.forecast import reactions

    c = _upcoming(reactions.india_first_order(cal), pack["meta"]["as_of"], limit=None)
    c["origin"] = [fm.info(f)["origin_label"] for f in c["family"]]
    pick_origin = st.segmented_control("Where from", ["All", "India", "US"], key="ev_origin", default="All")
    if pick_origin in ("India", "US"):
        c = c[c["origin"] == pick_origin]
    if c.empty:
        st.info("Nothing upcoming from that region in the window.")
        return
    c["key"] = [_event_key(r["family"], r["reaction_date"]) for _, r in c.iterrows()]
    c = c.reset_index(drop=True)
    labels = {r["key"]: f"{pd.Timestamp(r['reaction_date']).strftime('%a %d %b')} · {fm.info(r['family'])['label']}" for _, r in c.iterrows()}
    if st.session_state.get("ev_pick") not in labels:
        st.session_state["ev_pick"] = c["key"].iloc[0]
    keys = list(c["key"])

    def _table_pick() -> None:
        rows = st.session_state.get("ev_table", {}).get("selection", {}).get("rows", [])
        if rows and rows[0] < len(keys):
            st.session_state["ev_pick"] = keys[rows[0]]

    st.caption("Click a row, or pick an event below.")
    st.dataframe(_calendar_table(c), hide_index=True, on_select=_table_pick, selection_mode="single-row", key="ev_table")
    st.selectbox("Open an event", keys, key="ev_pick", format_func=labels.get)
    ev = pack.get("events")
    sim_dates = {pd.Timestamp(d).strftime("%Y-%m-%d") for d in ev["date"]} if ev is not None and len(ev) else set()
    with st.container(border=True):
        st.markdown(":blue[:material/library_add_check:] **Test several events together**")
        st.session_state["ev_multi"] = [k for k in st.session_state.get("ev_multi", []) if k in labels]
        multi = st.multiselect("Events to test together", keys, key="ev_multi", format_func=labels.get, placeholder="Pick one or more events",
                               help="Test a date opens with these days switched on and the date set to the last one; you can change the date there.")
        st.button("Check these in Test a date", type="primary", icon=":material/science:", key="ev_multi_go", disabled=not multi,
                  on_click=send_to_testdate, args=(list(multi), sim_dates))
        if st.session_state.get("ev_multi_note"):
            st.caption(st.session_state["ev_multi_note"])
    row = c[c["key"] == st.session_state["ev_pick"]].iloc[0]
    _event_detail(pack, row["family"], pd.Timestamp(row["reaction_date"]))
    footer(pack)


def _val(v, unit) -> str:
    if pd.isna(v):
        return ""
    u = "" if unit is None or (isinstance(unit, float) and pd.isna(unit)) else str(unit)
    return f"{v:g}{u if u in ('%', 'K', 'M', 'B') else ''}"


def _calendar_table(c: pd.DataFrame) -> pd.DataFrame:
    unit = c["unit"] if "unit" in c else pd.Series([None] * len(c), index=c.index)
    return pd.DataFrame({
        "When (IST)": pd.to_datetime(c["event_ist"]).dt.strftime("%a %d %b %H:%M"),
        "Event": c["event_name"], "Region": c["origin"],
        "Market expectation": [_val(v, u) for v, u in zip(c["forecast"], unit)],
        "Previous": [_val(v, u) for v, u in zip(c["previous"], unit)]})


def _effect_line(pack: dict, family: str) -> str | None:
    if not _has(pack, "event_effects"):
        return None
    e = pack["event_effects"]
    r = e[(e["key"] == family) & (~e["pool"])]
    if r.empty:
        return None
    r = r.iloc[0]
    if r["distinct"]:
        return (f"On the {int(r['n'])} past sessions that reacted to this release, the Nifty's move was about {abs(r['ratio'] - 1) * 100:.0f}% "
                f"{'bigger' if r['ratio'] > 1 else 'smaller'} than a normal day (range {r['ci_low']:.2f} to {r['ci_high']:.2f} times normal).")
    return (f"On the {int(r['n'])} past sessions that reacted to this release, the Nifty's move was not reliably different from a normal day "
            f"(range {r['ci_low']:.2f} to {r['ci_high']:.2f} times normal; 1.00 is normal).")


def _toss(up: float) -> str:
    return "close to a coin toss" if 0.4 <= up <= 0.6 else ("more often up than down, but with few cases that says little" if up > 0.6 else "more often down than up, but with few cases that says little")


def _simulate_event(pack: dict, date: pd.Timestamp) -> None:
    """The Nifty range with and without this one release switched on, so its effect on the market can be seen straight away."""
    from mirofish.forecast import scenario

    state, ev, meta = pack.get("nifty_state"), pack.get("events"), pack["meta"]
    if state is None or len(state) == 0 or ev is None or len(ev) == 0:
        return
    hit = ev[pd.to_datetime(ev["date"]).dt.normalize() == pd.Timestamp(date).normalize()]
    with st.container(border=True):
        st.markdown(":blue[:material/compare_arrows:] **Simulate this event on the market**")
        if hit.empty:
            st.caption("This release is beyond the simulated window (about three months), so it is not drawn yet.")
            return
        off = int(hit["offset"].iloc[0])
        h = int(min(max(off + 8, 10), int(meta["horizon"])))
        q = scenario.compare(state, meta["as_of"], h, ev, [hit["date"].iloc[0]], meta)
        last = float(pack["subjects"].set_index("key").loc["index:NIFTY", "last_close"])
        ch = ec.scenario_chart(q["none"], q["picked"], _dates(pack), last, [pd.Timestamp(hit["date"].iloc[0])], height=260, hist=ec.recent(pack, "index:NIFTY"))
        if ch is not None:
            _show_chart(ch, "Nifty 50 nine-in-ten range with no scheduled events versus with only this release, which is marked")
        none, got = scenario.summary_numbers(q["none"], h), scenario.summary_numbers(q["picked"], h)
        st.caption(f"With this release alone the nine-in-ten range {h} sessions out is {(got['width90'] / none['width90'] - 1) * 100:+.1f}% wider "
                   f"({tx.pct(got['p05'])} to {tx.pct(got['p95'])} against {tx.pct(none['p05'])} to {tx.pct(none['p95'])}). Combine releases on the Explore page.")


def _event_detail(pack: dict, family: str, date: pd.Timestamp) -> None:
    info = fm.info(family)
    st.subheader(info["label"])
    st.caption(f"{info['group_label']} · reacts on {date.strftime('%a %d %b %Y')}")
    if info["what"]:
        st.markdown(info["what"])
    if info["why"]:
        with st.container(border=True):
            st.markdown(f"**Why it matters for India (common reasoning, not tested here).** {info['why']}")
    _simulate_event(pack, date)
    line = _effect_line(pack, family)
    if line:
        st.markdown(f"**How big the reaction tends to be.** {line}")
        e = pack["event_effects"]
        ch = tc.forest_chart(e[e["key"] == family]) if _has(pack, "event_effects") else None
        if ch is not None:
            _show_chart(ch, f"The Nifty's move on sessions reacting to {info['label']} as a multiple of a normal day, with its interval, against 1.0")

    if _has(pack, "reactions"):
        r = pack["reactions"]
        r = r[r["family"] == family].sort_values("date", ascending=False)
        if len(r):
            st.markdown(f"**What the Nifty did after the last {len(r)} releases**")
            st.caption("The size test above uses every past release; this chart shows only the latest.")
            ch = tc.reaction_chart(r)
            if ch is not None:
                _show_chart(ch, f"The Nifty's move on the reacting session after each past {info['label']} release, by date, against zero")
            t = pd.DataFrame({"Date": pd.to_datetime(r["date"]).dt.strftime("%d %b %Y"), "Actual": r["actual"], "Expected": r["forecast"],
                              "Versus expectation": r["surprise_dir"].str.capitalize(), "Reaction day": r["nifty_ret_1"].map(_signed),
                              "Next 5 sessions": r["nifty_ret_5"].map(_signed)})
            with st.expander("Show the numbers"):
                st.dataframe(t, hide_index=True)
            up = float((r["nifty_ret_1"] > 0).mean())
            st.caption(f"The Nifty rose on the next session after {up * 100:.0f}% of these {len(r)} releases, {_toss(up)}.")

    if _has(pack, "sector_reactions"):
        s = pack["sector_reactions"]
        s = s[s["family"] == family].sort_values("median_rel_1", ascending=False)
        if len(s):
            st.markdown("**Which sectors moved more or less than the Nifty after past releases**")
            t = pd.DataFrame({"Sector": s["sector"], "Cases": s["n"], "Typical next-session gap": s["median_rel_1"].map(lambda v: f"{v * 100:+.2f} pts"),
                              "Middle half of cases": [f"{a * 100:+.2f} to {b * 100:+.2f} pts" for a, b in zip(s["q25_rel_1"], s["q75_rel_1"])],
                              "Beat the Nifty": s["share_up_1"].map(lambda v: f"{v * 100:.0f}%")})
            with st.expander("Show the sector table"):
                st.dataframe(t, hide_index=True)
            st.caption("Gaps are measured against each sector's usual gap to the Nifty. A past tilt describes; we did not find it predicts the next release.")

    if _has(pack, "neighbors"):
        nb = pack["neighbors"]
        nb = nb[pd.to_datetime(nb["situation_date"]) == date].sort_values("rank")
        if len(nb):
            st.markdown("**Closest past days with a similar mix of releases**")
            t = pd.DataFrame({"Date": pd.to_datetime(nb["past_date"]).dt.strftime("%d %b %Y"), "What landed": nb["title"],
                              "Similarity": (nb["similarity"] * 100).round().astype(int).astype(str) + "%", "Next day": nb["nifty_ret_1"].map(_signed),
                              "Next 5": nb["nifty_ret_5"].map(_signed), "Next 21": nb["nifty_ret_21"].map(_signed)})
            with st.expander("Show the closest past days"):
                st.dataframe(t, hide_index=True)
            if bool(nb["weak"].iloc[0]):
                st.caption("Loose matches: colour, not evidence.")

    with st.container(horizontal=True):
        st.button("See the simulated range around this date", icon=":material/show_chart:", key=f"ev_to_explore_{family}", on_click=_to_explore, args=(pack, date),
                  help="Opens Explore at a horizon that reaches this date, with this event selected.")
        st.button("How reliable is this?", icon=":material/fact_check:", key=f"ev_to_trust_{family}", on_click=_goto, args=(VIEW_ACCURACY,))


def _to_explore(pack: dict, date: pd.Timestamp) -> None:
    """Open Explore on the Nifty 50 with the shortest horizon that reaches the event's date."""
    ev = pack.get("events")
    off = None
    if ev is not None and len(ev):
        m = ev[pd.to_datetime(ev["date"]) == pd.Timestamp(date)]
        if len(m):
            off = int(m["offset"].iloc[0])
    h = next((x for x in tx.HORIZONS if off is None or x >= off), max(tx.HORIZONS))
    st.session_state["fc_kind"], st.session_state["fc_h"] = "index", h
    st.session_state["sc_pick"] = [pd.Timestamp(date).strftime("%Y-%m-%d")]      # the event is pre-selected in the with/without view
    _goto(VIEW_FORECAST)
