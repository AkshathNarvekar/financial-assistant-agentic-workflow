"""Test a date: pick any date (past or future), choose what happens that day, and see the range for a market, a sector or a stock.

Three steps on one page:
  1. the date (a past date is judged against what actually happened; a future date is a forecast from the latest close),
  2. what to assume that day (our scheduled events, none, events you pick, or one event of your choice with a size you control),
  3. which market.
Everything is re-run live from the pack's price slices (scenario.py); nothing here is a new model.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import mf_event_charts as ec
import mf_forecast_text as tx
from mf_forecast_pages import footer
from mf_forecast_view import _dates, _show_chart, fan_chart, subject_controls

LOOKBACKS = {1: "1 day before the date", 5: "1 week before", 21: "1 month before", 63: "3 months before"}
PAST_CHOICES = ["Plain range", "An event of my choice"]
FUTURE_CHOICES = ["Our forecast", "No events", "Scheduled events I pick", "An event of my choice"]


def _families(pack: dict) -> pd.DataFrame:
    e = pack.get("event_effects")
    if e is None or len(e) == 0:
        return pd.DataFrame(columns=["key", "label", "ratio"])
    return e[~e["pool"]].sort_values("label")[["key", "label", "ratio", "origin"]]


@st.cache_data(show_spinner=False)
def _past(_state: pd.DataFrame, _members: pd.DataFrame, _meta: dict, origin: str, k: int, key: str, mult: tuple, tag: str) -> dict:
    from mirofish.forecast import scenario

    return scenario.backtest(_state, origin, k, _meta, None, _members, key, dict(mult) or None)


def _size_control(fams: pd.DataFrame, family: str | None) -> float:
    typical = 1.5
    if family is not None and (fams["key"] == family).any():
        typical = float(fams.loc[fams["key"] == family, "ratio"].iloc[0])
    typical = min(4.0, max(1.0, round(typical * 20) / 20))
    return float(st.slider("Size: times a normal day's move", 1.0, 4.0, typical, 0.05, key=f"td_size_{family}",
                           help="How many times a normal day's move (1.0) the chosen day gets. It starts at the Nifty's typical move after this kind of release."))


def quote(prices: pd.DataFrame, as_of: pd.Timestamp) -> dict | None:
    """Quote-page numbers at the close of `as_of`: last close, change on the day, open, high, low, previous close and the 52-week range."""
    d = prices.assign(date=pd.DatetimeIndex(prices["date"])).sort_values("date")
    d = d[d["date"] <= pd.Timestamp(as_of)]
    if len(d) < 2:
        return None
    last, prev = d.iloc[-1], d.iloc[-2]
    yr = d[d["date"] > d["date"].iloc[-1] - pd.Timedelta(days=365)]
    hi_col, lo_col = ("high" if "high" in yr and yr["high"].notna().all() else "close"), ("low" if "low" in yr and yr["low"].notna().all() else "close")
    get = lambda c: float(last[c]) if c in last and pd.notna(last[c]) else None  # noqa: E731
    return {"date": last["date"], "close": float(last["close"]), "prev": float(prev["close"]), "change": float(last["close"] - prev["close"]),
            "pct": float(last["close"] / prev["close"] - 1.0), "open": get("open"), "high": get("high"), "low": get("low"),
            "wk52_high": float(yr[hi_col].max()), "wk52_low": float(yr[lo_col].min())}


RANGE_HORIZONS = {1: "Next day", 5: "1 week", 21: "1 month", 63: "3 months"}
RELATED = (("^GSPC", "S&P 500"), ("^INDIAVIX", "India VIX"), ("^VIX", "US VIX"))


def range_ahead(fans: pd.DataFrame, key: str, last_close: float) -> pd.DataFrame:
    """Price levels of the middle half and nine-in-ten ranges at each standard horizon, from the pack's forecast (scheduled events included)."""
    f = fans[(fans["key"] == key) & fans["session"].isin(RANGE_HORIZONS)].sort_values("session")
    return pd.DataFrame({"Horizon": f["session"].map(RANGE_HORIZONS), **{c: last_close * (1 + f[c].astype(float)) for c in ("p05", "p25", "p75", "p95")}}).reset_index(drop=True)


def related_markets(glob: pd.DataFrame | None, as_of: pd.Timestamp, nifty: pd.DataFrame | None = None) -> list[tuple[str, float, float]]:
    """(name, last value, change on the day) for the Nifty 50 (when a stock or sector is shown) and the global series, at or before `as_of`."""
    out = []
    series = [("Nifty 50", nifty[["date", "close"]])] if nifty is not None else []
    if glob is not None and len(glob):
        series += [(name, glob[glob["symbol"] == sym][["date", "close"]]) for sym, name in RELATED]
    for name, d in series:
        d = d.assign(date=pd.DatetimeIndex(d["date"])).sort_values("date")
        d = d[d["date"] <= pd.Timestamp(as_of)].dropna()
        if len(d) >= 2:
            out.append((name, float(d["close"].iloc[-1]), float(d["close"].iloc[-1] / d["close"].iloc[-2] - 1.0)))
    return out


def _quote_header(prices: pd.DataFrame, as_of: pd.Timestamp, name: str, ahead: pd.DataFrame | None = None, related: list | None = None):
    """Quote card on the left and the range/related-markets panel on the right, as on a quote page. Returns the left column for the chart."""
    q = quote(prices, as_of)
    if q is None:
        return st.container()
    left, right = st.columns([5, 2])
    with left.container(border=True):
        st.metric(f"{name} · close of {q['date'].strftime('%a %d %b %Y')}", f"{q['close']:,.2f}", f"{q['change']:+,.2f} ({q['pct'] * 100:+.2f}%) on the day", border=False)
        cells = [("Open", q["open"]), ("High", q["high"]), ("Low", q["low"]), ("Prev close", q["prev"]), ("52-wk high", q["wk52_high"]), ("52-wk low", q["wk52_low"])]
        for row in (cells[:3], cells[3:]):
            for c, (lab, v) in zip(st.columns(3), row):
                c.markdown(f":gray[{lab}]  \n**{v:,.2f}**" if v is not None else f":gray[{lab}]  \n—")
    with right.container(border=True):
        if ahead is not None and len(ahead):
            st.markdown("**Price range ahead**")
            for _, r in ahead.iterrows():
                st.markdown(f":gray[{r['Horizon']}]  \n**{r['p05']:,.0f} – {r['p95']:,.0f}**  \n:gray[middle half {r['p25']:,.0f} – {r['p75']:,.0f}]")
            st.caption("Nine times in ten the close should land in the bold range.")
        if related:
            st.markdown("**Related markets**")
            for nm, v, ch in related:
                colour = "green" if ch >= 0 else "red"
                st.markdown(f"{nm} **{v:,.2f}** :{colour}[{'↑' if ch >= 0 else '↓'} {abs(ch) * 100:.2f}%]")
    return left


def render_test_date(pack: dict) -> None:
    from mirofish.forecast import scenario

    state, members, meta, ev = pack.get("nifty_state"), pack.get("member_state"), pack["meta"], pack.get("events")
    if state is None or len(state) == 0:
        st.info("This pack has no price slice for re-running dates. Run scripts/add_scenario_state.py on it.")
        return
    sess = _dates(pack)
    as_of = pd.Timestamp(meta["as_of"])
    sdates = pd.DatetimeIndex(state["date"])
    lo = sdates[750 + 63]
    hi = pd.Timestamp(sess.max())
    st.caption("The range shows the change from an earlier close to the date you pick. A past date is checked against what happened; a future date is a forecast from the latest close.")

    # ---- step 1: the date
    with st.container(border=True):
        st.markdown("**1. Which date?**")
        st.session_state.setdefault("td_date", pd.Timestamp(sess.iloc[min(4, len(sess) - 1)]).date())
        picked = pd.Timestamp(st.date_input("Date", min_value=lo.date(), max_value=hi.date(), key="td_date",
                                            help=f"Any day from {lo.strftime('%d %b %Y')} to {hi.strftime('%d %b %Y')}. Weekends and holidays move to the next trading day."))
        future = picked > as_of
        if future:
            later = sess[sess >= picked]
            if later.empty:
                st.info("That date is beyond the simulated window.")
                return
            target = pd.Timestamp(later.iloc[0])
            h = int(later.index[0])
        else:
            after = sdates[sdates >= picked]
            target = pd.Timestamp(after[0] if len(after) else sdates[-1])
            k = 1
        if target != picked:
            st.caption(f"{picked.strftime('%a %d %b')} is not a trading day, so this shows {target.strftime('%a %d %b %Y')}.")
        if future:
            st.caption(f"A forecast from the close of {as_of.strftime('%a %d %b %Y')}: {h} trading day{'s' if h != 1 else ''} ahead.")
        else:
            k = int(st.segmented_control("Draw the range using prices up to", list(LOOKBACKS), key="td_lookback", default=5, required=True, format_func=LOOKBACKS.get,
                                         help="Only prices up to that earlier close are used. A shorter lead gives a narrower range."))
            idx = int(sdates.get_loc(target))
            if idx - k < 750:
                st.info("There is not enough earlier history to build a range that far back; pick a later date or a shorter lead.")
                return
            origin = sdates[idx - k]
            st.caption(f"Range built with prices to the close of {origin.strftime('%a %d %b %Y')} ({k} trading day{'s' if k != 1 else ''} earlier), then compared with what happened by {target.strftime('%a %d %b %Y')}.")
            h = k

    # ---- step 2: what happens that day
    fams = _families(pack)
    choices = FUTURE_CHOICES if future else PAST_CHOICES
    with st.container(border=True):
        st.markdown("**2. What happens that day?**")
        prev = st.session_state.get("td_what")
        if prev not in choices:
            st.session_state["td_what"] = {"No events": "Plain range", "Plain range": "No events"}.get(prev, choices[0])
            if st.session_state["td_what"] not in choices:
                st.session_state["td_what"] = choices[0]
        what = st.segmented_control("Assume", choices, key="td_what", required=True,
                                    help="Our forecast uses the releases scheduled in the window. For past dates there is no stored calendar, so you can add an event yourself.")
        if future and what == "Our forecast":
            if ev is not None and len(ev):
                up = ev[ev["offset"] <= h].sort_values("offset")
                names = "; ".join(f"{pd.Timestamp(r['date']).strftime('%d %b')} {r['title']}" for _, r in up.head(6).iterrows())
                more = f" and {len(up) - 6} more" if len(up) > 6 else ""
                on_day = up[pd.to_datetime(up["date"]).dt.normalize() == target.normalize()]
                st.caption(f"Every scheduled release up to then. Included: {names or 'none'}{more}. "
                           + (f"On the day itself: {', '.join(on_day['title'])}." if len(on_day) else "Nothing is scheduled on the day itself."))
        if not future and what == "Plain range":
            st.caption("An ordinary range with no event assumed; no calendar is stored for past dates, so real releases in the window are not included.")
        custom: dict | None = None
        pick_dates: list = []
        if what == "Scheduled events I pick" and ev is not None and len(ev):
            ev_h = ev[ev["offset"] <= h].sort_values("offset")
            labels = {pd.Timestamp(r["date"]).strftime("%Y-%m-%d"): f"{pd.Timestamp(r['date']).strftime('%a %d %b')} · {r['title']}" for _, r in ev_h.iterrows()}
            if not labels:
                st.caption("Nothing is scheduled before that date.")
            st.session_state["td_pick"] = [d for d in st.session_state.get("td_pick", []) if d in labels]      # days after a new, earlier date drop out
            pick_dates = st.multiselect("Events to include", list(labels), key="td_pick", format_func=labels.get)
            pick_dates = [p for p in pick_dates if p in labels]
            if labels and not pick_dates:
                st.caption("Pick at least one event; with none chosen this is the same as no events.")
        elif what == "Scheduled events I pick":
            st.caption("No releases are scheduled in the window, so there is nothing to pick.")
        if what == "An event of my choice":
            if fams.empty:
                st.caption("This pack has no event sizes to choose from.")
            else:
                shown = {r["key"]: (r["label"] if r["origin"] == "India" else f"{r['label']} ({r['origin']})") for _, r in fams.iterrows()}
                c1, c2 = st.columns(2)
                fam = c1.selectbox("Event", list(shown), key="td_family", format_func=shown.get)
                if future:
                    days = {int(s): pd.Timestamp(d) for s, d in sess.items() if int(s) <= h}
                else:
                    days = {j - idx + k: sdates[j] for j in range(idx - k + 1, idx + 1)}
                default_day = max(days) if days else 1
                day = c2.selectbox("Lands on", list(days), index=list(days).index(default_day), key="td_day_f" if future else "td_day_p",
                                   format_func=lambda o: days[o].strftime("%a %d %b"))
                size = _size_control(fams, fam)
                st.caption(f"Size is relative to an average day (quiet days in forecasts run at {float(pack['meta'].get('ordinary_day_factor', 1.0)):.2f}); "
                           "the model's own event sizes are usually milder." + (" Only this event is switched on." if future else ""))
                custom = {"offset": int(day), "date": days[int(day)], "title": shown[fam], "mult": size}

    # ---- step 3: the market
    with st.container(border=True):
        st.markdown("**3. Which market?**")
        cap = int(pack["meta"].get("sector_max_session", 21))
        allowed = pack["subjects"] if h <= cap else pack["subjects"][pack["subjects"]["kind"] != "sector"]
        key = subject_controls(pack, "td", ["index", "sector", "stock"], restrict=allowed)
        if h > cap:
            st.caption(f"Sectors are only built {cap} trading days out, so they are not offered for this date.")
    if key is None:
        return
    subs = pack["subjects"].set_index("key")
    name, kind = str(subs.loc[key, "name"]), str(subs.loc[key, "kind"])
    is_member = kind != "index"
    if is_member and (members is None or len(members) == 0 or key not in set(members["key"])):
        st.info("This pack has no price slice for that stock or sector.")
        return

    # Results update only on "Check results", so changing several settings does not redraw the page each time.
    settings = repr((str(target.date()), None if future else int(k), what, tuple(pick_dates), tuple(sorted(custom.items())) if custom else None, key))
    st.session_state.setdefault("td_shown", settings)          # first visit: show the default result straight away
    if st.button("Check results", type="primary", icon=":material/play_arrow:", key="td_check"):
        st.session_state["td_shown"] = settings
    if st.session_state["td_shown"] != settings:
        st.info("Settings changed. Press **Check results** to update the view.", icon=":material/refresh:")
        footer(pack)
        return

    st.subheader(name)
    src = members[members["key"] == key] if is_member else state
    from mirofish.forecast import overnight

    quote_day = as_of if future else target
    ahead = range_ahead(pack["fans"], key, float(subs.loc[key, "last_close"])) if future else None      # past dates: the range is in the chart below
    main = _quote_header(src, quote_day, name, ahead, related_markets(overnight.load_global(), quote_day, state if is_member else None))
    with main:
        if future:
            _show_future(pack, state, members, meta, ev, sess, h, target, key, name, is_member, what, pick_dates, custom)
        else:
            _show_past(pack, state, members, meta, origin, target, k, key, name, is_member, what, custom)
    footer(pack)


def _show_past(pack, state, members, meta, origin, target, k, key, name, is_member, what, custom) -> None:
    from mirofish.forecast import scenario

    mult = ((int(custom["offset"]), float(custom["mult"])),) if (custom and what == "An event of my choice") else ()
    try:
        res = _past(state, members, meta, str(origin.date()), k, key, mult, "run")
        plain = _past(state, members, meta, str(origin.date()), k, key, (), "plain") if mult else res
    except Exception as exc:        # not enough history for this stock at that time
        st.info(f"A range for {name} could not be built at that date: there is not enough earlier price history for it.")
        return
    q, real = res["quantiles"], res["realized"]
    fan = q[q["session"] <= k].copy()
    dates = list(real["date"])
    fan["date"] = [dates[i - 1] if i - 1 < len(dates) else origin + pd.offsets.BDay(i) for i in fan["session"]]
    src = members[members["key"] == key] if is_member else state
    cols = [c for c in ("open", "high", "low", "close") if c in src]
    prices = src[["date", *cols]].assign(date=pd.DatetimeIndex(src["date"])).reset_index(drop=True)
    hist = prices[prices["date"] <= origin].tail(max(42, 3 * k))
    real = real.merge(prices[["date", *[c for c in cols if c != "close"]]], on="date", how="left")      # the actual days as candles too
    ev_day = pd.Timestamp(custom["date"]) if mult else None
    _show_chart(fan_chart(hist, fan, res["last_close"], None, None, real.drop(columns=["session", "ret"]), ev_day),
                f"{name} range built at {origin.strftime('%d %b %Y')} with what happened next overlaid in orange" + (", and the chosen event marked" if mult else ""))
    row = q[q["session"] == k].iloc[0]
    if len(real) >= k and pd.Timestamp(real.iloc[k - 1]["date"]) == pd.Timestamp(target):
        ret = float(real.iloc[k - 1]["ret"])
        where = scenario.where_it_fell(q, k, ret)
        text = f"On {target.strftime('%a %d %b %Y')} {name} was {tx.pct(ret)} from the close {k} session{'s' if k != 1 else ''} earlier, {where}. The median expectation was {tx.pct(float(row['p50']))}."
        if is_member:
            sd = pd.DatetimeIndex(state["date"])
            idx_ret = float(state["close"].iloc[sd.get_loc(target)] / state["close"].iloc[sd.get_loc(origin)] - 1.0)
            text += f" The Nifty 50 did {tx.pct(idx_ret)} over the same days (this stock's beta is about {res['beta']:.2f})."
        with st.container(border=True):
            st.markdown(f":blue[:material/insights:] {text}")
    elif len(real):
        st.caption(f"Only {len(real)} of {k} sessions have happened since then, so the outcome is not final; the orange line shows what has happened so far.")
    if mult:
        w = float(row["p95"] - row["p05"]) / float(plain["quantiles"].query("session == @k").iloc[0].pipe(lambda r: r["p95"] - r["p05"])) - 1.0
        st.caption(f"What-if: with {custom['title']} that day at {custom['mult']:.2f} times a normal day, the nine-in-ten range would have been {w * 100:+.1f}% wider than the plain range. "
                   "The actual outcome is unaffected.")
    if is_member:
        st.caption("Past stock and sector ranges use only companies listed today, which flatters older results.")
    st.caption("One date is one draw: it shows what a range looks like, not whether the method works. Tests across many dates are on the Trust page.")


def _show_future(pack, state, members, meta, ev, sess, h, target, key, name, is_member, what, pick_dates, custom) -> None:
    from mirofish.forecast import scenario

    if ev is None:
        ev = pd.DataFrame(columns=["offset", "date", "title", "mult"])
    mem, mkey = (members, key) if is_member else (None, None)
    f = scenario.runner(mem, mkey)
    ev_run, picked = ev, None
    if what == "No events":
        picked = []
    elif what == "Scheduled events I pick":
        picked = list(pick_dates)
    elif what == "An event of my choice" and custom:
        row = {"offset": int(custom["offset"]), "date": pd.Timestamp(custom["date"]), "title": custom["title"], "mult": float(custom["mult"])}
        ev_run = pd.concat([ev[ev["offset"] != int(custom["offset"])][["offset", "date", "title", "mult"]], pd.DataFrame([row])], ignore_index=True)
        picked = [pd.Timestamp(custom["date"]).strftime("%Y-%m-%d")]
    none = f(state, meta["as_of"], h, ev, [], meta)
    chosen = f(state, meta["as_of"], h, ev_run, picked, meta)
    last = float(pack["subjects"].set_index("key").loc[key, "last_close"])
    marks = [pd.Timestamp(d) for d in (ev_run[ev_run["offset"] <= h]["date"] if picked is None else picked)] if len(ev_run) else []
    ch = ec.scenario_chart(none, chosen, sess, last, marks, hist=ec.recent(pack, key))
    if ch is not None:
        _show_chart(ch, f"{name} nine-in-ten range with no events versus the chosen assumption, with event days marked")
    base, got = scenario.summary_numbers(none, h), scenario.summary_numbers(chosen, h)
    with st.container(horizontal=True):
        st.metric("Middle half (50% of outcomes)", f"{tx.pct(got['p25'])} to {tx.pct(got['p75'])}", border=True,
                  help=f"Change from the close of {pd.Timestamp(meta['as_of']).strftime('%d %b')} to {target.strftime('%d %b')}, {h} trading day{'s' if h != 1 else ''}.")
        st.metric("Nine in ten (90% of outcomes)", f"{tx.pct(got['p05'])} to {tx.pct(got['p95'])}", border=True)
        st.metric("Compared with no events", f"{(got['width90'] / base['width90'] - 1) * 100:+.1f}% wider", border=True)
    st.caption(f"Level on {target.strftime('%a %d %b %Y')}: middle half {tx.level(last * (1 + got['p25']))} to {tx.level(last * (1 + got['p75']))}, nine in ten "
               f"{tx.level(last * (1 + got['p05']))} to {tx.level(last * (1 + got['p95']))}. A range, not a call on direction.")
    if is_member:
        idx_q = scenario.runner(None, None)(state, meta["as_of"], h, ev_run, picked, meta)
        idx_got = scenario.summary_numbers(idx_q, h)
        beta = float(pack["subjects"].set_index("key").loc[key, "beta"])
        st.caption(f"The Nifty 50 under the same assumption: nine in ten {tx.pct(idx_got['p05'])} to {tx.pct(idx_got['p95'])}. "
                   f"{name} follows its swings with a beta of about {beta:.2f}, plus its own noise; company news and results are not modelled.")
    if what == "An event of my choice" and custom:
        st.caption("This size is your assumption, not a prediction that the event will happen.")
