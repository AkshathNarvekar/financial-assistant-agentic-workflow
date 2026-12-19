"""One-page printable run summary, built from the run artifact as a self-contained HTML file.

The pipeline's own report (mirofish.reporting.html_report) renders from a live RunContext, not from
the saved JSON the dashboard reads, so this builds the page directly from the artifact: inline CSS,
no scripts, no network, print-friendly.
"""

from __future__ import annotations

from datetime import datetime
from html import escape

import mf_data as mf
import mf_impact as imp

LIMITS = [
    "Confidence is uncalibrated unless this page says CALIBRATED: it is the swarm's own self-assessment, not a probability.",
    "Scenario probabilities are estimates from a language model or a rule-based fallback. They are not forecasts and have not been tested against outcomes.",
    "In a walk-forward backtest the directional read did not beat a plain 12-month momentum rule.",
    "Past-event figures describe the benchmark index only, from a small hand-picked list of events. Returns are not caused by the event alone.",
    "Research prototype. Not investment advice.",
]

_CSS = """
:root{color-scheme:light}
body{font:14px/1.45 -apple-system,Segoe UI,Roboto,Arial,sans-serif;color:#1d2433;margin:0;background:#f4f5f7}
main{max-width:860px;margin:0 auto;background:#fff;padding:28px 34px}
h1{font-size:22px;margin:0 0 2px} h2{font-size:15px;margin:20px 0 6px;border-bottom:1px solid #d8dce3;padding-bottom:3px}
.sub{color:#5b6475;font-size:12.5px}
.head{border:1px solid #d8dce3;border-left:5px solid #1565c0;padding:10px 14px;margin:14px 0;border-radius:4px}
.head.aside{border-left-color:#c77700;background:#fff8ec}
.head b.big{font-size:17px}
.chip{display:inline-block;font-size:11px;padding:1px 8px;border-radius:10px;border:1px solid #b9c0cc;margin-right:5px}
.chip.warn{border-color:#c77700;color:#8a5200} .chip.bad{border-color:#c62828;color:#8e1b1b}
table{border-collapse:collapse;width:100%;font-size:12.5px;margin:4px 0}
th,td{text-align:left;padding:3px 8px;border-bottom:1px solid #e6e9ee;vertical-align:top} th{color:#5b6475;font-weight:600}
td.n{text-align:right;white-space:nowrap}
ul{margin:4px 0 4px 18px;padding:0} .limits{border:1px solid #e3c48c;background:#fff8ec;padding:6px 14px;border-radius:4px}
.hind{border:1px dashed #8a94a6;padding:6px 12px;border-radius:4px}
footer{margin-top:18px;font-size:11.5px;color:#5b6475}
@media print{body{background:#fff}main{max-width:none;padding:0}h2{break-after:avoid}table,.head{break-inside:avoid}}
"""


def _e(value) -> str:
    return escape(mf.safe_text(value))


def _table(headers: list[str], rows: list[list[str]], numeric: set[int] = frozenset()) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f'<td class="{"n" if i in numeric else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
                   for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _fmt(v, digits=1) -> str:
    n = mf.num(v)
    return "n/a" if n is None else f"{n:+.{digits}f}%"


def impact_html(art: dict, extras: dict | None = None) -> tuple[str, str]:
    """(plain-words section, sector table section) as HTML; both empty when there is no event_impact block to read.
    `extras` (from the dashboard) carries the coverage's own block, its scope and the event on screen."""
    report = imp.load_validation()
    extras = extras or {}
    ei = extras.get("ei") if extras.get("ei") is not None else imp.impact(art)
    card = imp.plain_card(art, report, ei=ei, event=extras.get("event"), scope=extras.get("scope"),
                          min_analogues=extras.get("min_analogues")) if ei is not None else None
    if card is None or ei is None:
        return "", ""
    cls = "head aside" if card["status"] == "weak" else "head"
    plain = (f'<h2>In plain words</h2><div class="{cls}"><b class="big">{escape(card["headline"])}</b><br>{escape(card["why"])}</div>'
             f'<div>{escape(card["event_line"])}</div>'
             "<ul>" + "".join(f"<li>{escape(b)}</li>" for b in card["bullets"]) + "</ul>"
             + _table(card["headers"], [[escape(str(r.get(c, ""))) for c in card["columns"]] for r in card["rows"]])
             + f'<p class="sub">{escape(card["points_note"])}</p>'
             f'<div><span class="chip {"warn" if card["level"] in ("NONE", "THIN") else ""}">Evidence: {escape(card["level_word"])}</span>'
             f'</div>'
             f'<p>{escape(card["based_on"])} {escape(card["direction_line"])} {escape(card["extra_line"])}</p><p>{escape(card["validation_line"])}'
             + (f' Caveat from our test: {escape(card["validation_caveat"])}' if card["validation_caveat"] else "")
             + f'</p><p class="sub">{escape(card["caveat"])}</p>')
    if card["past_events"]:
        plain += '<p class="sub">Past events used: ' + escape("; ".join(card["past_events"])) + ".</p>"

    hs = imp.horizons(ei)
    level = imp.effective_level(ei, report)
    rows = []
    for h0 in hs:
        for r in imp.sector_rows(ei, h0, level):
            rows.append((r["sector"], h0, r))
    by_sector: dict[str, dict] = {}
    for name, h0, r in rows:
        by_sector.setdefault(name, {"n": r["n_stocks"], "ev": r["evidence"]})[h0] = (
            "n/a" if r["median"] is None else f"{r['median']:+.1f} ({imp.range_text(r)})")
    table = _table(["Sector", "Stocks", "Evidence"] + [f"{h0} sessions: typical (middle half)" for h0 in hs],
                   [[escape(name), str(v["n"]), escape(imp.LEVEL_WORD[v["ev"]])] + [escape(v.get(h0, "n/a")) for h0 in hs]
                    for name, v in by_sector.items()], {1})
    sectors = ("<h2>Sectors compared with the Nifty</h2>" + table +
               '<p class="sub">Points better (+) or worse (-) than the Nifty after similar past events. A scenario view built from '
               "past events, not a forecast.</p>") if by_sector else ""
    return plain, sectors


def _coverage_html(extras: dict) -> str:
    scope = extras.get("scope")
    lines = [escape(x) for x in extras.get("coverage_lines") or []]
    if scope is None and not lines:
        return ""
    src = {"sample": " Sample data: the numbers are invented.", "run": " Figures read from the saved run."}.get(extras.get("source"), "")
    return (f"<h2>Coverage</h2><p><b>{escape(scope.label()) if scope is not None else ''}</b></p>"
            + "".join(f"<p>{x}</p>" for x in lines) + (f'<p class="sub">{escape(src.strip())}</p>' if src else ""))


def _context_html(extras: dict) -> str:
    chips = extras.get("chips") or []
    if not chips:
        return ""
    label = " (sample context, invented values)" if extras.get("chips_sample") else ""
    return (f"<h2>Context{escape(label)}</h2>"
            + _table(["Context", "Status", "Reading", "Source", "As of"],
                     [[escape(str(c["name"])), escape(str(c["status"])), escape(str(c["summary"])), escape(str(c["source"])),
                       escape(str(c["as_of"]))] for c in chips])
            + '<p class="sub">Context is shown for orientation only. It does not change any number or level in this report.</p>')


def _levels_html(extras: dict) -> str:
    view = extras.get("view")
    if view is None:
        return ""
    basis, rows = imp.levels_table(view, extras.get("basis") or "absolute")
    if not rows:
        return ""
    what = "percent versus the Nifty" if basis == "relative" else "price levels" + (" (index points)" if view.subject.kind.value == "INDEX" else "")
    sample = " Sample view: invented numbers." if extras.get("view_source") == "sample" else ""
    return (f"<h2>Scenario levels: {_e(view.subject.name)}</h2>"
            + _table(["Horizon"] + list(imp.LEVEL_COLUMNS), [[escape(r["Horizon"])] + [escape(r[c]) for c in imp.LEVEL_COLUMNS] for r in rows], {1, 2, 3})
            + f'<p class="sub">Illustrative scenario levels ({escape(what)}) from {view.n_events} past event(s): lower, median and upper are the '
              f"25th, 50th and 75th percentile of what happened after similar past events. Evidence: {escape(imp.LEVEL_WORD.get(view.evidence_level, view.evidence_level))}. "
              f"Not a forecast.{escape(sample)}</p>")


def build_report_html(art: dict, replay: dict | None = None, extras: dict | None = None) -> str:
    summary = mf.summary_of(art)
    decision, consensus = mf.output(art, "decision_intelligence"), mf.output(art, "swarm_consensus")
    explanation, scenario = mf.output(art, "explanation"), mf.output(art, "mirofish_scenario")
    analogue = mf.output(art, "event_analogue")
    event = mf.event_of(art)
    conf_label, calibrated = mf.confidence_kind(decision, consensus)
    quality = mf.quality_counts(art)
    mode = {"Offline demo": "offline demo (rule-based agents)", "Demo data + AI model": "demo data with a live AI model",
            "Live": "live"}.get(mf.run_mode(summary), "mode unknown")

    if event:
        question = (f"Event: {_e(event.get('title'))} ({_e(mf.title(event.get('event_type')))}, {_e(event.get('event_date'))}). "
                    f"Run as of {_e(summary.get('as_of'))}.")
    else:
        question = f"Market view as of {_e(summary.get('as_of') or decision.get('as_of') or 'unknown date')}. No event supplied."

    acted = decision.get("acted")
    if acted is False:
        reason = mf.safe_text(decision.get("stand_aside_reason")) or "Confidence is below the gate required to state a view."
        headline = (f'<div class="head aside"><b class="big">Standing aside.</b> No directional view is stated for this run.'
                    f"<br>{escape(reason)}</div>")
    elif decision:
        headline = (f'<div class="head"><b class="big">{escape(mf.direction_word(decision.get("market_stance")))}</b> '
                    f"(descriptive stance, not a forecast). Conviction {escape(mf.pct(decision.get('conviction')))}, "
                    f"confidence used {escape(mf.pct(decision.get('confidence_used')))}.</div>")
    else:
        headline = f'<div class="head">Decision: {escape(mf.NA)}.</div>'
    if explanation.get("executive_summary"):
        headline += f"<p>{_e(explanation['executive_summary'])}</p>"

    chips = [f'<span class="chip {"" if calibrated else "warn"}">{escape(conf_label)}</span>',
             f'<span class="chip">{escape(mode)}</span>']
    for key, cls in (("REAL", ""), ("SYNTHETIC", "warn"), ("MISSING", "bad")):
        if quality[key]:
            chips.append(f'<span class="chip {cls}">{key}: {len(quality[key])} agents</span>')

    scenarios = [s for s in mf.as_list(scenario.get("scenarios")) if isinstance(s, dict)]
    scen_html = "<p>Scenarios: " + escape(mf.NA) + ".</p>"
    if scenarios:
        rows = []
        for s in sorted(scenarios, key=lambda x: -(mf.num(x.get("probability")) or 0)):
            band = mf.scenario_band(analogue, s)
            rows.append([f"<b>{_e(s.get('name'))}</b><br>{_e(s.get('narrative'))}", escape(mf.pct(s.get("probability"))),
                         escape(_fmt(s.get("expected_move_pct"))),
                         escape(f"{mf.band_text(band)} ({band[2]})" if band else "n/a"),
                         escape(str(s.get("horizon_days") or "n/a"))])
        scen_html = _table(["Scenario", "Probability", "Assumed move", "Reference band", "Horizon (sessions)"], rows, {1, 2, 4})
        ev = mf.num(scenario.get("expected_value_move_pct"))
        scen_html += (f'<p class="sub">Probability-weighted move {escape(_fmt(ev, 2))}. '
                      f'Dispersion {escape(mf.signed(scenario.get("scenario_dispersion"), 2, " pp").lstrip("+"))}. '
                      f"Key uncertainty: {_e(scenario.get('key_uncertainty')) or 'not stated'}.</p>")

    past = ""
    matches = [a for a in mf.as_list(analogue.get("analogues")) if isinstance(a, dict)]
    if analogue and event:
        low = analogue.get("low_sample")
        past = "<h2>Past events of the same type</h2>"
        if low:
            past += (f'<p><span class="chip warn">LOW_SAMPLE</span> Only {len(matches)} matched event(s); '
                     "the figures are illustrative and do not bound the scenarios.</p>")
        if matches:
            past += _table(["Date", "Event", "1 day", "5 days", "21 days", "63 days"],
                           [[_e(a.get("event_date")), _e(a.get("name"))] +
                            [escape(_fmt(mf.as_dict(a.get("returns_pct")).get(str(h), mf.as_dict(a.get("returns_pct")).get(h)))) for h in mf.HORIZONS]
                            for a in matches], {2, 3, 4, 5})
        else:
            past += "<p>No matched past events were available at the run date.</p>"
        bands = []
        for h in mf.HORIZONS:
            e_, b_ = mf.stat_at(analogue.get("analogue_stats"), h), mf.stat_at(analogue.get("baseline_stats"), h)
            bands.append([f"{h} sessions", f"{_fmt(e_.get('median'))} ({_fmt(e_.get('p25'))} to {_fmt(e_.get('p75'))}), n={e_.get('n', 0)}",
                          f"{_fmt(b_.get('median'))} ({_fmt(b_.get('p25'))} to {_fmt(b_.get('p75'))})"])
        past += _table(["Horizon", "After past events: median (middle half)", "All days: median (middle half)"], bands)

    hind = ""
    if replay:
        rows = [[f"{h} sessions", escape(_fmt(replay["returns"].get(h), 2))] for h in mf.HORIZONS]
        hind = ('<h2>Hindsight: what the benchmark did next</h2><div class="hind">'
                f"Actual {escape(str(replay.get('benchmark')))} moves after {escape(str(replay.get('event_date')))}, from the last close "
                f"before the event ({escape(str(replay.get('t0_date')))}). A single case seen afterwards. "
                "It does not validate the probabilities above.</div>" + _table(["Horizon", "Actual move"], rows, {1}))

    watch = mf.safe_lines(decision.get("watch_items")) + [f"Would change this read: {x}" for x in mf.safe_lines(decision.get("what_would_change_my_mind"))]
    watch_html = ("<ul>" + "".join(f"<li>{escape(w)}</li>" for w in watch) + "</ul>") if watch else "<p>Nothing recorded.</p>"
    limits = "<ul>" + "".join(f"<li>{escape(x)}</li>" for x in LIMITS) + "</ul>"
    disclaimer = "Research prototype. Descriptive output only. It is not investment advice, and nothing here is a recommendation to transact in any security."

    extras = extras or {}
    plain_html, sectors_html = impact_html(art, extras)
    honesty = escape(extras.get("honesty") or "Tested: no better than 12-month momentum. Scenario context only, not a forecast.")
    cover_html, context_html, levels_html = _coverage_html(extras), _context_html(extras), _levels_html(extras)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MiroFish run summary</title><style>{_CSS}</style></head>
<body><main>
<h1>MiroFish run summary</h1>
<div class="head aside"><b>{honesty}</b></div>
<div class="sub">Run {_e(summary.get('run_id'))} | generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</div>
<h2>Question</h2><p>{question}</p>
<div>{''.join(chips)}</div>
{cover_html}
{plain_html}
{context_html}
{levels_html}
<h2>Headline read</h2>{headline}
<h2>Scenarios</h2>{scen_html}
{sectors_html}
{past}
{hind}
<h2>What to watch</h2>{watch_html}
<h2>Limits</h2><div class="limits">{limits}</div>
<footer>{disclaimer}</footer>
</main></body></html>
"""
