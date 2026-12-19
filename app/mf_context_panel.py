"""Context chips: five small cards (Macro, Breadth, Cycle, Price band, Forensics) next to the answer.

Context is display only. It never changes a number, a ranking or a level on the page. Each chip says whether it is
Connected, Sample or Not connected, gives one plain sentence, and keeps its source, date and limits in an expander.

The bundle comes from `mirofish.context.builder.build_context_bundle` when that module exists; otherwise from the
shipped sample (`tests/fixtures/context_bundle_sample.json`), which is labelled SAMPLE everywhere it appears.
"""

from __future__ import annotations

import inspect
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import streamlit as st

import mf_coverage as cov
import mf_data as mf
import mf_impact as imp

FIXTURE = cov.FIXTURES / "context_bundle_sample.json"
SCHEMA = 1

SLICE_WORDS = {"macro": "Macro", "breadth": "Breadth", "cycle": "Cycle", "price_band": "Price band", "forensics": "Forensics"}
SLICE_HELP = {"macro": "Rates, inflation and growth backdrop.", "breadth": "How many stocks are rising or falling together.",
              "cycle": "Where stocks sit in their own price cycle (Market Cycle).",
              "price_band": "Where the price sits against its own recent range.",
              "forensics": "Accounting and governance flags."}
STATUS_WORDS = {"CONNECTED": "Connected", "SAMPLE": "Sample", "NOT_CONNECTED": "Not connected", "LOADING": "Loading"}
STATUS_COLORS = {"CONNECTED": "green", "SAMPLE": "orange", "NOT_CONNECTED": "gray", "LOADING": "gray"}
PANEL_NOTE = "Context is shown for orientation only. It does not change any number or level on this page."


def builder() -> Any:
    """`build_context_bundle` from the context package, or None when that module is not there."""
    try:
        from mirofish.context.builder import build_context_bundle
        return build_context_bundle
    except Exception:
        return None


def _stamp(fn: Any) -> float:
    try:
        return Path(inspect.getsourcefile(fn) or "").stat().st_mtime
    except Exception:
        return 0.0


JOB_TTL_S = 1800


@st.cache_resource(show_spinner=False)
def _pool() -> tuple[ThreadPoolExecutor, dict]:
    """One small worker pool and the table of its jobs, shared by every session. The context builder can take many seconds on
    a cold start (it reads the price panel), so the page asks for it in the background and shows loading chips meanwhile."""
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="mirofish-context"), {}


def _build_plain(scope_key: str, as_of: str) -> dict:
    """Runs in a worker thread, so it must not call Streamlit. {'ok': True, 'data': bundle as JSON} or {'ok': False, 'error': text}."""
    from mirofish.contracts.scope import Scope

    fn = builder()
    if fn is None:
        return {"ok": False, "error": "the context builder is not installed"}
    try:
        bundle = fn(Scope.from_key(scope_key), date.fromisoformat(as_of))
        return {"ok": True, "data": bundle.model_dump(mode="json")}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def _job(scope_key: str, as_of: str, stamp: float):
    pool, jobs = _pool()
    key = (scope_key, as_of, stamp, SCHEMA)
    now = time.time()
    for k in [k for k, (t, _) in jobs.items() if now - t > JOB_TTL_S]:
        jobs.pop(k, None)
    if key not in jobs:
        jobs[key] = (now, pool.submit(_build_plain, scope_key, as_of))
    return jobs[key][1]


def _sample_bundle():
    from mirofish.contracts.context_in import ContextBundle

    try:
        raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    raw.pop("_fixture", None)
    try:
        return ContextBundle.model_validate(raw)
    except Exception:
        return None


def load_bundle(scope: Any, as_of: date) -> dict:
    """{'bundle': ContextBundle | None, 'sample': bool, 'loading': bool, 'note': str}. Never raises and never blocks:
    while the builder is still working, 'loading' is True."""
    from mirofish.contracts.context_in import ContextBundle

    out = {"bundle": None, "sample": False, "loading": False, "note": ""}
    fn = builder()
    if fn is not None:
        future = _job(scope.key(), as_of.isoformat(), _stamp(fn))
        if not future.done():
            out["loading"] = True
            return out
        res = future.result()
        if res.get("ok"):
            try:
                out["bundle"] = ContextBundle.model_validate(res["data"])
                return out
            except Exception as exc:
                res = {"error": f"the bundle did not validate ({type(exc).__name__})"}
        out["note"] = f"The context builder could not answer ({res.get('error')}), so sample context is shown."
    bundle = _sample_bundle()
    out.update(bundle=bundle, sample=bundle is not None)
    return out


def chip_rows(bundle: Any) -> list[dict]:
    """One dict per slice (Macro, Breadth, Cycle, Price band, Forensics), from `ContextBundle.chips()`; five 'not connected' rows
    when there is no bundle at all."""
    if bundle is not None:
        try:
            rows = list(bundle.chips())
            if len(rows) == len(SLICE_WORDS):
                return rows
        except Exception:
            pass
    return [{"slice": s, "status": "NOT_CONNECTED", "summary": "Not connected.", "source": None, "as_of": None, "quality": "MISSING"}
            for s in SLICE_WORDS]


def _details(bundle: Any, name: str) -> tuple[list[str], list[str], list[str]]:
    """(warnings, limitations, point-in-time problems) for one slice; empty when there is nothing to say."""
    if bundle is None:
        return [], [], []
    try:
        env = bundle.envelope(name)
        problems = bundle.point_in_time_problems().get(name, []) if env is not None else []
    except Exception:
        return [], [], []
    if env is None:
        return [], [], []
    return ([imp.clean(w) for w in env.warnings], [imp.clean(x) for x in env.limitations], [imp.clean(p) for p in problems])


def chips_for_report(bundle: Any) -> list[dict]:
    """Chip rows with plain-word labels, for the downloadable report."""
    if bundle is None:
        return []
    return [{"name": SLICE_WORDS.get(r["slice"], str(r["slice"]).title()), "status": STATUS_WORDS.get(r["status"], str(r["status"])),
             "summary": imp.clean(r.get("summary")), "source": r.get("source") or "none", "as_of": r.get("as_of") or "n/a"} for r in chip_rows(bundle)]


def render_chips(info: dict) -> None:
    """The panel. `info` is what `load_bundle` returned."""
    bundle, sample = info.get("bundle"), bool(info.get("sample"))
    rows = chip_rows(bundle)
    if info.get("loading"):
        rows = [{"slice": s, "status": "LOADING", "summary": "Reading this slice of context.", "source": None, "as_of": None,
                 "quality": "MISSING"} for s in SLICE_WORDS]
    st.markdown("**Context**")
    with st.container(horizontal=True):
        if sample:
            st.badge("SAMPLE context", color="orange", icon=":material/science:",
                     help="Invented values shown while the real context sources are not connected.")
        n = sum(1 for r in rows if r["status"] == "CONNECTED")
        st.badge("Loading context" if info.get("loading") else f"{n} of {len(rows)} connected", color="green" if n else "gray")
    if info.get("note"):
        st.caption(info["note"])
    cols = st.columns(len(rows))
    for col, r in zip(cols, rows):
        status = str(r.get("status") or "NOT_CONNECTED")
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{SLICE_WORDS.get(r['slice'], str(r['slice']).title())}**")
            st.badge(STATUS_WORDS.get(status, status.title()), color=STATUS_COLORS.get(status, "gray"))
            st.caption(imp.clean(r.get("summary")) or "Not connected.")
            with st.expander("Source and date"):
                st.caption(SLICE_HELP.get(r["slice"], ""))
                if status == "LOADING":
                    st.caption("The context sources are being read. This can take a few seconds the first time.")
                elif status == "NOT_CONNECTED":
                    st.caption("No source is connected for this slice, so nothing is shown rather than a guess.")
                else:
                    st.markdown(f"- Source: {imp.clean(r.get('source')) or 'unknown'}\n- As of: {r.get('as_of') or 'unknown'}\n"
                                f"- Data quality: {mf.title(r.get('quality'))}")
                warnings, limits, problems = _details(bundle, r["slice"])
                notes = warnings + limits + ([] if status == "NOT_CONNECTED" else problems)
                if notes:
                    st.markdown("\n".join(f"- {x}" for x in notes))
    st.caption(PANEL_NOTE)


def _panel(scope: Any, as_of: date) -> None:
    info = load_bundle(scope, as_of)
    if info.get("loading"):
        render_chips(info)
    else:
        render_chips(info)
        if st.session_state.get("_ctx_polling") == (scope.key(), as_of.isoformat()):
            st.session_state.pop("_ctx_polling", None)
            st.rerun()  # the slow builder just finished: redraw the page once so the report sees the bundle


_poller = st.fragment(run_every=2)(_panel)
_static = st.fragment(_panel)


def render_panel(scope: Any, as_of: date) -> dict:
    """Draws the chips. While the builder is still reading, a fragment polls every two seconds and redraws the page once when it
    finishes; afterwards the panel is static. Returns what load_bundle returned (for the report)."""
    info = load_bundle(scope, as_of)
    if info.get("loading"):
        st.session_state["_ctx_polling"] = (scope.key(), as_of.isoformat())
        _poller(scope, as_of)
    else:
        _static(scope, as_of)
    return info
