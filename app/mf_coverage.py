"""Coverage for the MiroFish dashboard: which stocks the page is about, and where its numbers come from.

Coverage is a VIEW over a study that is computed once. Choosing Nifty 50, the whole universe, a sector or one stock
never reruns the pipeline: it only selects which rows of the study are shown. Where the rows come from, in order:

  1. the engine   `mirofish.impact.views.build_scope_overview` / `build_scenario_view`   (cached here on the call);
  2. the saved run, when its event is the one on screen (its `outputs.event_impact`, filtered here to the coverage);
  3. a sample   `tests/fixtures/*.json`, invented numbers, always labelled SAMPLE.

Everything is defensive: a missing module, file or field reads as "not available" and never raises into the page.
Text is descriptive only. Nothing here says what to do with a stock.
"""

from __future__ import annotations

import inspect
import json
import re
from datetime import date
from pathlib import Path
from statistics import mean
from typing import Any, Callable

import streamlit as st

import mf_data as mf
import mf_impact as imp

SCHEMA = 1  # part of every cache key below: bump when the shape of what is cached changes
COVERAGE_YAML = mf.PROJECT_ROOT / "config" / "coverage.yaml"
FIXTURES = mf.PROJECT_ROOT / "tests" / "fixtures"

KINDS = ["Nifty 50", "Whole universe", "A sector", "One stock"]
KIND_OF = {"Nifty 50": "NIFTY50", "Whole universe": "UNIVERSE", "A sector": "SECTOR", "One stock": "STOCK"}
DEFAULT_KIND = "Whole universe"
HONESTY_FALLBACK = "Tested: no better than 12-month momentum. Scenario context only, not a forecast."
DEFAULT_SECTORS = ["Basic Materials", "Communication Services", "Consumer Cyclical", "Consumer Defensive", "Energy",
                   "Financial Services", "Healthcare", "Industrials", "Real Estate", "Technology", "Utilities"]

SOURCE_ENGINE, SOURCE_RUN, SOURCE_SAMPLE, SOURCE_NONE = "engine", "run", "sample", "none"
SOURCE_BADGE = {SOURCE_ENGINE: None, SOURCE_RUN: "From the saved run", SOURCE_SAMPLE: "SAMPLE view", SOURCE_NONE: "No data"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def sym_of(value: Any) -> str:
    """Upper-case symbol without the .NS suffix."""
    return imp.clean(value).replace(".NS", "").strip().upper()


def _filtered_kwargs(fn: Callable, **kwargs: Any) -> dict:
    """Only the keyword arguments `fn` accepts (everything when it takes **kwargs)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _stamp(module: Any) -> float:
    try:
        return Path(module.__file__).stat().st_mtime
    except Exception:
        return 0.0


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    data.pop("_fixture", None)
    return data


@st.cache_data(show_spinner=False, max_entries=8)
def _fixture_cached(name: str, mtime: float, schema: int = SCHEMA) -> dict | None:
    return _read_json(FIXTURES / name)


def fixture(name: str) -> dict | None:
    """A sample file from tests/fixtures without its `_fixture` marker, or None when it is not shipped."""
    try:
        mtime = (FIXTURES / name).stat().st_mtime
    except OSError:
        return None
    return _fixture_cached(name, mtime, SCHEMA)


# ---------------------------------------------------------------------------
# Coverage reference data (config/coverage.yaml)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _config(path: str, mtime: float, schema: int = SCHEMA) -> dict:
    try:
        import yaml
        raw = mf.as_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except Exception:
        raw = {}
    n50 = mf.as_dict(raw.get("nifty50"))
    symbols, names, aliases = [], {}, set()
    for c in mf.as_list(n50.get("constituents")):
        if isinstance(c, dict) and c.get("symbol"):
            s = sym_of(c["symbol"])
            symbols.append(s)
            names[s] = str(c.get("name") or s)
            aliases.update(sym_of(a) for a in mf.as_list(c.get("price_aliases")))
    sectors = mf.as_dict(raw.get("sectors"))
    items = [(str(i["name"]), int(mf.num(i.get("count")) or 0)) for i in mf.as_list(sectors.get("items")) if isinstance(i, dict) and i.get("name")]
    uni = mf.as_dict(raw.get("universe"))
    approx = re.search(r"\d[\d,]*", str(uni.get("union_approx") or ""))
    return {"nifty_symbols": symbols, "nifty_names": names, "nifty_all": set(symbols) | aliases,
            "nifty_as_of": str(n50.get("as_of") or ""), "nifty_point_in_time": bool(n50.get("point_in_time", False)),
            "sectors": items or [(s, 0) for s in DEFAULT_SECTORS],
            "classified": int(mf.num(sectors.get("total_classified")) or mf.num(uni.get("classified_in_latest_csv")) or 2225),
            "universe_approx": int(approx.group(0).replace(",", "")) if approx else 740}


def config() -> dict:
    try:
        mtime = COVERAGE_YAML.stat().st_mtime
    except OSError:
        mtime = 0.0
    return _config(str(COVERAGE_YAML), mtime, SCHEMA)


def sector_names() -> list[str]:
    return [n for n, _ in config()["sectors"]]


# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------

def make_scope(kind_label: str, sector: str | None = None, symbol: str | None = None):
    """A contracts `Scope` for a coverage choice, or None when the choice is incomplete (a sector or stock not picked yet)."""
    from mirofish.contracts.scope import Scope, ScopeKind

    kind = ScopeKind(KIND_OF.get(kind_label, "UNIVERSE"))
    try:
        if kind is ScopeKind.SECTOR:
            return Scope(kind=kind, sector=sector) if sector else None
        if kind is ScopeKind.STOCK:
            return Scope(kind=kind, symbol=symbol) if symbol else None
        return Scope(kind=kind)
    except ValueError:
        return None


def universe_scope():
    from mirofish.contracts.scope import Scope, ScopeKind

    return Scope(kind=ScopeKind.UNIVERSE)


# ---------------------------------------------------------------------------
# Filtering an event_impact block down to a coverage (used for the saved run and the sample)
# ---------------------------------------------------------------------------

def _stocks(ei: dict) -> list[dict]:
    return [s for s in mf.as_list(ei.get("stocks")) if isinstance(s, dict) and s.get("symbol")]


def _has_numbers(stock: dict) -> bool:
    return any(isinstance(v, dict) and mf.num(v.get("median")) is not None for v in mf.as_dict(stock.get("rel")).values())


def _aggregate_sectors(selected: list[dict], hs: list[int]) -> list[dict]:
    """Sector rows for a group of stocks: the plain average of the stocks' own figures, with the fewest past events as n."""
    groups: dict[str, list[dict]] = {}
    for s in selected:
        groups.setdefault(imp.clean(s.get("sector")) or "Unclassified", []).append(s)
    rows = []
    for name, group in groups.items():
        rel = {}
        for h in hs:
            stats = [imp.stat(s.get("rel"), h) for s in group]
            if not any(x["median"] is not None for x in stats):
                continue

            def avg(key: str, stats=stats) -> float | None:
                vals = [x[key] for x in stats if x[key] is not None]
                return round(mean(vals), 4) if vals else None
            ns = [x["n"] for x in stats if x["n"] is not None]
            rel[str(h)] = {"median": avg("median"), "p25": avg("p25"), "p75": avg("p75"), "hit_rate": avg("hit_rate"),
                           "n_events": min(ns) if ns else None}
        own = [mf.num(s.get("n_events_stock")) or 0 for s in group]
        evidence = "NONE" if not rel else "THIN" if (mean(own) if own else 0) < 3 else "SOME"
        rows.append({"sector": name, "n_stocks": len(group), "evidence": evidence, "rel": rel})
    return rows


def filter_scope(ei: dict, scope: Any, cfg: dict | None = None) -> dict:
    """The event_impact block restricted to a coverage. The market block is unchanged (it is the Nifty)."""
    kind = scope.kind.value
    if kind == "UNIVERSE":
        return ei
    cfg = cfg or config()
    stocks = _stocks(ei)
    if kind == "NIFTY50":
        chosen = [s for s in stocks if sym_of(s["symbol"]) in cfg["nifty_all"]]
    elif kind == "SECTOR":
        chosen = [s for s in stocks if imp.clean(s.get("sector")) == scope.sector]
    else:
        chosen = [s for s in stocks if sym_of(s["symbol"]) == scope.symbol]
    keep = {sym_of(s["symbol"]) for s in chosen}
    out = dict(ei)
    out["stocks"] = chosen
    out["paths"] = {k: v for k, v in mf.as_dict(ei.get("paths")).items() if sym_of(k) in keep}
    if kind == "NIFTY50":
        out["sectors"] = _aggregate_sectors(chosen, imp.horizons(ei))
        names = {r["sector"] for r in out["sectors"]}
    else:
        wanted = {scope.sector} if kind == "SECTOR" else {imp.clean(s.get("sector")) for s in chosen}
        out["sectors"] = [s for s in mf.as_list(ei.get("sectors")) if isinstance(s, dict) and imp.clean(s.get("sector")) in wanted]
        names = wanted
    out["sector_paths"] = {k: v for k, v in mf.as_dict(ei.get("sector_paths")).items() if imp.clean(k) in names}
    return out


# ---------------------------------------------------------------------------
# The engine (written elsewhere): imported lazily, called through a cache, never trusted to succeed
# ---------------------------------------------------------------------------

def engine_functions() -> tuple[Callable | None, Callable | None, Any]:
    """(build_scenario_view, build_scope_overview, module), each None when the engine module is not there."""
    try:
        from mirofish.impact import views
        build_scenario_view = getattr(views, "build_scenario_view", None)
        build_scope_overview = getattr(views, "build_scope_overview", None)
        return build_scenario_view, build_scope_overview, views
    except Exception:
        return None, None, None


@st.cache_data(show_spinner=False, max_entries=12, ttl=3600)
def _engine_overview(scope_key: str, event_type: str, as_of: str, event_date: str, direction: str, tags: tuple,
                     min_analogues: int, stamp: float, schema: int = SCHEMA) -> dict:
    """{'ok': True, 'data': dict} or {'ok': False, 'error': text}; failures are cached too, for the same ttl."""
    from mirofish.contracts.scope import Scope

    _, build, _ = engine_functions()
    if build is None:
        return {"ok": False, "error": "the study engine is not installed"}
    try:
        kwargs = _filtered_kwargs(build, event_type=event_type, as_of=date.fromisoformat(as_of),
                                  event_date=date.fromisoformat(event_date) if event_date else None,
                                  direction=direction or None, tags=tags, min_analogues=min_analogues)
        data = build(Scope.from_key(scope_key), **kwargs)
        return {"ok": True, "data": dict(data)} if isinstance(data, dict) else {"ok": False, "error": "unexpected result"}
    except Exception as exc:  # the page must stay usable whatever the engine raises
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def _request_key(req: dict) -> dict:
    return {"event_type": str(req.get("event_type") or "OTHER"), "as_of": req["as_of"].isoformat(),
            "event_date": req["event_date"].isoformat() if req.get("event_date") else "",
            "direction": str(req.get("direction") or ""), "tags": tuple(req.get("tags") or ())}


def _same_event(art: dict | None, req: dict) -> bool:
    ev = mf.event_of(art or {})
    if not ev:
        return False
    d = mf.parse_date(ev.get("event_date"))
    return d == req.get("event_date") and str(ev.get("event_type") or "").upper() == str(req.get("event_type") or "").upper()


def _sample_ei(req: dict) -> dict | None:
    raw = fixture("impact_fixture.json")
    if not raw:
        return None
    ei = json.loads(json.dumps(raw))
    ei["event_type"] = req.get("event_type") or ei.get("event_type")
    ei["as_of"] = req["as_of"].isoformat()
    return ei


def get_overview(scope: Any, req: dict | None, art: dict | None) -> dict:
    """{'ei', 'coverage', 'source', 'note'} for a coverage and an event request (`req` is None without an event)."""
    out = {"ei": None, "coverage": {}, "source": SOURCE_NONE, "note": ""}
    if not req:
        return out
    cfg = config()
    build_view, build_overview, module = engine_functions()
    if build_overview is not None:
        res = _engine_overview(scope.key(), min_analogues=int(req.get("min_analogues") or 3), stamp=_stamp(module), schema=SCHEMA,
                               **_request_key(req))
        if res.get("ok"):
            data = dict(res["data"])
            out.update(ei=data, coverage=mf.as_dict(data.pop("coverage", None)), source=SOURCE_ENGINE)
            return out
        out["note"] = f"The study engine could not answer ({res.get('error')}), so a saved run or a sample is shown."
    ei = imp.impact(art) if art and _same_event(art, req) else None
    if ei:
        out.update(ei=filter_scope(ei, scope, cfg), source=SOURCE_RUN)
        return out
    sample = _sample_ei(req)
    if sample:
        out.update(ei=filter_scope(sample, scope, cfg), source=SOURCE_SAMPLE)
    return out


# ---------------------------------------------------------------------------
# Scenario levels: one ScenarioView for a subject inside the coverage
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=24, ttl=3600)
def _engine_view(scope_key: str, event_type: str, as_of: str, event_date: str, direction: str, tags: tuple, horizon: int,
                 subject_id: str, stamp: float, schema: int = SCHEMA) -> dict:
    from mirofish.contracts.scope import Scope

    build, _, _ = engine_functions()
    if build is None:
        return {"ok": False, "error": "the study engine is not installed"}
    try:
        kwargs = _filtered_kwargs(build, event_type=event_type, as_of=date.fromisoformat(as_of),
                                  event_date=date.fromisoformat(event_date) if event_date else None,
                                  direction=direction or None, tags=tags, horizon=horizon, subject_id=subject_id or None)
        view = build(Scope.from_key(scope_key), **kwargs)
        return {"ok": True, "data": view.model_dump(mode="json")}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}


def _sample_view(scope: Any, subject_id: str | None):
    """The shipped sample view closest to the choice. Its numbers are invented and do not follow the selection."""
    from mirofish.contracts.scenario_view import ScenarioView

    kind = scope.kind.value
    if subject_id:
        kind = "SECTOR" if subject_id in sector_names() else "STOCK"
    if kind == "UNIVERSE":
        raw = fixture("scenario_view_sector.json")
        if not raw:
            return None
        raw = json.loads(json.dumps(raw))
        raw.update(subject={"kind": "BASKET", "id": "universe", "name": "All stocks with price history", "n_members": None,
                            "basket_note": "Sample basket: invented numbers."},
                   scope={"kind": "UNIVERSE", "sector": None, "symbol": None}, last_close=None, history=[], levels_abs=[],
                   baseline_band=[])
        for a in raw.get("analogues", []):
            a["path_abs"] = None
    else:
        raw = fixture({"NIFTY50": "scenario_view_nifty50.json", "SECTOR": "scenario_view_sector.json",
                       "STOCK": "scenario_view_stock.json"}[kind])
    if not raw:
        return None
    try:
        return ScenarioView.model_validate(raw)
    except Exception:
        return None


def get_view(scope: Any, req: dict | None, subject_id: str | None = None) -> dict:
    """{'view': ScenarioView | None, 'source', 'note'}. `subject_id` is a sector name or a symbol inside the coverage."""
    from mirofish.contracts.scenario_view import ScenarioView

    out = {"view": None, "source": SOURCE_NONE, "note": ""}
    if not req:
        return out
    build, _, module = engine_functions()
    if build is not None:
        res = _engine_view(scope.key(), horizon=int(req.get("horizon") or 21), subject_id=subject_id or "", stamp=_stamp(module),
                           schema=SCHEMA, **_request_key(req))
        if res.get("ok"):
            try:
                out.update(view=ScenarioView.model_validate(res["data"]), source=SOURCE_ENGINE)
                return out
            except Exception as exc:
                res = {"error": f"the view did not validate ({type(exc).__name__})"}
        out["note"] = f"The study engine could not build this view ({res.get('error')}), so a sample is shown."
    sample = _sample_view(scope, subject_id)
    if sample is not None:
        out.update(view=sample, source=SOURCE_SAMPLE)
    return out


def honesty_text(view: Any = None) -> str:
    """The honesty strip: the producer's own text when a view carries one, else the contract default."""
    text = getattr(view, "honesty_strip", None)
    if text:
        return str(text)
    return _default_honesty()


@st.cache_resource(show_spinner=False)
def _default_honesty() -> str:
    try:
        from mirofish.contracts.scenario_view import ScenarioView

        return str(ScenarioView.model_fields["honesty_strip"].default)
    except Exception:
        return HONESTY_FALLBACK


# ---------------------------------------------------------------------------
# The honest coverage line
# ---------------------------------------------------------------------------

def _cov_int(cov: dict, *names: str) -> int | None:
    for n in names:
        v = mf.num(cov.get(n))
        if v is not None:
            return int(v)
    return None


def coverage_lines(scope: Any, ei: dict | None, cov: dict, source: str, cfg: dict | None = None) -> list[str]:
    """What the chosen coverage really holds, in one or two plain sentences. Counts come from the study's own `coverage`
    block when it has them (`with_prices` of `requested`), else from the reference file and the rows that are there."""
    cfg = cfg or config()
    cov = mf.as_dict(cov)
    stocks = _stocks(ei or {})
    priced = _cov_int(cov, "with_prices", "n_priced", "n_with_prices", "priced", "n_stocks_priced")
    asked = _cov_int(cov, "requested", "n_classified")
    kind = scope.kind.value
    sample = source == SOURCE_SAMPLE
    missing = [sym_of(m) for m in mf.as_list(cov.get("nifty_members_missing"))]
    if kind == "UNIVERSE":
        n = priced if priced is not None else cfg["universe_approx"]
        head = f"~{n:,}" if priced is None else f"{n:,}"
        lines = [f"Whole universe = the {head} stocks with price history, not all {asked or cfg['classified']:,} classified."]
    elif kind == "NIFTY50":
        total = asked or len(cfg["nifty_symbols"]) or 50
        have = priced if priced is not None else sum(1 for s in stocks if _has_numbers(s))
        lines = [f"Nifty 50: {have} of {total} have prices." if not sample else f"Nifty 50: {have} of {total} are in this sample.",
                 "The list is today's members applied to past dates, not the members of that day."]
        if missing:
            lines.append(f"No price history for: {', '.join(missing)}.")
    elif kind == "SECTOR":
        count = asked or dict(cfg["sectors"]).get(scope.sector or "", 0)
        have = priced if priced is not None else (None if sample else len(stocks))
        lines = [(f"{scope.sector}: {have} of {count} classified stocks have prices." if have is not None and count else
                  f"{scope.sector}: {count} classified stocks." if count else f"{scope.sector}.")]
    else:
        row = next((s for s in stocks if sym_of(s["symbol"]) == scope.symbol), None)
        lines = [f"{scope.symbol}: in the study, sector {imp.clean(row.get('sector')) or 'unknown'}." if row else
                 f"{scope.symbol}: not in the study (no price history, or no past event with its prices), so there is nothing to show."]
    if sample:
        lines.append("Sample data: counts and figures here are invented.")
    return lines


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------

def stock_choices(ei: dict | None) -> dict[str, str]:
    """{symbol: 'SYMBOL  Company'} for the type-ahead, from the universe overview. Typing matches the symbol or the name."""
    out = {}
    for s in sorted(_stocks(ei or {}), key=lambda x: -(mf.num(x.get("traded_value")) or 0.0)):
        sym = sym_of(s["symbol"])
        out[sym] = f"{sym}  {imp.clean(s.get('name'))}".strip()
    return out


def render_controls(stock_options: Callable[[], dict[str, str]]) -> Any:
    """The coverage selector: Nifty 50, Whole universe, A sector or One stock, and the second control each one needs.
    `stock_options` is called only when One stock is chosen (it may read the study). Returns a Scope, or None when incomplete."""
    st.segmented_control("Coverage", KINDS, key="cov_kind", required=True,
                         help="Which stocks the answer is about. Changing it only changes the view, the study is not rerun.")
    kind = st.session_state.get("cov_kind") or DEFAULT_KIND
    sector = symbol = None
    if kind == "A sector":
        names = sector_names()
        if st.session_state.get("cov_sector") not in names:
            st.session_state["cov_sector"] = names[0]
        sector = st.selectbox("Sector", names, key="cov_sector")
    elif kind == "One stock":
        choices = stock_options()
        if not choices:
            st.caption("No stock list is available yet. Run the study, or pick another coverage.")
        else:
            if st.session_state.get("cov_stock") not in choices:
                st.session_state["cov_stock"] = next(iter(choices))
            symbol = st.selectbox("Stock (type a symbol or a company name)", list(choices), key="cov_stock",
                                  format_func=lambda s: choices.get(s, s))
    return make_scope(kind, sector, symbol)
