"""Reading run artifacts for the dashboard.

Everything here is defensive on purpose: the artifact schema is still moving (fields get
renamed, agents are added), so every accessor returns a default instead of raising and the
views say "not available in this run" rather than crash.

Speed: a run artifact can be 15 MB (raw price series inside market_data), and a runs folder
can hold hundreds of megabytes. Listing therefore reads only the small `summary` block at the
head of each file, and both listing and loading are cached on (path, mtime, size).
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
NA = "not available in this run"

DIRECTION_COLORS = {
    "STRONG_BULLISH": "green", "BULLISH": "green", "NEUTRAL": "gray",
    "BEARISH": "red", "STRONG_BEARISH": "red",
}
DIRECTION_WORDS = {
    "STRONG_BULLISH": "Strongly positive", "BULLISH": "Positive", "NEUTRAL": "Neutral",
    "BEARISH": "Negative", "STRONG_BEARISH": "Strongly negative",
}
LAYER_NAMES = {1: "Data", 2: "Analytics", 3: "Intelligence", 4: "Expert swarm", 5: "Decision"}
HORIZONS = (1, 5, 21, 63)

# Instruction-style wording the dashboard never shows, even if an older artifact carries it.
_FORBIDDEN = re.compile(
    r"(?<![\w-])(?:buy|sell|overweight|underweight|accumulate|allocate|allocation|rebalance|"
    r"go long|go short|position[- ]siz\w*|exposure|add to|take profits?|price targets?|target prices?|stop[- ]?loss(?:es)?|"
    r"(?:entry|exit) (?:price|point|level))(?![\w-])",
    re.IGNORECASE,
)
_FIXTURE_MARK = re.compile(r"fixture|pytest|(?:^|[_\-\s])test(?:$|[_\-\s])", re.IGNORECASE)


def runs_dir() -> Path:
    """Where run artifacts live. MIROFISH_RUNS_DIR overrides it (used by the tests)."""
    override = os.environ.get("MIROFISH_RUNS_DIR")
    return Path(override) if override else PROJECT_ROOT / "data" / "runs"


# ---------------------------------------------------------------------------
# Tiny safe accessors
# ---------------------------------------------------------------------------

def get(obj: Any, *path: str, default: Any = None) -> Any:
    """Nested .get that never raises and treats None as missing."""
    cur = obj
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
        if cur is None:
            return default
    return cur


def as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def num(value: Any) -> float | None:
    """A finite float or None. Bools and numeric strings are not numbers here."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def pct(value: Any, digits: int = 0) -> str:
    n = num(value)
    return NA if n is None else f"{n:.{digits}%}"


def signed(value: Any, digits: int = 1, suffix: str = "%") -> str:
    """A value that is already in percent (for example +4.0 meaning +4.0%)."""
    n = num(value)
    return "n/a" if n is None else f"{n:+.{digits}f}{suffix}"


def title(value: Any) -> str:
    return NA if value in (None, "") else str(value).replace("_", " ").title()


def direction_word(value: Any) -> str:
    return DIRECTION_WORDS.get(str(value), title(value))


def safe_text(value: Any) -> str:
    """Free text from an artifact, with any instruction-style wording redacted."""
    if value is None:
        return ""
    return _FORBIDDEN.sub("[removed]", str(value))


def safe_lines(values: Any) -> list[str]:
    """List of free-text lines; lines carrying instruction-style wording are dropped."""
    out = []
    for v in as_list(values):
        text = "" if v is None else str(v)
        if text and not _FORBIDDEN.search(text):
            out.append(text)
    return out


# ---------------------------------------------------------------------------
# Loading artifacts
# ---------------------------------------------------------------------------

_HEAVY_KEYS = ("series", "index_series")  # raw price history, megabytes that no view shows
_HEAD_BYTES = 262_144


def _trim(artifact: dict) -> dict:
    market = get(artifact, "outputs", "market_data")
    if isinstance(market, dict):
        for key in _HEAVY_KEYS:
            market.pop(key, None)
    return artifact


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not ("outputs" in data or "summary" in data):
        return None
    return _trim(data)


def _read_summary(path: Path) -> dict | None:
    """The `summary` block only. Artifacts write it first, so the head of the file is enough;
    anything else falls back to a full read."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            head = fh.read(_HEAD_BYTES)
    except OSError:
        return None
    m = re.search(r'"summary"\s*:\s*(?=\{)', head)
    if m:
        try:
            value, _ = json.JSONDecoder().raw_decode(head, m.end())
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    art = _read(path)
    return None if art is None else as_dict(art.get("summary")) or {"run_id": path.stem}


@st.cache_data(show_spinner=False, max_entries=4)
def _load_cached(path: str, mtime: float, size: int) -> dict | None:
    return _read(Path(path))


def load_run(path: str | Path) -> dict | None:
    """Load one artifact; None when the file is missing, unreadable or not a run artifact."""
    p = Path(path)
    try:
        stat = p.stat()
    except OSError:
        return None
    return _load_cached(str(p), stat.st_mtime, stat.st_size)


@st.cache_data(show_spinner=False)
def expected_agents() -> int:
    """How many agents a complete run has, from config/dag.yaml."""
    try:
        import yaml
        spec = yaml.safe_load((PROJECT_ROOT / "config" / "dag.yaml").read_text(encoding="utf-8"))
        return len(as_dict(as_dict(spec).get("agents"))) or 20
    except Exception:
        return 20


def run_mode(summary: dict) -> str:
    """'Offline demo' | 'Demo data + AI model' | 'Live' | 'Mode unknown' from a run summary."""
    if "offline" not in summary:
        return "Mode unknown"
    if summary.get("offline"):
        return "Demo data + AI model" if summary.get("llm_when_offline") and (summary.get("llm_calls") or 0) > 0 else "Offline demo"
    return "Live"


def _summary_row(summary: dict, path: str) -> dict:
    event = summary.get("event") if isinstance(summary.get("event"), dict) and summary["event"].get("title") else None
    succeeded = as_list(summary.get("agents_succeeded"))
    failed = as_dict(summary.get("agents_failed"))
    skipped = as_dict(summary.get("agents_skipped"))
    run_id = str(summary.get("run_id") or Path(path).stem)
    return {
        "path": path, "run_id": run_id, "as_of": str(summary.get("as_of") or ""),
        "mode": {"Offline demo": "offline demo", "Demo data + AI model": "demo data + AI", "Live": "live"}.get(run_mode(summary), "unknown"),
        "event": event, "n_ok": len(succeeded), "n_failed": len(failed), "n_skipped": len(skipped),
        "duration_s": num(summary.get("duration_seconds")),
        "looks_like_test": bool(_FIXTURE_MARK.search(run_id) or _FIXTURE_MARK.search(Path(path).stem)),
    }


ROW_SCHEMA = 2  # bump when the row fields change: part of the cache key, so an old server never serves old-shaped rows


@st.cache_data(show_spinner=False)
def _row_cached(path: str, mtime: float, size: int, schema: int = ROW_SCHEMA) -> dict | None:
    summary = _read_summary(Path(path))
    return None if summary is None else _summary_row(summary, path)


def is_good(row: dict, expected: int | None = None) -> bool:
    """A complete run: every agent ran, none failed, not a test artifact."""
    need = expected or expected_agents()
    return row["n_ok"] >= need and row["n_failed"] == 0 and not row["looks_like_test"]


MANIFEST_SUFFIX = ".manifest.json"


def is_manifest(path: Path | str) -> bool:
    """True for `<run_id>.manifest.json`, the governance record that sits beside an artifact."""
    return str(path).lower().endswith(MANIFEST_SUFFIX)


@st.cache_data(show_spinner=False, max_entries=16)
def _manifest_cached(path: str, mtime: float) -> str | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = data.get("manifest_hash") if isinstance(data, dict) else None
    return str(value) if value else None


def manifest_hash(art: dict | None, artifact_path: str | Path | None = None) -> str | None:
    """The run record's hash: from the artifact summary when it carries one, else from the sidecar file next to it."""
    entry = get(art or {}, "summary", "manifest")
    value = entry.get("manifest_hash") if isinstance(entry, dict) else None
    if value:
        return str(value)
    if artifact_path:
        side = Path(artifact_path).with_suffix("").with_name(Path(artifact_path).stem + MANIFEST_SUFFIX)
        try:
            return _manifest_cached(str(side), side.stat().st_mtime)
        except OSError:
            return None
    return None


def run_record_line(art: dict | None, artifact_path: str | Path | None = None) -> str | None:
    """'Run record: a1b2c3d4e5f6' (the first 12 characters of the manifest hash), or None when the run has no manifest."""
    h = manifest_hash(art, artifact_path)
    return f"Run record: {h[:12]}" if h else None


def list_runs() -> tuple[list[dict], int]:
    """(rows newest first, count of .json files that are not readable run artifacts)."""
    folder = runs_dir()
    rows, bad = [], 0
    if not folder.is_dir():
        return rows, bad
    for p in folder.glob("*.json"):
        if is_manifest(p):
            continue  # the run record written beside each artifact, not an artifact itself
        try:
            st_ = p.stat()
        except OSError:
            continue
        row = _row_cached(str(p), st_.st_mtime, st_.st_size, ROW_SCHEMA)
        if row is None:
            bad += 1
        else:
            rows.append(normalise_row(dict(row, path=str(p), mtime=st_.st_mtime, size_mb=st_.st_size / 1e6)))
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    need = expected_agents()
    for r in rows:
        r["good"] = is_good(r, need)
    return rows, bad


_ROW_DEFAULTS = {"path": "", "run_id": "unknown", "as_of": "", "mode": "unknown", "event": None, "n_ok": 0, "n_failed": 0,
                 "n_skipped": 0, "duration_s": None, "looks_like_test": False, "mtime": 0.0, "size_mb": 0.0, "good": False}


def normalise_row(row: dict) -> dict:
    """Every field present, whatever shape the row came in (older cache entries, hand-made rows)."""
    out = dict(_ROW_DEFAULTS)
    out.update({k: v for k, v in as_dict(row).items() if v is not None or k in ("event", "duration_s")})
    if not isinstance(out["event"], dict):
        out["event"] = None
    return out


def run_label(row: dict) -> str:
    row = normalise_row(row)
    what = safe_text(as_dict(row["event"]).get("title") or "Market view")[:48]
    flag = "" if row["good"] else "  [incomplete]"
    return f"{row['as_of'] or '?'}  |  {what}  |  {row['mode']}  |  {str(row['run_id'])[-12:]}{flag}"


# ---------------------------------------------------------------------------
# Derived views of one artifact
# ---------------------------------------------------------------------------

def outputs(art: dict) -> dict:
    return as_dict(art.get("outputs"))


def output(art: dict, name: str) -> dict:
    return as_dict(outputs(art).get(name))


def summary_of(art: dict) -> dict:
    return as_dict(art.get("summary"))


def event_of(art: dict) -> dict | None:
    ev = get(art, "summary", "event")
    if not isinstance(ev, dict) or not ev.get("title"):
        ev = get(art, "outputs", "event_analogue", "event")
    return ev if isinstance(ev, dict) and ev.get("title") else None


def parse_date(value: Any):
    from datetime import date
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def evidence_chain(art: dict) -> list[dict]:
    """The explanation's full chain when present, otherwise evidence gathered from every agent."""
    chain = [e for e in as_list(get(art, "outputs", "explanation", "full_evidence_chain")) if isinstance(e, dict)]
    if chain:
        return chain
    out = []
    for name, o in outputs(art).items():
        for e in as_list(as_dict(o).get("evidence")):
            if isinstance(e, dict):
                out.append(dict(e, source_agent=e.get("source_agent", name)))
    return out


def quality_by_agent(art: dict) -> dict[str, str]:
    return {name: str(as_dict(o).get("quality", "")) for name, o in outputs(art).items()}


def quality_counts(art: dict) -> dict[str, list[str]]:
    """Agents grouped as REAL (local, live or cached data), SYNTHETIC or MISSING."""
    groups: dict[str, list[str]] = {"REAL": [], "SYNTHETIC": [], "MISSING": []}
    for name, q in quality_by_agent(art).items():
        key = q.upper()
        groups["SYNTHETIC" if key == "SYNTHETIC" else "MISSING" if key == "MISSING" else "REAL"].append(name)
    return {k: sorted(v) for k, v in groups.items()}


def confidence_kind(decision: dict, consensus: dict) -> tuple[str, bool]:
    source = str(decision.get("confidence_source") or "").lower()
    calibrated = (source == "calibrated") or (not source and consensus.get("is_calibrated") is True)
    return ("Calibrated" if calibrated else "RAW, uncalibrated"), calibrated


def analogue_band(obj: dict) -> tuple[float, float] | None:
    """Numeric (low, high) band carried by a scenario itself, if it has one under any plausible name."""
    for key, value in {k: v for k, v in as_dict(obj).items() if "analog" in k.lower() and v is not None}.items():
        if isinstance(value, dict):
            lo = next((num(value[k]) for k in value if k.lower() in ("low", "lo", "min", "p10", "p05", "p25", "lower") and num(value[k]) is not None), None)
            hi = next((num(value[k]) for k in value if k.lower() in ("high", "hi", "max", "p90", "p95", "p75", "upper") and num(value[k]) is not None), None)
            if lo is not None and hi is not None:
                return lo, hi
        if isinstance(value, (list, tuple)) and len(value) == 2 and all(num(v) is not None for v in value):
            return float(min(value)), float(max(value))
    return None


def stat_at(stats: Any, horizon: int) -> dict:
    return next((s for s in as_list(stats) if isinstance(s, dict) and s.get("horizon_days") == horizon), {})


def nearest_horizon(analogue: dict, horizon: Any) -> int | None:
    horizons = [h for h in as_list(analogue.get("horizons")) if isinstance(h, int)] or list(HORIZONS)
    h = num(horizon)
    return None if h is None else min(horizons, key=lambda x: abs(x - h))


def scenario_band(analogue: dict, scenario: dict) -> tuple[float, float, str] | None:
    """(low, high, label) for a scenario's horizon: the past-event middle half when the study has enough
    matches, otherwise the middle half of all days. Label says which one it is."""
    own = analogue_band(scenario)
    if own:
        return own[0], own[1], "past-event band"
    if not analogue:
        return None
    h = nearest_horizon(analogue, scenario.get("horizon_days"))
    if h is None:
        return None
    ev, base = stat_at(analogue.get("analogue_stats"), h), stat_at(analogue.get("baseline_stats"), h)
    enough = (not analogue.get("low_sample")) and (ev.get("n") or 0) >= (analogue.get("min_analogues") or 3)
    for stat, label in ((ev, "past-event middle half"), (base, "all-days middle half")):
        if stat is ev and not enough:
            continue
        lo, hi = num(stat.get("p25")), num(stat.get("p75"))
        if lo is not None and hi is not None:
            return lo, hi, label
    return None


def band_text(band: tuple | None) -> str:
    return "n/a" if not band else f"{band[0]:+.1f}% to {band[1]:+.1f}%"
