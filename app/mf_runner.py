"""Runs the pipeline in-process for the dashboard, through the same Orchestrator the CLI uses.

Mirrors `mirofish.cli.run`: get_config -> Orchestrator(config) -> orchestrator.run(as_of, offline).
The event form is only offered when the installed package has an EventShock contract and the
orchestrator accepts it, so this file keeps working while that contract is still being added.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable

SRC = Path(__file__).resolve().parents[1] / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import mf_data  # noqa: E402

# Mirrors mirofish.contracts.shock.ShockType; a unit test keeps the two in step. Kept here so the
# page can draw its form without importing the package (about a second).
EVENT_TYPES = ["RATE_DECISION", "BUDGET", "ELECTION", "GEOPOLITICAL", "GLOBAL_SHOCK", "SHORT_SELLER_REPORT",
               "CORPORATE_GOVERNANCE", "REGULATORY", "EARNINGS_SHOCK", "OTHER"]
_EVENT_FIELD_NAMES = {
    "title": ("title", "headline", "name"),
    "description": ("description", "text", "summary", "body", "details"),
    "event_type": ("event_type", "type", "category", "kind"),
    "event_date": ("event_date", "date", "occurred_on", "as_of"),
    "symbols": ("symbols", "tickers", "affected_symbols"),
    "sectors": ("sectors", "affected_sectors"),
    "direction": ("direction",),
    "tags": ("tags",),
}
DIRECTIONS = ("UP", "DOWN", "HOLD", "NONE")
CATALOGUE = mf_data.PROJECT_ROOT / "config" / "events.yaml"


def type_label(value: str) -> str:
    return str(value).replace("_", " ").capitalize()


def warm_imports() -> None:
    """Import the heavy modules on a background thread so the page can draw while they load."""
    def work() -> None:
        try:
            import pandas  # noqa: F401
            from mirofish.core import orchestrator  # noqa: F401
        except Exception:
            pass
    import threading
    threading.Thread(target=work, name="mirofish-warm-imports", daemon=True).start()


def presets() -> list[dict]:
    """Catalogue events usable as presets, newest first. A missing or odd file reads as no presets."""
    try:
        import yaml
        raw = yaml.safe_load(CATALOGUE.read_text(encoding="utf-8")) or {}
    except Exception:
        return []
    out = []
    for e in mf_data.as_list(mf_data.as_dict(raw).get("events")):
        if not isinstance(e, dict) or not e.get("title") or not e.get("event_date"):
            continue
        d = mf_data.parse_date(e["event_date"])
        if d is None or e.get("event_type") not in EVENT_TYPES:
            continue
        direction = str(e.get("direction") or "").upper()
        out.append({"id": str(e.get("id") or e["title"]), "title": str(e["title"]), "description": str(e.get("description") or ""),
                    "event_type": e["event_type"], "event_date": d, "after_close": bool(e.get("after_close")),
                    "direction": direction if direction in DIRECTIONS else None,
                    "tags": [str(t).lower() for t in mf_data.as_list(e.get("tags")) if t]})
    return sorted(out, key=lambda x: x["event_date"], reverse=True)


def catalogue_flags(title: str, event_date: Any) -> dict:
    """The catalogue's after_close flag for an event with the same title and date, else {}."""
    d = mf_data.parse_date(event_date)
    for p in presets():
        if p["title"].strip().lower() == str(title).strip().lower() and p["event_date"] == d:
            return {"after_close": p["after_close"]}
    return {}


LLM_KEYS = ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY")


def live_status() -> tuple[bool, str]:
    """(available, reason). The AI model needs one provider key (OpenRouter, Gemini or OpenAI) in the environment."""
    if not any(os.environ.get(k) for k in LLM_KEYS):
        try:  # building the config loads the project's own environment file; the key is never read here
            from mirofish.core.config import get_config
            get_config()
        except Exception:
            pass
    have = [k.split("_")[0].title() for k in LLM_KEYS if os.environ.get(k)]
    if have:
        return True, f"AI model key found ({', '.join(have)})."
    return False, ("The AI model is disabled because no OPENROUTER_API_KEY, GEMINI_API_KEY or OPENAI_API_KEY is set. "
                   "Add one to mirofish/.env and restart the app.")


# ---------------------------------------------------------------------------
# Event support (optional)
# ---------------------------------------------------------------------------

def event_support() -> dict | None:
    """{'cls': EventShock, 'param': name of the Orchestrator.run argument, 'types': [...]} or None."""
    try:
        from mirofish.contracts.shock import EventShock
        from mirofish.core.orchestrator import Orchestrator
    except Exception:
        return None
    params = inspect.signature(Orchestrator.run).parameters
    param = next((p for p in ("event", "shock", "event_shock") if p in params), None)
    if param is None:
        return None
    return {"cls": EventShock, "param": param, "types": list(EVENT_TYPES)}


def build_event(support: dict, form: dict) -> Any:
    """Map the form onto whatever field names the EventShock contract uses; raises ValueError if it cannot."""
    cls = support["cls"]
    fields = cls.model_fields
    values: dict[str, Any] = {}
    for logical, names in _EVENT_FIELD_NAMES.items():
        value = form.get(logical)
        if value in (None, "", []):
            continue
        name = next((n for n in names if n in fields), None)
        if name is None:
            continue
        values[name] = value
    try:
        return cls(**values)
    except Exception as exc:
        raise ValueError(f"The event could not be built: {exc}") from exc


def parse_list(text: str) -> list[str]:
    return [t.strip() for t in re.split(r"[,\n;]", text or "") if t.strip()]


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

class _WaveLog(logging.Handler):
    """Turns the orchestrator's 'wave N | running a, b' log lines into progress callbacks."""

    def __init__(self, on_wave: Callable[[int, list[str]], None], on_skip: Callable[[str], None]):
        super().__init__(level=logging.INFO)
        self.on_wave, self.on_skip = on_wave, on_skip

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            m = re.match(r"wave (\d+) \| running (.*)", msg)
            if m:
                self.on_wave(int(m.group(1)), [a.strip() for a in m.group(2).split(",")])
            elif " | SKIP " in msg:
                self.on_skip(msg)
        except Exception:
            pass


def run_pipeline(
    as_of: date,
    offline: bool,
    event_form: dict | None = None,
    on_wave: Callable[[int, int, list[str]], None] | None = None,
    on_skip: Callable[[str], None] | None = None,
    ai: bool = False,
    timeout_s: float | None = None,
) -> Path:
    """Run the full pipeline and return the path of the saved run artifact.

    `ai=True` with `offline=True` is the demo hybrid: local data, the language model still used. `timeout_s` caps the whole run."""
    from mirofish.core.config import get_config
    from mirofish.core.orchestrator import Orchestrator
    from mirofish.core.telemetry import summarise

    config = get_config()
    folder = mf_data.runs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    run_cfg = config.settings.setdefault("run", {})
    old_dir = run_cfg.get("artifact_dir")
    run_cfg["artifact_dir"] = str(folder)  # one place for runs, also under test
    if offline:
        config.offline = True

    orchestrator = Orchestrator(config)
    kwargs: dict[str, Any] = {"as_of": as_of, "offline": offline or None}
    if offline and ai:
        kwargs["llm_when_offline"] = True
    support = event_support()
    if event_form and support:
        kwargs[support["param"]] = build_event(support, event_form)

    total = len(orchestrator.plan.waves)
    handler = _WaveLog(lambda i, names: on_wave and on_wave(i, total, names), lambda m: on_skip and on_skip(m))
    logger = logging.getLogger("mirofish.core.orchestrator")
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        coro = orchestrator.run(**kwargs)
        ctx = asyncio.run(asyncio.wait_for(coro, timeout_s) if timeout_s else coro)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        if old_dir is None:
            run_cfg.pop("artifact_dir", None)
        else:
            run_cfg["artifact_dir"] = old_dir

    path = folder / f"{ctx.run_id}.json"
    if not path.exists():  # the orchestrator writes it; this covers a run with persistence switched off
        payload = ctx.to_dict()
        payload["telemetry_summary"] = summarise(ctx.telemetry)
        payload["execution_plan"] = orchestrator.plan.waves
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


AI_RUN_TIMEOUT_S = 180.0  # a healthy AI run takes about 75 s; the cap only guards against a stuck provider


def run_with_fallback(as_of: date, ai: bool, event_form: dict | None = None, on_wave=None, on_skip=None) -> tuple[Path, str]:
    """Demo-safe run: with the AI model on, a failure or a timeout falls back to the offline run, so the screen never stays empty.
    Returns (artifact path, note); the note is empty when nothing had to fall back."""
    if ai:
        import queue
        import threading
        import time

        events: queue.Queue = queue.Queue()
        box: dict[str, Any] = {}

        def work() -> None:
            try:
                box["path"] = run_pipeline(as_of, True, event_form, lambda *a: events.put(("wave", a)), lambda m: events.put(("skip", m)),
                                           ai=True)
            except Exception as exc:  # noqa: BLE001 - reported below as the reason for the fallback
                box["error"] = exc

        worker = threading.Thread(target=work, daemon=True, name="mirofish-ai-run")
        worker.start()
        deadline = time.monotonic() + AI_RUN_TIMEOUT_S
        while worker.is_alive() and time.monotonic() < deadline:  # UI callbacks run here, on the caller's thread
            try:
                kind, payload = events.get(timeout=0.5)
                (on_wave and on_wave(*payload)) if kind == "wave" else (on_skip and on_skip(payload))
            except queue.Empty:
                pass
        while not events.empty():
            kind, payload = events.get_nowait()
            (on_wave and on_wave(*payload)) if kind == "wave" else (on_skip and on_skip(payload))
        if "path" in box:
            return box["path"], ""
        # A blocked model call cannot be cancelled, so the stuck worker is abandoned and the offline run starts at once.
        reason = f"failed ({type(box['error']).__name__})" if "error" in box else "timed out"
        path = run_pipeline(as_of, True, event_form, on_wave, on_skip)
        return path, f"The AI-model run {reason}, so the offline rule-based run is shown instead."
    return run_pipeline(as_of, True, event_form, on_wave, on_skip), ""
