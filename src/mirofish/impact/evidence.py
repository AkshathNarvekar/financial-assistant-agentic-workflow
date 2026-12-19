"""Evidence labelling shared by the event_impact agent and the scenario views.

Pure functions, no I/O except reading ``docs/impact_validation.json``. They live here
(not in the agent module) so ``mirofish.impact`` never imports the agents package.
``event_impact_agent`` re-exports the names it always had.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

THIN_BELOW = 5
VALIDATION_REL = "docs/impact_validation.json"
LEVELS: tuple[str, ...] = ("NONE", "THIN", "SOME", "STRONG")

#: Fractions of the expected data that must be present before a level is allowed.
CEILING_SOME_FROM = 0.25       # below this share of the expected data: THIN at most
CEILING_STRONG_FROM = 0.50     # below this share: SOME at most


def evidence_level(n_events: int, validated: bool = False) -> str:
    """NONE / THIN / SOME; STRONG only when the validation report says the headline passed."""
    if n_events <= 0:
        return "NONE"
    if n_events < THIN_BELOW:
        return "THIN"
    return "STRONG" if validated else "SOME"


def data_ceiling(present: int | float, total: int | float) -> str:
    """Highest evidence level the data coverage allows.

    ``present`` out of ``total`` expected data points (events with the subject's own
    prices, members of a basket with prices, ...). Nothing present gives ``NONE``; less
    than a quarter present gives ``THIN``; less than half gives ``SOME``; otherwise
    ``STRONG`` (no cap). A non-positive ``total`` means nothing was expected, so no data
    to rely on: ``NONE``.
    """
    try:
        present, total = float(present), float(total)
    except (TypeError, ValueError):
        return "NONE"
    if total <= 0 or present <= 0:
        return "NONE"
    frac = min(1.0, present / total)
    if frac < CEILING_SOME_FROM:
        return "THIN"
    if frac < CEILING_STRONG_FROM:
        return "SOME"
    return "STRONG"


def cap_evidence(level: str, ceiling: str) -> str:
    """The lower of two evidence levels."""
    return LEVELS[min(LEVELS.index(level), LEVELS.index(ceiling))]


def _report(root: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((Path(root) / VALIDATION_REL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def validation_passed(root: Path) -> bool:
    """True only if docs/impact_validation.json exists and records a passed headline."""
    data = _report(root)
    verdict = data.get("verdict") if data else None
    if not (isinstance(verdict, dict) and verdict.get("headline_passed") is True):
        return False
    # Display policy (added after seeing the 149-event run, so it is stricter than the
    # pre-registered rule, never looser): STRONG also needs the model to beat 12-month
    # momentum with a paired interval that excludes zero. A pass by 0.002 is not STRONG.
    try:
        low = verdict["headline"]["model_minus_momentum_ci"][0]
        return bool(low is not None and low > 0)
    except (KeyError, IndexError, TypeError):
        return False


def validation_caveat(root: Path) -> str | None:
    """The plain-language caveat stored with the validation verdict, if any."""
    data = _report(root)
    try:
        cav = data["verdict"].get("caveat")  # type: ignore[index]
        return cav if isinstance(cav, str) and cav else None
    except (KeyError, AttributeError, TypeError):
        return None


def validation_summary(root: Path) -> dict[str, str | None]:
    """label / caveat / honesty strip derived from the report, so a changed report
    changes the wording. Without a report nothing is claimed as tested."""
    data = _report(root)
    verdict = data.get("verdict") if data else None
    if not isinstance(verdict, dict):
        return {
            "label": None,
            "caveat": None,
            "honesty_strip": "Not yet tested against simple baselines. "
                             "Scenario context only, not a forecast.",
        }
    raw = verdict.get("label")
    label = (raw[:1].upper() + raw[1:]) if isinstance(raw, str) and raw else None
    caveat = verdict.get("caveat") if isinstance(verdict.get("caveat"), str) else None
    if validation_passed(root):
        strip = ("Tested: beat 12-month momentum on past events (see the validation report). "
                 "Scenario context only, not a forecast.")
    else:
        strip = ("Tested: no better than 12-month momentum. "
                 "Scenario context only, not a forecast.")
    return {"label": label, "caveat": caveat, "honesty_strip": strip}
