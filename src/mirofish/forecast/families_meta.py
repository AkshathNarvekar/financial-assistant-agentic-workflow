"""Presentation facts about event families: group, origin (India, US, global), a plain-words description and why it matters for Indian stocks.

Read from config/event_families.yaml. Unknown families get a safe default from their name, so a new family never breaks a page.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

GROUP_ORDER = ("india_policy", "india_data", "india_political", "us_spillover", "global_shock")
TITLE_PRIORITY = ["fed_rate", "rbi_rate", "in_budget", "in_election", "fomc_statement", "cpi", "core_cpi", "nfp"]   # which of equal-weight releases leads a title
INDIA_GROUPS = {"india_policy", "india_data", "india_political"}
ORIGIN_LABEL = {"IN": "India", "US": "US", "GLOBAL": "Global"}
_DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "event_families.yaml"


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> dict[str, Any]:
    import yaml

    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        raw = {}
    return {"groups": raw.get("groups") or {}, "families": raw.get("families") or {}}


def table(path: Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else _DEFAULT_PATH
    try:
        return _load(str(p), p.stat().st_mtime)
    except OSError:
        return {"groups": {}, "families": {}}


def _guess_group(family: str) -> tuple[str, str]:
    if family.startswith(("in_", "rbi_")):
        return "india_data", "IN"
    if family.startswith("shock_"):
        return "global_shock", "GLOBAL"
    return "us_spillover", "US"


def info(family: str, path: Path | None = None) -> dict[str, Any]:
    """label, group, group_label, origin, origin_label, what, why, channels, is_india for a family (defaults when unknown)."""
    t = table(path)
    f = t["families"].get(family)
    group, origin = (f["group"], f.get("origin", "US")) if f else _guess_group(family)
    f = f or {}
    return {"family": family, "label": f.get("label") or family.replace("_", " ").capitalize(), "group": group,
            "group_label": t["groups"].get(group) or group.replace("_", " ").capitalize(), "origin": origin, "origin_label": ORIGIN_LABEL.get(origin, origin),
            "what": f.get("what", ""), "why": f.get("why", ""), "channels": list(f.get("channels") or []), "is_india": group in INDIA_GROUPS}


def lead_family(families: str) -> str:
    """The family that names a situation: Indian families first, then by influence weight, then name."""
    from mirofish.events import situations as sit

    fams = [f for f in families.split("|") if f]
    if not fams:
        return ""
    return sorted(fams, key=lambda f: (not info(f)["is_india"], -sit.family_weight(f), TITLE_PRIORITY.index(f) if f in TITLE_PRIORITY else 99, f))[0]


def situation_group(families: str) -> str:
    """'india' when any family is Indian, else 'global'; used to sort a calendar India first."""
    return "india" if any(info(f)["is_india"] for f in families.split("|") if f) else "global"
