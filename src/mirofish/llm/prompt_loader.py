"""Jinja2 prompt template loading.

Prompts live in versioned .j2 files rather than Python string literals so they
can be diffed, reviewed, and A/B tested independently of the code that calls
them - which matters when a prompt change silently shifts model behaviour.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound

from mirofish.core.exceptions import ConfigError

log = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache(maxsize=1)
def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(PROMPT_DIR)),
        undefined=StrictUndefined,   # a missing variable is a bug, not a blank
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


def render_prompt(template_name: str, **variables: Any) -> str:
    if not template_name:
        raise ConfigError("no prompt template specified for this agent")
    if not template_name.endswith(".j2"):
        template_name = f"{template_name}.j2"
    try:
        return _env().get_template(template_name).render(**variables)
    except TemplateNotFound as exc:
        raise ConfigError(
            f"prompt template '{template_name}' not found in {PROMPT_DIR}"
        ) from exc


def available_prompts() -> list[str]:
    if not PROMPT_DIR.exists():
        return []
    return sorted(p.name for p in PROMPT_DIR.glob("*.j2"))
