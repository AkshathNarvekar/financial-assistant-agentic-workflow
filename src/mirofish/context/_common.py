"""Small helpers shared by the context adapters and the builder."""

from __future__ import annotations

import re
from typing import Any

from mirofish.contracts.base import DataQuality
from mirofish.contracts.context_in import ConnectionStatus, ContextSlice, Envelope

#: Wording that must never appear in anything the context layer produces.
FORBIDDEN_WORDING = re.compile(r"\b(buy|sell|target|stop[- ]?loss|trade view)\b", re.IGNORECASE)

SUMMARY_MAX = 300


def one_line(text: str, limit: int = SUMMARY_MAX) -> str:
    """Collapse whitespace to one line and cut to the envelope's summary limit."""
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 3].rstrip() + "..."


def not_connected(slice_: ContextSlice | str, reason: str, limitations: list[str] | None = None) -> Envelope:
    """An honest 'nothing here' envelope. The reason goes into ``warnings``."""
    return Envelope(
        slice=ContextSlice(slice_),
        status=ConnectionStatus.NOT_CONNECTED,
        quality=DataQuality.MISSING,
        summary=one_line(f"Not connected: {reason}"),
        warnings=[reason],
        limitations=list(limitations or []),
    )


def rewrite(env: Envelope, **changes: Any) -> Envelope:
    """Copy of ``env`` with fields changed, re-validated."""
    data = env.model_dump(mode="json")
    data.update(changes)
    return Envelope.model_validate(data)
