"""One port (a structural Protocol) per context slice.

Every adapter, whether it calls another agent over HTTP, computes the slice from
local data, or serves a sample, exposes the same call:

    get(scope, as_of) -> Envelope

An adapter never raises for "I have nothing": it returns an envelope with status
NOT_CONNECTED, quality MISSING and the reason in ``warnings``. The builder still
guards against adapters that do raise.
"""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from mirofish.contracts.context_in import Envelope
from mirofish.contracts.scope import Scope


@runtime_checkable
class ContextPort(Protocol):
    def get(self, scope: Scope, as_of: date) -> Envelope: ...


@runtime_checkable
class MacroPort(ContextPort, Protocol):
    """Policy rate, inflation, growth, rates and currency context."""


@runtime_checkable
class BreadthPort(ContextPort, Protocol):
    """Participation: share above the 200-day average, advance/decline."""


@runtime_checkable
class CyclePort(ContextPort, Protocol):
    """Market Cycle phase mix of the scope."""


@runtime_checkable
class PriceBandPort(ContextPort, Protocol):
    """Normal-day price band from the price-band forecast agent."""


@runtime_checkable
class ForensicsPort(ContextPort, Protocol):
    """Accounting-quality flags from the forensics agent."""


PORTS: dict[str, type] = {
    "macro": MacroPort,
    "breadth": BreadthPort,
    "cycle": CyclePort,
    "price_band": PriceBandPort,
    "forensics": ForensicsPort,
}
