"""Context adapters: http (another agent's service), builtin (local code), fixture (SAMPLE)."""

from mirofish.context.adapters.builtin import (
    BuiltinBreadth,
    BuiltinCycle,
    BuiltinForensics,
    BuiltinMacro,
    BuiltinPriceBand,
)
from mirofish.context.adapters.fixture import FixtureAdapter
from mirofish.context.adapters.http import HttpAdapter

__all__ = [
    "BuiltinBreadth", "BuiltinCycle", "BuiltinForensics", "BuiltinMacro", "BuiltinPriceBand",
    "FixtureAdapter", "HttpAdapter",
]
