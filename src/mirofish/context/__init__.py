"""Context-in adapters: descriptive context from other agents, through envelopes.

``build_context_bundle(scope, as_of)`` resolves macro, breadth, cycle, price band and
forensics, each through an ordered chain http -> builtin -> fixture. See
docs/context_api.md.
"""

from mirofish.context.builder import BuildReport, build_context, build_context_bundle
from mirofish.context.config import ContextConfig, load_context_config
from mirofish.context.ports import (
    BreadthPort,
    ContextPort,
    CyclePort,
    ForensicsPort,
    MacroPort,
    PriceBandPort,
)

__all__ = [
    "BreadthPort", "BuildReport", "ContextConfig", "ContextPort", "CyclePort", "ForensicsPort",
    "MacroPort", "PriceBandPort", "build_context", "build_context_bundle", "load_context_config",
]
