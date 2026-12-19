"""The eighteen agents, organised by layer.

Importing this package registers every agent with the central registry, which is
what lets config/dag.yaml refer to them by name.
"""

from mirofish.agents import (  # noqa: F401
    layer1_data,
    layer2_analytics,
    layer3_intelligence,
    layer4_experts,
    layer5_decision,
)

__all__ = [
    "layer1_data",
    "layer2_analytics",
    "layer3_intelligence",
    "layer4_experts",
    "layer5_decision",
]
