"""Agent registry - maps the names in dag.yaml to concrete classes."""

from __future__ import annotations

import logging
from typing import Any

from mirofish.core.base_agent import Agent
from mirofish.core.exceptions import ConfigError

log = logging.getLogger(__name__)

_REGISTRY: dict[str, type[Agent]] = {}


def register(cls: type[Agent]) -> type[Agent]:
    """Class decorator. Every agent module registers itself on import."""
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ConfigError(f"duplicate agent name '{cls.name}'")
    _REGISTRY[cls.name] = cls
    return cls


def load_all_agents() -> dict[str, type[Agent]]:
    """Import every agent module so the decorators fire."""
    from mirofish.agents import layer1_data, layer2_analytics  # noqa: F401
    from mirofish.agents import layer3_intelligence, layer4_experts  # noqa: F401
    from mirofish.agents import layer5_decision  # noqa: F401

    return dict(_REGISTRY)


def get_agent_class(name: str) -> type[Agent]:
    if not _REGISTRY:
        load_all_agents()
    if name not in _REGISTRY:
        raise ConfigError(
            f"no agent registered under '{name}'. Registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def build_agent(name: str, config: Any = None) -> Agent:
    return get_agent_class(name)(config=config)


def registered_names() -> list[str]:
    if not _REGISTRY:
        load_all_agents()
    return sorted(_REGISTRY)


def catalog() -> list[dict[str, Any]]:
    """Machine-readable inventory of the swarm - used by `mirofish agents`."""
    if not _REGISTRY:
        load_all_agents()
    rows = [
        {
            "id": cls.agent_id,
            "name": cls.name,
            "layer": cls.layer,
            "kind": cls.kind,
            "output": cls.output_model.__name__,
            "description": cls.description,
        }
        for cls in _REGISTRY.values()
    ]
    return sorted(rows, key=lambda r: r["id"])
