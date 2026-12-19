"""Base class for Layer 1-2 agents: pure computation, no LLM.

Guarantee: given identical inputs, a DeterministicAgent produces byte-identical
output. That property is what makes the backtest trustworthy - when a
walk-forward result changes, you know it was the model or the data, not
sampling noise from a language model.
"""

from __future__ import annotations

from typing import ClassVar

from mirofish.core.base_agent import Agent


class DeterministicAgent(Agent):
    kind: ClassVar[str] = "deterministic"

    @property
    def is_reproducible(self) -> bool:
        return True
