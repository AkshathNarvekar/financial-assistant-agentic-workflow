"""Layer 4 - Expert Swarm: agents [13]-[16].

Consulted by the MiroFish Scenario Agent [11] and aggregated by the Swarm
Consensus Agent [12]. All four emit the same `Opinion` contract.
"""

from mirofish.agents.layer4_experts.base_expert import BaseExpertAgent, ExpertResponse
from mirofish.agents.layer4_experts.economist_agent import EconomistAgent
from mirofish.agents.layer4_experts.fundamental_analyst_agent import (
    FundamentalAnalystAgent,
)
from mirofish.agents.layer4_experts.institutional_behavior_agent import (
    InstitutionalBehaviorAgent,
)
from mirofish.agents.layer4_experts.quant_trader_agent import QuantTraderAgent

EXPERT_NAMES = [
    "economist",
    "quant_trader",
    "fundamental_analyst",
    "institutional_behavior",
]

__all__ = [
    "BaseExpertAgent", "ExpertResponse", "EXPERT_NAMES",
    "EconomistAgent", "QuantTraderAgent",
    "FundamentalAnalystAgent", "InstitutionalBehaviorAgent",
]
