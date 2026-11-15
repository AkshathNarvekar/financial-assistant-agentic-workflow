"""
Factory for the Market Cycle agent.

Binds the cycle tools in cycle_tools.py (synthesis, price structure, valuation and ERP,
liquidity, earnings momentum) to the market_cycle system prompt.
"""

from typing import Optional, Any
from shankh.utils import load_prompt
from shankh.agents.market.cycle_tools import (
    get_market_cycle_metrics,
    get_liquidity_and_credit_cycle,
    get_cycle_price_structure,
    get_index_earnings_momentum,
    get_market_cycle_synthesis,
)
from shankh.agents.agent import build_agent


def build_cycle_agent(checkpointer: Optional[Any] = None):
    """
    Build the Market Cycle agent.

    Args:
        checkpointer: Optional state checkpointer for LangGraph persistence.

    Returns:
        Compiled LangGraph agent runner configured with cycle tools and prompt.
    """
    tools = [
        get_market_cycle_synthesis,
        get_cycle_price_structure,
        get_market_cycle_metrics,
        get_liquidity_and_credit_cycle,
        get_index_earnings_momentum,
    ]
    system_prompt = load_prompt("market_cycle")
    middlewares = None

    agent = build_agent(
        tools=tools,
        model_name="gpt-4o",
        system_prompt=system_prompt,
        checkpointer=checkpointer,
        middlewares=middlewares,
    )
    return agent