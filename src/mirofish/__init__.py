"""MiroFish - a layered multi-agent swarm for Indian equity market intelligence.

Eighteen agents across five layers, wired by a declarative DAG:

    L1 Data Collection   [1] market_data  [2] corporate_events
                         [3] macro_data   [4] news_sentiment
    L2 Analytics         [5] technical_analysis  [6] market_breadth
                         [7] sector_rotation     [8] feature_engineering
    L3 Intelligence      [9] market_regime  [10] risk_assessment
                        [11] mirofish_scenario [12] swarm_consensus
    L4 Expert Swarm     [13] economist  [14] quant_trader
                        [15] fundamental_analyst [16] institutional_behavior
    L5 Decision         [17] decision_intelligence [18] explanation

Not investment advice. See config/settings.yaml -> compliance.
"""

__version__ = "0.1.0"

from mirofish.core.config import get_config
from mirofish.core.context import RunContext
from mirofish.core.orchestrator import Orchestrator

__all__ = ["Orchestrator", "RunContext", "get_config", "__version__"]
