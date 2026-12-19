"""Small-cap discovery layer.

This is a separate module from the 18-agent macro pipeline in
`mirofish.agents.*`, deliberately. The macro pipeline answers "should the
market as a whole be bought" for the ~64 large/mid-cap names in
`config/universe.yaml`. This module answers a different question, scoped to
match the actual project brief: "which specific small/mid stocks, out of the
full 501-symbol archive, show early signs of improving fundamentals, rising
liquidity, and institutional interest - before the crowd notices."

Every signal here is computed from real data or explicitly marked
UNAVAILABLE. Nothing is fabricated to fill a gap - the same discipline
applied throughout the macro pipeline (see docs/system_explainer.md).
"""

from mirofish.discovery.screener import DiscoveryScreener
from mirofish.discovery.candidate import Candidate

__all__ = ["DiscoveryScreener", "Candidate"]
