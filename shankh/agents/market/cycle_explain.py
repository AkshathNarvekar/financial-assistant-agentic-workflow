"""
Plain-English reason for a stock's phase.

Deterministic and descriptive only: the reported phase is the source of truth for
"trend up/down" and "momentum rising/falling"; the stored scores are used only to
describe the evidence behind it. It therefore cannot disagree with the classifier,
even when a tie-breaking modifier (valuation, liquidity) nudged an axis.
"""

import math
from typing import Mapping, Optional

from shankh.agents.market.cycle_signals import _TIER_WEIGHTS

_PHASE_MEANING = {
    "EXPANSION": "the trend is up and momentum is rising",
    "DISTRIBUTION": "the trend is still up but momentum is fading, which can mark a top",
    "CONTRACTION": "the trend is down and momentum is weak",
    "ACCUMULATION": "the trend is down but momentum is recovering, which can mark a bottom",
}


def _num(row: Mapping, key: str) -> Optional[float]:
    value = row.get(key)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def _trend_clause(score: float) -> str:
    # The trend score is a percentile of the stock's own distance from its 200-day average,
    # so it means "high or low versus its usual". The wording keeps the "relative to its own
    # history" qualifier for that reason.
    if score >= 0.5:
        return "relative to its own history, price is far above its long-term average"
    if score >= 0:
        return "relative to its own history, price is above its long-term average"
    if score > -0.5:
        return "relative to its own history, price is below its long-term average"
    return "relative to its own history, price is far below its long-term average"


def _swing_clause(score: float) -> str:
    if score > 0:
        return "recent swings make higher highs and higher lows"
    if score < 0:
        return "recent swings make lower highs and lower lows"
    return "recent swings show no clear direction"


def _momentum_clause(score: float) -> str:
    # Wording follows the sign, which decides rising vs falling, so a mildly negative
    # score is never described as flat.
    if score >= 0.3:
        return "momentum is strengthening"
    if score >= 0:
        return "momentum is slightly positive"
    if score > -0.3:
        return "momentum is slightly negative"
    return "momentum is fading"


def _earnings_clause(stc: Optional[float], growth_percent: Optional[float]) -> Optional[str]:
    """Clause for when earnings growth outvotes STC on the momentum axis, else None.
    Earnings is the second momentum vote (supporting weight against STC's core weight).
    When it flips the axis the explanation must say so; otherwise "momentum is
    strengthening" would sit beside a Contraction headline with no reason."""
    if stc is None or growth_percent is None:
        return None
    earnings_vote = max(-1.0, min(1.0, growth_percent / 20.0))
    w_core, w_sup = _TIER_WEIGHTS["core"], _TIER_WEIGHTS["supporting"]
    axis = (w_core * stc + w_sup * earnings_vote) / (w_core + w_sup)
    if (axis >= 0) == (stc >= 0):
        return None  # STC and the combined momentum axis agree, so earnings did not change the call
    direction = "pulls momentum down" if axis < 0 else "lifts momentum"
    return f"year-over-year profit growth of {growth_percent:+.0f}% {direction}, outvoting STC"


def explain_classification(row: Mapping) -> str:
    phase = str(row.get("cycle_phase", "")).upper()
    meaning = _PHASE_MEANING.get(phase)
    if meaning is None:
        return "No classification available."

    pending = row.get("pending_phase")
    has_pending = isinstance(pending, str) and bool(pending)
    # While a change is building, the headline is the confirmed phase and the evidence is the
    # latest reading, which may already point elsewhere; the wording says so to avoid an
    # apparent contradiction.
    parts = [f"{phase.title()} (confirmed): {meaning}." if has_pending else f"{phase.title()}: {meaning}."]

    trend, swing, stc = _num(row, "trend_score"), _num(row, "zigzag_score"), _num(row, "stc_score")
    evidence = []
    if trend is not None:
        evidence.append(_trend_clause(trend))
    if swing is not None:
        evidence.append(_swing_clause(swing))
    if stc is not None:
        evidence.append(f"{_momentum_clause(stc)} (STC {stc:+.2f})")
    earnings = _earnings_clause(stc, _num(row, "earnings_quarterly_growth_percent"))
    if earnings:
        evidence.append(earnings)
    if evidence:
        lead = "Latest readings: " + evidence[0] if has_pending else evidence[0].capitalize()
        parts.append(lead + "".join(f", {e}" for e in evidence[1:]) + ".")

    risk = str(row.get("transition_risk", "")).lower()
    tail = []
    if risk in ("medium", "high"):
        tail.append(f"Chance of change: {risk} (trend and momentum are far apart; descriptive, not a forecast).")
    elif risk == "low" and not has_pending:
        tail.append("No phase change is signalled.")
    if has_pending:
        progress = row.get("dwell_progress")
        suffix = f" ({progress} confirmations)" if isinstance(progress, str) and progress else ""
        tail.append(f"A move to {pending.title()} is building{suffix}.")
    if tail:
        parts.append(" ".join(tail))

    return " ".join(parts)
