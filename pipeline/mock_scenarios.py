"""
pipeline/mock_scenarios.py

Named, day-by-day mock timelines for demoing the 3-layer risk architecture
(Regime Router + Macro Override + News Sentiment) without live data feeds.

Each scenario is a list of "day" dicts. Every layer's mock inputs
(regime-driving price stats, macro state, sentiment) are generated together
per day so they tell one consistent story — not independently randomized,
which would make a demo look incoherent.
"""

import random
from dataclasses import dataclass
from typing import Optional


@dataclass
class MockDay:
    day_label: str                 # e.g. "Day 1", "2020-01-03"
    # --- price/regime-driving stats ---
    atr_pct: float
    vol10: float
    ma50_ratio: float
    roc10: float
    adx_14: float
    cmf_20: float
    # --- macro state ---
    india_vix: float
    fii_net_cr: float
    usdinr: float
    # --- sentiment ---
    sentiment_label: str           # "Positive" / "Neutral" / "Negative"
    sentiment_reason: str
    # --- what SHOULD happen (for demo narration / assertions) ---
    expected_regime: Optional[str] = None
    expected_macro_override: bool = False
    expected_news_override: bool = False
    narrative_note: str = ""       # shown in the demo UI/console


def _jitter(base: float, spread: float) -> float:
    """Small randomized noise so 'calm' days aren't suspiciously flat."""
    return round(base + random.uniform(-spread, spread), 4)


def _calm_day(label: str, note: str = "") -> MockDay:
    return MockDay(
        day_label=label,
        atr_pct=_jitter(0.018, 0.004),
        vol10=_jitter(0.012, 0.003),
        ma50_ratio=_jitter(1.00, 0.01),
        roc10=_jitter(0.3, 0.8),
        adx_14=_jitter(18, 4),
        cmf_20=_jitter(0.02, 0.05),
        india_vix=_jitter(14.5, 1.5),
        fii_net_cr=_jitter(300, 600),
        usdinr=_jitter(83.2, 0.3),
        sentiment_label="Neutral",
        sentiment_reason="Routine business news, no material risk signal.",
        expected_regime="Sideways / Rangebound",
        narrative_note=note,
    )


# ---------------------------------------------------------------------------
# Scenario 1: Calm week — nothing should fire. Baseline for comparison.
# ---------------------------------------------------------------------------
def scenario_calm_week() -> list[MockDay]:
    return [_calm_day(f"Day {i+1}") for i in range(7)]


# ---------------------------------------------------------------------------
# Scenario 2: Macro shock only — VIX/FII spike, news stays quiet.
# Tests the macro veto firing in isolation.
# ---------------------------------------------------------------------------
def scenario_macro_shock_only() -> list[MockDay]:
    days = [_calm_day(f"Day {i+1}") for i in range(3)]
    shock = _calm_day("Day 4 (Shock)", "Global risk-off — no company-specific news")
    shock.india_vix = 27.8
    shock.fii_net_cr = -3450
    shock.usdinr = 85.4
    shock.atr_pct = _jitter(0.024, 0.004)   # price stats lag, only mildly elevated
    shock.expected_macro_override = True
    days.append(shock)
    days.append(_calm_day("Day 5 (Aftermath)", "Markets stabilizing"))
    return days


# ---------------------------------------------------------------------------
# Scenario 3: Sentiment shock only — the Reliance/US-Iran case.
# Macro stays calm; news catches the shock before price/vol react.
# ---------------------------------------------------------------------------
def scenario_sentiment_shock_only() -> list[MockDay]:
    days = [_calm_day(f"Day {i+1}") for i in range(2)]

    shock = _calm_day("Day 3 (News breaks)", "US-Iran conflict escalates overnight")
    shock.sentiment_label = "Negative"
    shock.sentiment_reason = "Geopolitical shock — oil supply chain exposure."
    shock.expected_news_override = True
    # price/macro stats are still basically calm this same day — that's the point
    days.append(shock)

    delayed_price_reaction = _calm_day("Day 4 (Price catches up)", "Market reacts, 2 days later")
    delayed_price_reaction.atr_pct = 0.041
    delayed_price_reaction.vol10 = 0.029
    delayed_price_reaction.expected_regime = "High Volatility / Market Shock"
    days.append(delayed_price_reaction)

    return days


# ---------------------------------------------------------------------------
# Scenario 4: Combined shock — both macro and news fire (Scenario D stress test).
# ---------------------------------------------------------------------------
def scenario_combined_shock() -> list[MockDay]:
    days = [_calm_day(f"Day {i+1}") for i in range(2)]

    combined = _calm_day("Day 3 (Double Shock)", "Geopolitical event + market-wide panic")
    combined.india_vix = 26.1
    combined.fii_net_cr = -2800
    combined.sentiment_label = "Negative"
    combined.sentiment_reason = "War escalation + broad market sell-off."
    combined.expected_macro_override = True
    combined.expected_news_override = True
    days.append(combined)

    return days


# ---------------------------------------------------------------------------
# Scenario 5: False alarm — noisy/mixed news, VIX ticks up but stays under
# threshold. Nothing should fire. This is the credibility check.
# ---------------------------------------------------------------------------
def scenario_false_alarm() -> list[MockDay]:
    days = []
    for i in range(6):
        d = _calm_day(f"Day {i+1}")
        d.india_vix = _jitter(18.0, 2.5)     # ticks up, stays under 20 threshold
        d.sentiment_label = random.choice(["Neutral", "Neutral", "Positive"])
        d.sentiment_reason = "Mixed headlines — routine earnings/analyst chatter."
        days.append(d)
    return days


# ---------------------------------------------------------------------------
# Scenario 6: Recovery — a shock day followed by stabilizing/improving days.
# ---------------------------------------------------------------------------
def scenario_recovery_after_shock() -> list[MockDay]:
    shock = _calm_day("Day 1 (Shock)")
    shock.atr_pct = 0.045
    shock.vol10 = 0.030
    shock.roc10 = -6.2
    shock.expected_regime = "High Volatility / Market Shock"

    recovering = _calm_day("Day 2 (Stabilizing)")
    recovering.roc10 = -5.0       # RSI still depressed; shock not yet reversing
    recovering.atr_pct = 0.038    # vol elevated but easing
    recovering.vol10 = 0.027
    recovering.adx_14 = 22
    recovering.expected_regime = "High Volatility / Market Shock"

    bounce = _calm_day("Day 3 (Recovery confirmed)")
    bounce.roc10 = 4.1
    bounce.adx_14 = 28
    bounce.atr_pct = 0.022
    bounce.vol10 = 0.014
    bounce.expected_regime = "Recovery"

    return [shock, recovering, bounce]


SCENARIOS = {
    "calm_week": scenario_calm_week,
    "macro_shock_only": scenario_macro_shock_only,
    "sentiment_shock_only": scenario_sentiment_shock_only,
    "combined_shock": scenario_combined_shock,
    "false_alarm": scenario_false_alarm,
    "recovery_after_shock": scenario_recovery_after_shock,
}


def get_scenario(name: str) -> list[MockDay]:
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Available: {list(SCENARIOS)}")
    return SCENARIOS[name]()


def list_scenarios() -> list[str]:
    return list(SCENARIOS.keys())


# ---------------------------------------------------------------------------
# Integration helpers — run all three layers consistently per mock day
# ---------------------------------------------------------------------------

def _derive_rsi(day: MockDay, prev_rsi: float) -> float:
    """Map roc10 into an RSI proxy so Recovery detection can fire on timelines."""
    if day.roc10 < -4:
        return 28.0
    if prev_rsi < 35 and day.roc10 > 0:
        return 38.0
    if day.roc10 > 3:
        return 42.0
    return 50.0


def detect_regime_for_mock_day(
    day: MockDay,
    prev_regime: Optional[str] = None,
    prev_rsi: float = 50.0,
) -> tuple[str, float]:
    """
    Classify regime from mock-day price stats using the same cascade as
    generate_data.detect_market_regime(), without the 50-row minimum that
    real OHLCV frames require.
    """
    rsi = _derive_rsi(day, prev_rsi)
    ma50 = day.ma50_ratio
    roc10 = day.roc10
    atr_pct = day.atr_pct
    vol10 = day.vol10
    adx = day.adx_14
    cmf = day.cmf_20
    w52_hi, w52_lo = 0.96, 1.08

    if adx > 50 and cmf < -0.20 and w52_hi > 0.95:
        regime = "Distribution"
    elif adx < 35 and cmf > 0.15 and w52_lo < 1.10:
        regime = "Accumulation"
    elif prev_regime is not None:
        bear_or_shock = any(s in prev_regime for s in ("Bear", "High Volatility"))
        rsi_cross_up = (prev_rsi < 35) and (rsi >= 35)
        if bear_or_shock and rsi_cross_up and roc10 > 0:
            regime = "Recovery"
        elif atr_pct > 0.035 or vol10 > 0.025:
            regime = "High Volatility / Market Shock"
        elif ma50 > 1.02 and roc10 > 2.0:
            regime = "Bull Uptrend"
        elif ma50 < 0.98 and roc10 < -2.0:
            regime = "Bear Downtrend"
        else:
            regime = "Sideways / Rangebound"
    elif atr_pct > 0.035 or vol10 > 0.025:
        regime = "High Volatility / Market Shock"
    elif ma50 > 1.02 and roc10 > 2.0:
        regime = "Bull Uptrend"
    elif ma50 < 0.98 and roc10 < -2.0:
        regime = "Bear Downtrend"
    else:
        regime = "Sideways / Rangebound"

    return regime, rsi


def evaluate_mock_day_layers(
    day: MockDay,
    prev_regime: Optional[str] = None,
    prev_rsi: float = 50.0,
) -> dict:
    """
    Evaluate macro override, news sentiment, and regime detection for one mock day.
    All three layers read from the same MockDay so the demo story stays coherent.
    """
    try:
        from pipeline.macro_override import evaluate_macro_override
        from pipeline.news_sentiment_agent import evaluate_news_sentiment
    except ImportError:
        from macro_override import evaluate_macro_override
        from news_sentiment_agent import evaluate_news_sentiment

    macro = evaluate_macro_override(day.india_vix, day.fii_net_cr, day.usdinr)
    sentiment = evaluate_news_sentiment(mock_day=day)
    regime, rsi = detect_regime_for_mock_day(day, prev_regime, prev_rsi)

    return {
        "day_label": day.day_label,
        "narrative_note": day.narrative_note,
        "regime": regime,
        "rsi": rsi,
        "macro_active": macro.active,
        "macro_reason": macro.reason,
        "news_active": sentiment.active,
        "news_label": sentiment.sentiment_label,
        "news_reason": sentiment.reason,
        "news_force_trees": sentiment.force_tree_models,
        "expected_regime": day.expected_regime,
        "expected_macro_override": day.expected_macro_override,
        "expected_news_override": day.expected_news_override,
        "coherent": _check_coherence(day, regime, macro.active, sentiment.active),
    }


def _check_coherence(day: MockDay, regime: str, macro_active: bool, news_active: bool) -> bool:
    """Sanity-check that detected layers match the scenario's expected flags."""
    ok = True
    if day.expected_macro_override and not macro_active:
        ok = False
    if day.expected_news_override and not news_active:
        ok = False
    if day.expected_regime and day.expected_regime not in regime:
        ok = False
    return ok


def run_scenario_demo(name: str, verbose: bool = True) -> list[dict]:
    """
    Walk a named scenario day-by-day, evaluating all three layers.
    Returns per-day result dicts (for assertions or UI rendering).
    """
    days = get_scenario(name)
    results = []
    prev_regime = None
    prev_rsi = 50.0

    if verbose:
        print(f"\n{'='*70}")
        print(f" Scenario: {name}")
        print(f"{'='*70}")

    for day in days:
        result = evaluate_mock_day_layers(day, prev_regime, prev_rsi)
        results.append(result)
        prev_regime = result["regime"]
        prev_rsi = result["rsi"]

        if verbose:
            flags = []
            if result["macro_active"]:
                flags.append("MACRO VETO")
            if result["news_active"]:
                flags.append(f"NEWS {result['news_label'].upper()}")
            flag_str = " | ".join(flags) if flags else "none"
            coherent = "OK" if result["coherent"] else "MISMATCH"
            print(f"\n  {result['day_label']}")
            if result["narrative_note"]:
                print(f"    Note   : {result['narrative_note']}")
            print(f"    Regime : {result['regime']}")
            print(f"    VIX/FII: {day.india_vix:.1f} / {day.fii_net_cr:+.0f} Cr")
            print(f"    ATR/vol: {day.atr_pct:.3f} / {day.vol10:.3f}")
            print(f"    Sentiment: {day.sentiment_label} — {day.sentiment_reason[:60]}")
            print(f"    Overrides: {flag_str}  [{coherent}]")

    if verbose:
        print(f"\n{'='*70}\n")

    return results


if __name__ == "__main__":
    for scenario_name in list_scenarios():
        run_scenario_demo(scenario_name)
