"""
pipeline/news_sentiment_agent.py
================================
News / Sentiment Agent -- a third layer that sits ON TOP of the regime router,
parallel to the macro override.

Purpose
-------
While the Macro Override catches market-wide shocks (VIX, FII flows), it cannot
see stock-specific narrative risk (e.g., a bad earnings call, regulatory action,
or geopolitical exposure unique to one company).

This module provides a faster-reacting layer using news headlines. It relies on
an LLM-based agent (or a simulated mock for now) to score sentiment and return
a confidence penalty and model restriction.

Design: parallel veto layer
---------------------------
It acts in parallel to the macro override. The router receives both, combines
their confidence penalties (capped at a maximum, e.g., 40%), and if either
demands a tree ensemble (due to shock/stress), the router forces it.
"""

from dataclasses import dataclass, field

@dataclass
class NewsSentimentResult:
    """
    Returned by evaluate_news_sentiment().

    Upgraded from a flat sentiment label to structured event extraction.
    The LLM now extracts knowledge (what happened, to whom, how severe)
    rather than just outputting a single Positive/Negative/Neutral label.

    Fields
    ------
    active             : True if sentiment is significantly Positive or Negative.
    sentiment_label    : 'Positive', 'Negative', or 'Neutral'
    reason             : Human-readable string shown in report.
    confidence_penalty : Fractional penalty (0.20 = subtract 20% from confidence_pct).
    force_tree_models  : If True, regime_aware_route_model() restricts to tree ensembles.

    Structured event extraction fields (populated by live LLM, defaults for mock):
    event_type         : "Geopolitical" / "Earnings" / "Regulatory" / "Macro" / "Corporate" / "None"
    affected_sector    : e.g. "Energy", "Banking", "IT"
    severity           : 0–10 (0 = immaterial, 10 = extreme market-moving event)
    confidence         : 0.0–1.0 (LLM's confidence in its own classification)
    expected_horizon   : "Short" (days) / "Medium" (weeks) / "Long" (months) / "None"
    market_impact      : "Positive" / "Negative" / "Neutral" (mirrors sentiment_label for easy access)
    """
    active: bool = False
    sentiment_label: str = "Neutral"
    reason: str = ""
    confidence_penalty: float = 0.0
    force_tree_models: bool = False
    # Structured event extraction
    event_type: str = "None"
    affected_sector: str = ""
    severity: float = 0.0
    confidence: float = 0.0
    expected_horizon: str = "None"
    market_impact: str = "Neutral"


def evaluate_news_sentiment(headlines: list = None, mock_scenario: str = None, mock_day=None) -> NewsSentimentResult:
    """
    Evaluates news headlines and returns a NewsSentimentResult.

    Parameters
    ----------
    headlines     : List of recent news headlines for the stock.
    mock_scenario : If provided, bypasses LLM and returns a predefined mock result
                    (useful for offline testing and instant dashboard rendering).
    mock_day      : MockDay from pipeline.mock_scenarios — sentiment fields are read
                    directly so macro/regime/sentiment stay coherent in timeline demos.
    """
    # ── MOCK DAY (timeline scenario) ────────────────────────────────────────
    if mock_day is not None:
        label = mock_day.sentiment_label
        reason = mock_day.sentiment_reason
        if label == "Negative":
            return NewsSentimentResult(
                active=True,
                sentiment_label="Negative",
                reason=reason,
                confidence_penalty=0.25,
                force_tree_models=True,
            )
        if label == "Positive":
            return NewsSentimentResult(
                active=True,
                sentiment_label="Positive",
                reason=reason,
                confidence_penalty=0.0,
                force_tree_models=False,
            )
        return NewsSentimentResult(
            active=False,
            sentiment_label="Neutral",
            reason=reason,
            confidence_penalty=0.0,
            force_tree_models=False,
        )

    # ── MOCK OFFLINE MODE ───────────────────────────────────────────────────
    if mock_scenario == "RELIANCE_US_IRAN":
        return NewsSentimentResult(
            active=True,
            sentiment_label="Negative",
            reason="US-Iran conflict escalates, heavy exposure to oil supply chain risk",
            confidence_penalty=0.25,
            force_tree_models=True
        )
    elif mock_scenario == "BULLISH_EARNINGS":
        return NewsSentimentResult(
            active=True,
            sentiment_label="Positive",
            reason="Stellar Q3 earnings blowout, margins expand by 400bps",
            confidence_penalty=0.0, # Positive news doesn't penalize confidence
            force_tree_models=False
        )
    elif mock_scenario == "MEGA_SHOCK":
        return NewsSentimentResult(
            active=True,
            sentiment_label="Negative",
            reason="Massive regulatory crackdown and promoter arrest",
            confidence_penalty=0.30,
            force_tree_models=True
        )
    
    # ── LIVE LLM MODE ────────────────────────────────────────────────────
    if not headlines:
        return NewsSentimentResult(
            active=False,
            sentiment_label="Neutral",
            reason="No headlines provided",
            confidence_penalty=0.0,
            force_tree_models=False
        )

    # Prompt mirrors backtest_sentiment.py exactly (same Risk-First rules)
    # Upgraded to structured event extraction — extracts knowledge, not just a label.
    PROMPT = """
You are a ruthless risk manager evaluating news headlines for narrative risk.
You MUST output ONLY valid JSON matching this exact schema -- no other text:
{
    "active": true or false,
    "sentiment_label": "Positive" or "Negative" or "Neutral",
    "reason": "Short string explaining why (under 100 chars)",
    "confidence_penalty": float between 0.0 and 0.40,
    "force_tree_models": true or false,
    "event_type": "Geopolitical" or "Earnings" or "Regulatory" or "Macro" or "Corporate" or "None",
    "affected_sector": "e.g. Energy, Banking, IT, Pharma, Auto, FMCG or empty string",
    "severity": integer 0-10,
    "confidence": float 0.0-1.0,
    "expected_horizon": "Short" or "Medium" or "Long" or "None",
    "market_impact": "Positive" or "Negative" or "Neutral"
}

CRITICAL 'RISK-FIRST' RULE:
- If ANY headline describes a SIGNIFICANT downside event (regulatory crackdown,
  accounting fraud, geopolitical shock, supply chain crisis, major promoter sell-off,
  severe earnings miss, credit downgrade), output 'Negative', confidence_penalty >= 0.20,
  force_tree_models true. This applies EVEN IF other headlines are positive.
- If headlines are unambiguously positive (earnings blowout, major contract win,
  credit upgrade, strong guidance), output 'Positive', confidence_penalty 0.0.
- Otherwise output 'Neutral', active false, confidence_penalty 0.0.

For structured fields:
- event_type: the PRIMARY category of the most significant event in the headlines.
- severity: 0 = immaterial noise, 5 = moderate market event, 10 = extreme shock (war, fraud, collapse).
- confidence: your confidence in this classification (0.0 = very uncertain, 1.0 = certain).
- expected_horizon: how long will the impact likely persist?

Headlines:
"""

    import os, json
    from dotenv import load_dotenv
    load_dotenv()

    def _get_llm():
        try:
            if os.environ.get("GROQ_API_KEY"):
                from langchain_openai import ChatOpenAI
                return ChatOpenAI(
                    model="llama-3.3-70b-versatile",
                    openai_api_key=os.environ.get("GROQ_API_KEY"),
                    openai_api_base="https://api.groq.com/openai/v1",
                    temperature=0.1,
                )
            elif os.environ.get("GEMINI_API_KEY"):
                from langchain_google_genai import ChatGoogleGenerativeAI
                return ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash",
                    google_api_key=os.environ.get("GEMINI_API_KEY"),
                    temperature=0.1,
                )
        except Exception:
            pass
        return None

    llm = _get_llm()
    if not llm:
        return NewsSentimentResult(
            active=False,
            sentiment_label="Neutral",
            reason="No LLM API key configured; defaulting to Neutral",
            confidence_penalty=0.0,
            force_tree_models=False
        )

    headlines_str = "\n".join(f"- {h}" for h in headlines[:15])
    try:
        response = llm.invoke(PROMPT + headlines_str)
        content  = response.content.replace("```json", "").replace("```", "").strip()
        parsed   = json.loads(content)
        return NewsSentimentResult(
            active             = bool(parsed.get("active", False)),
            sentiment_label    = str(parsed.get("sentiment_label", "Neutral")),
            reason             = str(parsed.get("reason", ""))[:200],
            confidence_penalty = min(float(parsed.get("confidence_penalty", 0.0)), 0.40),
            force_tree_models  = bool(parsed.get("force_tree_models", False)),
            event_type         = str(parsed.get("event_type", "None")),
            affected_sector    = str(parsed.get("affected_sector", "")),
            severity           = float(parsed.get("severity", 0.0)),
            confidence         = float(parsed.get("confidence", 0.0)),
            expected_horizon   = str(parsed.get("expected_horizon", "None")),
            market_impact      = str(parsed.get("market_impact", parsed.get("sentiment_label", "Neutral"))),
        )
    except Exception as e:
        return NewsSentimentResult(
            active=False,
            sentiment_label="Neutral",
            reason=f"LLM parse error: {str(e)[:80]}",
            confidence_penalty=0.0,
            force_tree_models=False
        )
