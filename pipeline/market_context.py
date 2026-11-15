"""
pipeline/market_context.py
===========================
MarketContext — the unified contract for the entire FinAssist-Mini pipeline.

Every upstream module (regime detector, macro override, news sentiment,
market breadth) writes into this object. Every downstream module (router,
report agent, dashboard) reads from it. Nothing passes raw dicts between
components anymore.

Architecture:
    Technical   ──┐
    Macro       ──┤
    Sentiment   ──┼──▶  MarketContext  ──▶  Router  ──▶  Forecast + Report
    Breadth     ──┘

Sub-dataclasses are intentionally flat and typed so they can be serialised
to JSON for the dashboard API without custom encoders.
"""

from dataclasses import dataclass, field
from typing import Optional


# ── Sub-sections ──────────────────────────────────────────────────────────────

@dataclass
class HMMContext:
    """
    Cross-sectional HMM market state — Layer 1B of the composite routing pipeline.

    Populated by pipeline/hmm_market_regime.py after the HMM is fitted on the
    NSE-500 universe cross-sectional feature matrix (breadth, correlation density,
    Parkinson volatility, advance-decline index, volume breadth ratio).

    States are sorted post-hoc by mkt_volatility ascending:
      0 → risk-on      (lowest vol, high breadth)
      1 → range-bound  (moderate)
      2 → risk-off     (highest vol, negative breadth)

    Fields
    ------
    market_state      : Discretized state label ("risk-on", "range-bound", "risk-off").
    state_probability : Posterior probability of the current hard-assigned state.
    p_risk_off        : Continuous P(risk-off) — used for proportional penalty scaling.
    p_risk_on         : Continuous P(risk-on).
    p_range_bound     : Continuous P(range-bound).
    is_trained        : True if HMM was successfully loaded; False = default passthrough.
    corr_density      : Latest cross-sectional return correlation (0=low, 1=high sync).
    """
    market_state:      str   = "range-bound"   # "risk-on" | "range-bound" | "risk-off"
    state_probability: float = 0.0             # posterior P of hard-assigned state
    p_risk_off:        float = 0.0             # continuous P(risk-off)
    p_risk_on:         float = 0.0             # continuous P(risk-on)
    p_range_bound:     float = 0.0             # continuous P(range-bound)
    is_trained:        bool  = False            # False = HMM not loaded; passthrough mode
    corr_density:      float = 0.0             # cross-sectional correlation density


@dataclass
class TechnicalContext:
    """Price-derived regime and indicator scores."""
    regime: str = "Sideways / Rangebound"
    trend_score: float = 0.0        # -1.0 (strong bear) to +1.0 (strong bull)
    momentum_score: float = 0.0     # normalised RSI/MACD composite
    volatility_score: float = 0.0   # 0.0 (calm) to 1.0 (extreme)
    adx: float = 0.0
    cmf: float = 0.0
    rsi: float = 50.0


@dataclass
class SentimentContext:
    """Structured output from the News / Sentiment Agent."""
    headline_sentiment: str = "Neutral"   # "Positive" / "Negative" / "Neutral"
    event_type: str = "None"              # "Geopolitical" / "Earnings" / "Regulatory" / etc.
    affected_sector: str = ""
    severity: float = 0.0                 # 0–10
    confidence: float = 0.0              # 0.0–1.0
    expected_horizon: str = "None"        # "Short" / "Medium" / "Long" / "None"
    market_impact: str = "Neutral"        # "Positive" / "Negative" / "Neutral"
    reason: str = ""
    active: bool = False
    confidence_penalty: float = 0.0
    force_tree_models: bool = False


@dataclass
class MacroContext:
    """Market-wide macro signals."""
    vix: float = 0.0
    oil_price: float = 0.0
    usd_inr: float = 0.0
    interest_rate: float = 0.0
    fii_net_cr: float = 0.0
    active: bool = False                  # True if any threshold breached
    reason: str = ""
    confidence_penalty: float = 0.0
    force_tree_models: bool = False


@dataclass
class BreadthContext:
    """Market-wide breadth signals computed from the NSE-500 universe."""
    advance_decline_ratio: float = 1.0   # advances / declines
    pct_above_ma50: float = 0.0          # % of NSE-500 stocks above their 50-day MA
    pct_above_ma200: float = 0.0         # % of NSE-500 stocks above their 200-day MA
    sector_strength: str = "Neutral"     # "Strong" / "Neutral" / "Weak"
    new_highs: int = 0
    new_lows: int = 0
    # Sector-relative performance for the stock's own sector
    sector_momentum: float = 0.0         # sector avg 10-day ROC


@dataclass
class ModelContext:
    """Router output — what model was chosen and why."""
    recommended_model: str = ""
    routing_reason: str = ""
    best_overall_model: str = ""         # lowest MAPE across all candidates (unfiltered)
    confidence_pct: int = 80
    risk_label: str = "Medium"


@dataclass
class MarketContext:
    """
    Unified market context object.

    Replaces the ad-hoc (regime, macro_override, news_sentiment) parameter
    pattern that was scattered across the pipeline. All upstream modules
    populate their sub-section; the router and report agents read the whole
    object.

    Usage
    -----
    from pipeline.market_context import MarketContext, build_market_context

    ctx = build_market_context(
        df_features   = df_clean,
        india_vix     = 16.2,
        fii_net_cr    = +1200,
        usdinr        = 83.6,
        headlines     = ["Headline 1", "Headline 2"],
        companies_df  = None,   # optional: full NSE500 df for breadth
        ticker        = "RELIANCE",
    )
    # then pass ctx to regime_aware_route_model(ctx, res_lr, res_rf, res_gb, ...)
    """
    technical:  TechnicalContext  = field(default_factory=TechnicalContext)
    sentiment:  SentimentContext  = field(default_factory=SentimentContext)
    macro:      MacroContext      = field(default_factory=MacroContext)
    breadth:    BreadthContext    = field(default_factory=BreadthContext)
    model:      ModelContext      = field(default_factory=ModelContext)
    hmm:        HMMContext        = field(default_factory=HMMContext)

    # Derived composite score: -1.0 (high risk) to +1.0 (low risk / bullish)
    context_score: float = 0.0
    risk_level: str = "Medium"    # "Low" / "Medium" / "High"

    def compute_context_score(self) -> float:
        """
        Derives a single composite context score from all sub-sections.
        Used as a human-readable summary and for downstream confidence scaling.

        Score components (equal weight):
          +  Technical trend score       (-1 to +1)
          -  Macro penalty active        (-0.5 if active, 0 otherwise)
          -  Sentiment active negative   (-0.5 if Negative, +0.3 if Positive)
          -  Volatility drag             (0 to -0.4 based on volatility_score)
          +  Breadth signal              (-0.3 to +0.3)
        """
        score = 0.0
        score += self.technical.trend_score * 0.4

        if self.macro.active:
            score -= 0.5
        if self.sentiment.active:
            if self.sentiment.market_impact == "Negative":
                score -= 0.5
            elif self.sentiment.market_impact == "Positive":
                score += 0.3

        score -= self.technical.volatility_score * 0.4

        # Breadth contribution
        if self.breadth.advance_decline_ratio > 1.5:
            score += 0.3
        elif self.breadth.advance_decline_ratio < 0.8:
            score -= 0.3

        # HMM contribution: P(risk-off) drags score down continuously.
        # Scaled so full risk-off (P=1.0) subtracts 0.4 — same weight as
        # a full volatility drag. This is additive to macro/sentiment penalties
        # and represents the systematic regime dimension.
        if self.hmm.is_trained:
            score -= self.hmm.p_risk_off * 0.4
            score += self.hmm.p_risk_on  * 0.2

        self.context_score = round(max(-1.0, min(1.0, score)), 3)

        if self.context_score >= 0.3:
            self.risk_level = "Low"
        elif self.context_score <= -0.3:
            self.risk_level = "High"
        else:
            self.risk_level = "Medium"

        return self.context_score

    def to_dict(self) -> dict:
        """Serialise to a plain dict for JSON API responses."""
        return {
            "technical": self.technical.__dict__,
            "sentiment": self.sentiment.__dict__,
            "macro":     self.macro.__dict__,
            "breadth":   self.breadth.__dict__,
            "model":     self.model.__dict__,
            "hmm":       self.hmm.__dict__,
            "context_score": self.context_score,
            "risk_level": self.risk_level,
        }


# ── Builder ───────────────────────────────────────────────────────────────────

def build_market_context(
    df_features,
    india_vix:    float = 16.2,
    fii_net_cr:   float = 0.0,
    usdinr:       float = 83.6,
    usdinr_roc5:  float = 0.0,     # 5-day ROC% of USD/INR (0.0 = skip check safely)
    usdinr_5d_ago: float = None,   # alternative: pass 5d-ago spot; ROC computed internally
    oil_price:    float = 84.0,
    interest_rate: float = 6.5,
    headlines:    list  = None,
    ticker:       str   = "",
    companies_df        = None,
    sector:       str   = "",
    hmm_context         = None,    # pre-computed HMMContext from hmm_market_regime.py
) -> MarketContext:
    """
    Builds a fully-populated MarketContext from available inputs.

    Calls macro_override, news_sentiment_agent, and breadth computation
    internally — callers don't need to import those modules separately.
    """
    from pipeline.macro_override import evaluate_macro_override
    from pipeline.news_sentiment_agent import evaluate_news_sentiment
    from pipeline.breadth import compute_breadth_context

    ctx = MarketContext()

    # ── Technical ─────────────────────────────────────────────────────────────
    if df_features is not None and len(df_features) > 0:
        from generate_data import detect_market_regime
        latest = df_features.iloc[-1]
        ctx.technical.regime          = detect_market_regime(df_features)
        ctx.technical.adx             = float(latest.get("adx_14", 0.0))
        ctx.technical.cmf             = float(latest.get("cmf_20", 0.0))
        ctx.technical.rsi             = float(latest.get("rsi_val", 50.0))
        ma50                          = float(latest.get("ma50_ratio", 1.0))
        roc10                         = float(latest.get("roc_10", 0.0))
        atr_pct                       = float(latest.get("atr_pct", 0.0))
        ctx.technical.trend_score     = round(max(-1.0, min(1.0, (ma50 - 1.0) * 10 + roc10 / 20)), 3)
        ctx.technical.momentum_score  = round((ctx.technical.rsi - 50) / 50, 3)
        ctx.technical.volatility_score = round(min(1.0, atr_pct / 0.06), 3)

    # ── Macro ─────────────────────────────────────────────────────────────────
    macro_res = evaluate_macro_override(
        india_vix, fii_net_cr, usdinr,
        usdinr_roc5=usdinr_roc5,
        usdinr_5d_ago=usdinr_5d_ago,
    )
    ctx.macro.vix               = india_vix
    ctx.macro.oil_price         = oil_price
    ctx.macro.usd_inr           = usdinr
    ctx.macro.interest_rate     = interest_rate
    ctx.macro.fii_net_cr        = fii_net_cr
    ctx.macro.active            = macro_res.active
    ctx.macro.reason            = macro_res.reason
    ctx.macro.confidence_penalty = macro_res.confidence_penalty
    ctx.macro.force_tree_models  = macro_res.force_tree_models

    # ── Sentiment ─────────────────────────────────────────────────────────────
    sent_res = evaluate_news_sentiment(headlines=headlines or [])
    ctx.sentiment.headline_sentiment  = sent_res.sentiment_label
    ctx.sentiment.market_impact       = sent_res.sentiment_label
    ctx.sentiment.reason              = sent_res.reason
    ctx.sentiment.active              = sent_res.active
    ctx.sentiment.confidence_penalty  = sent_res.confidence_penalty
    ctx.sentiment.force_tree_models   = sent_res.force_tree_models
    # Structured event fields — populated if LLM returned them
    if hasattr(sent_res, "event_type"):
        ctx.sentiment.event_type       = getattr(sent_res, "event_type", "None")
        ctx.sentiment.affected_sector  = getattr(sent_res, "affected_sector", "")
        ctx.sentiment.severity         = getattr(sent_res, "severity", 0.0)
        ctx.sentiment.confidence       = getattr(sent_res, "confidence", 0.0)
        ctx.sentiment.expected_horizon = getattr(sent_res, "expected_horizon", "None")

    # ── Breadth ───────────────────────────────────────────────────────────────
    ctx.breadth = compute_breadth_context(companies_df, sector=sector)

    # ── Composite score ───────────────────────────────────────────────────────
    ctx.compute_context_score()

    return ctx
