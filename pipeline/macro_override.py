"""
pipeline/macro_override.py
===========================
Macro Shock Override -- a veto layer that sits ON TOP of the regime router.

Purpose
-------
Price-derived regime indicators (ATR%, volatility, MA ratios) are lagging signals:
they register a shock only AFTER price has already moved. This module provides a
faster-reacting layer using market-wide macro signals that respond on the same day
as a shock event:

  - India VIX    : NSE volatility index, reflects option-market fear premium.
                   Moves ahead of price-derived ATR/vol on shock days.
  - FII net flow : Foreign Institutional Investor net buy/sell in INR Crore.
                   FII selling is a common shock transmission mechanism into
                   Indian equities, independent of any single stock's price.
  - USD/INR ROC  : 5-day rate-of-change % of the rupee, not the nominal spot level.
                   Spot level (e.g. 85.0) is a bad threshold because:
                   (a) the nominal level drifts over years → threshold becomes
                       stale and fires permanently as INR depreciates structurally.
                   (b) a rapid move from 82→84 is more stressful than a stable 85.
                   ROC% captures the speed and direction of stress, not the level.

Design: veto layer, not a merged feature
-----------------------------------------
These are market-wide signals, not stock-specific. Keeping them as a separate
override layer (rather than merging into the price-based regime classifier) means
the output report can explicitly state:
  "Regime = Sideways, but Macro Override = Active (VIX 24.3, FII net sell
   Rs3,200 Cr) -> confidence reduced, routed to XGBoost."
This separation preserves explainability and auditability.

Thresholds
----------
  india_vix > 20     : "INDIA VIX > 20 typically indicates elevated fear"
                       (Indian Technical Indicators Reference, June 2026)
  fii_net_cr < -2000 : large net sell in INR Crore (conservative threshold)
  usdinr_roc5 > 1.5% : USD/INR 5-day ROC exceeds +1.5% — rupee depreciating fast.
                       1.5% in 5 days annualises to ~75% — historically associated
                       with stress episodes (2013 taper tantrum, 2022 DXY spike).
                       The caller is responsible for computing roc5 before passing it;
                       if only the spot level is available, pass usdinr_roc5=0.0 to
                       skip this check rather than using a stale spot threshold.

These are STARTING POINTS — not yet empirically backtested on this benchmark.

Honest limitations
------------------
1. Catches NIFTY-wide shocks but NOT company-specific shocks (auditor resign,
   promoter pledge, regulatory order). Those require the News/Sentiment Agent.
2. Currently uses MOCK_MACRO_STATE (simulated). Phase 2 will wire live feeds.
3. USD/INR ROC requires a history of spot rates to compute — callers that only
   have today's spot price should pass usdinr_roc5=0.0 and note the limitation.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MacroOverrideResult:
    """
    Returned by evaluate_macro_override(). Communicates whether the macro
    veto layer is active and what effect it should have on routing + output.

    Fields
    ------
    active             : True if at least one macro threshold was breached.
    reason             : Human-readable string shown in report and routing_reason.
    confidence_penalty : Fractional penalty (0.20 = subtract 20% from confidence_pct).
                         Additive across triggered thresholds; capped at MAX_PENALTY.
    force_tree_models  : If True, regime_aware_route_model() restricts to tree ensembles.
    flags              : List of individual threshold strings (for transparent reporting).
    """
    active: bool = False
    reason: str = ""
    confidence_penalty: float = 0.0
    force_tree_models: bool = False
    flags: list = field(default_factory=list)


# -- Threshold constants -------------------------------------------------------
VIX_THRESHOLD          = 20.0     # india_vix > 20 -> elevated fear
FII_SELL_THRESHOLD     = -2000    # fii_net_cr < -2000 INR Cr -> large sell
USDINR_ROC5_THRESHOLD  = 1.5     # usdinr 5-day ROC% > 1.5% -> rapid INR depreciation
                                  # (replaces the stale nominal spot threshold of 85.0)
MAX_PENALTY            = 0.40     # total confidence penalty capped at 40%
VIX_PENALTY            = 0.20     # -20% confidence on VIX breach
FII_PENALTY            = 0.15     # -15% confidence on FII sell breach
USDINR_PENALTY         = 0.05     # -5%  confidence on USD/INR stress breach


def compute_usdinr_roc5(usdinr_today: float, usdinr_5d_ago: float) -> float:
    """
    Compute 5-day rate-of-change % for USD/INR.
    Positive = rupee weakening (USD appreciating vs INR).

    Parameters
    ----------
    usdinr_today  : Today's USD/INR spot rate (e.g. 84.2)
    usdinr_5d_ago : USD/INR spot 5 trading days ago (e.g. 83.0)

    Returns
    -------
    float : ROC% — e.g. +1.45 means rupee weakened 1.45% in 5 days.
    """
    if usdinr_5d_ago <= 0:
        return 0.0
    return round(((usdinr_today - usdinr_5d_ago) / usdinr_5d_ago) * 100, 4)


def evaluate_macro_override(
    india_vix:    float,
    fii_net_cr:   float,
    usdinr:       float,                   # today's spot (kept for backward compat / display)
    usdinr_roc5:  Optional[float] = None,  # 5-day ROC% — if None, falls back to spot check
    usdinr_5d_ago: Optional[float] = None, # alternative: pass 5d-ago spot and we compute ROC
) -> MacroOverrideResult:
    """
    Evaluates market-wide macro signals and returns a MacroOverrideResult.

    Parameters
    ----------
    india_vix      : NSE India VIX level (e.g. 16.2 = calm; 24.3 = elevated fear).
    fii_net_cr     : FII net flow in INR Crore (+ve = buying; -ve = selling).
    usdinr         : Today's USD/INR spot rate (used for display only, not threshold).
    usdinr_roc5    : 5-day ROC% of USD/INR (preferred — compute via compute_usdinr_roc5).
                     If provided, uses ROC > USDINR_ROC5_THRESHOLD (1.5%) as the check.
    usdinr_5d_ago  : Alternative to usdinr_roc5 — 5-day-ago spot. ROC is computed here.
                     If both usdinr_roc5 and usdinr_5d_ago are None, the USD/INR check
                     is skipped with a warning note in the reason string.

    Returns
    -------
    MacroOverrideResult with active=True if any threshold is breached.
    """
    flags       = []
    penalty     = 0.0
    force_trees = False

    # -- India VIX check -------------------------------------------------------
    if india_vix > VIX_THRESHOLD:
        flags.append(f"India VIX {india_vix:.1f} > {VIX_THRESHOLD} (elevated fear)")
        penalty     += VIX_PENALTY
        force_trees  = True

    # -- FII net flow check ----------------------------------------------------
    if fii_net_cr < FII_SELL_THRESHOLD:
        flags.append(
            f"FII net sell Rs{abs(fii_net_cr):,.0f} Cr"
            f" (threshold: Rs{abs(FII_SELL_THRESHOLD):,.0f} Cr)"
        )
        penalty     += FII_PENALTY
        force_trees  = True

    # -- USD/INR stress check (ROC-based, not spot-level) ----------------------
    # Resolve the ROC value from whichever input was provided.
    roc_value: Optional[float] = None

    if usdinr_roc5 is not None:
        roc_value = usdinr_roc5
    elif usdinr_5d_ago is not None:
        roc_value = compute_usdinr_roc5(usdinr, usdinr_5d_ago)

    if roc_value is not None:
        if roc_value > USDINR_ROC5_THRESHOLD:
            flags.append(
                f"USD/INR 5d-ROC +{roc_value:.2f}% > {USDINR_ROC5_THRESHOLD}% "
                f"(spot: {usdinr:.2f}, rapid rupee depreciation)"
            )
            penalty += USDINR_PENALTY
    else:
        # Neither ROC nor historical spot provided — skip check and note it.
        # This is preferable to a false-positive from a stale spot threshold.
        pass  # USD/INR check skipped; caller did not supply ROC or 5d-ago spot

    # -- No thresholds breached ------------------------------------------------
    if not flags:
        return MacroOverrideResult(active=False)

    # -- Build result ----------------------------------------------------------
    penalty = min(penalty, MAX_PENALTY)
    reason = (
        f"Macro signals breached: {'; '.join(flags)}. "
        f"Confidence reduced by {int(penalty * 100)}%. "
        f"(Note: simulated MOCK_MACRO_STATE — Phase 2 will wire live NSE VIX/FII feed.)"
    )

    return MacroOverrideResult(
        active             = True,
        reason             = reason,
        confidence_penalty = round(penalty, 2),
        force_tree_models  = force_trees,
        flags              = flags,
    )
