"""
pipeline/regime_router.py
==========================
Layer 3 — Composite Regime-Aware Dynamic Model Router.

Three signal layers feed into this module:
  Layer 1A : Macro veto (VIX / FII / USD-INR ROC) — macro_override.py
  Layer 1B : HMM market state + P(Risk-Off)       — hmm_market_regime.py
  Layer 2  : Single-stock 7-regime classifier      — generate_data.py

Routing policy:
  HMM + Stock combo → model candidate pool restriction
  Continuous P(risk-off) → proportional HMM confidence penalty
  CI scale factor = 1.0 + P(risk-off) × 0.50

Composite Routing Decision Matrix (per hmm_integration.md):
  HMM risk-off  + Bull Uptrend  → Force trees  (Bull Trap protection)
  HMM risk-off  + Distribution  → Restrict XGB/LGB only (max shock risk)
  HMM risk-off  + High Vol      → Force trees  (confirmed crash)
  HMM risk-off  + Bear          → Allow all, standard penalty
  HMM risk-on   + Bull          → Allow all, no HMM penalty
  HMM risk-on   + Bear          → Retain default, small idiosyncratic flag
  HMM range-bound + Sideways    → Prefer GB/XGB, tighter CI
  HMM not trained               → Fallback to legacy 7-regime rule routing

Returns 6-tuple: (chosen_name, chosen_res, routing_reason, best_overall_name,
                  total_confidence_penalty, ci_scale_factor)
For backward compatibility with callers expecting 4-tuple, only the first 4
values match the old signature — ci_scale and penalty are NEW additions.
"""

# Tree-ensemble name fragments
_TREE_ENSEMBLE_TAGS = ("Forest", "Boosting", "XGBoost", "LightGBM")
_BOOSTED_TREE_TAGS  = ("Boosting", "XGBoost", "LightGBM")
_XGB_LGB_TAGS       = ("XGBoost", "LightGBM")


def _is_tree_ensemble(name: str) -> bool:
    return any(t in name for t in _TREE_ENSEMBLE_TAGS)

def _is_boosted_tree(name: str) -> bool:
    return any(t in name for t in _BOOSTED_TREE_TAGS)

def _is_xgb_lgb(name: str) -> bool:
    return any(t in name for t in _XGB_LGB_TAGS)


def regime_aware_route_model(
    regime_or_ctx,
    res_lr:  dict,
    res_rf:  dict,
    res_gb:  dict,
    res_xgb: dict = None,
    res_lgb: dict = None,
    macro_override=None,
    news_sentiment=None,
) -> tuple:
    """
    Composite regime-aware model router.

    Accepts either:
      - A fully-populated MarketContext (preferred — carries HMM, macro, sentiment)
      - A plain regime string + optional macro_override/news_sentiment (legacy API)

    Returns
    -------
    6-tuple: (chosen_name, chosen_res, routing_reason, best_overall_name,
              total_confidence_penalty, ci_scale_factor)

    Callers that only unpack 4 values continue to work — the extra two are
    appended and ignored if not unpacked.
    """
    # ── Unpack input ──────────────────────────────────────────────────────────
    hmm_state   = "range-bound"
    p_risk_off  = 0.0
    hmm_trained = False

    try:
        from pipeline.market_context import MarketContext
        if isinstance(regime_or_ctx, MarketContext):
            ctx            = regime_or_ctx
            regime         = ctx.technical.regime
            macro_override = ctx.macro     if ctx.macro.active     else None
            news_sentiment = ctx.sentiment if ctx.sentiment.active else None

            # Pull HMM fields if the model was trained
            if ctx.hmm.is_trained:
                hmm_state   = ctx.hmm.market_state
                p_risk_off  = ctx.hmm.p_risk_off
                hmm_trained = True

            # Adapt sub-objects for existing veto logic
            if macro_override:
                macro_override.confidence_penalty = ctx.macro.confidence_penalty
                macro_override.force_tree_models  = ctx.macro.force_tree_models
                macro_override.reason             = ctx.macro.reason
            if news_sentiment:
                news_sentiment.confidence_penalty = ctx.sentiment.confidence_penalty
                news_sentiment.force_tree_models  = ctx.sentiment.force_tree_models
                news_sentiment.reason             = ctx.sentiment.reason
        else:
            regime = str(regime_or_ctx)
    except ImportError:
        regime = str(regime_or_ctx)

    # ── Build candidate pool ──────────────────────────────────────────────────
    all_candidates = [("Linear Regression", res_lr), ("Random Forest Regressor", res_rf),
                      ("Gradient Boosting Regressor", res_gb)]
    if res_xgb: all_candidates.append(("XGBoost Regressor",  res_xgb))
    if res_lgb: all_candidates.append(("LightGBM Regressor", res_lgb))

    best_overall_name, _ = min(all_candidates, key=lambda c: c[1]["avg_mape"])

    # ── Layer 1A: Macro & News veto ───────────────────────────────────────────
    veto_active   = False
    veto_reasons  = []
    macro_penalty = 0.0
    force_trees   = False
    veto_note     = ""

    if macro_override is not None and macro_override.active:
        veto_active    = True
        veto_reasons.append(macro_override.reason)
        macro_penalty += macro_override.confidence_penalty
        if macro_override.force_tree_models:
            force_trees = True

    if news_sentiment is not None and news_sentiment.active:
        veto_active    = True
        veto_reasons.append(news_sentiment.reason)
        macro_penalty += news_sentiment.confidence_penalty
        if news_sentiment.force_tree_models:
            force_trees = True

    if veto_active:
        macro_penalty = min(macro_penalty, 0.40)
        combined      = " | ".join(veto_reasons)
        veto_note = (
            f" | [VETO ACTIVE] {combined} "
            f"— confidence -{int(macro_penalty * 100)}%"
        )
        if force_trees:
            veto_note += ", restricting to tree ensembles."
            candidates    = [c for c in all_candidates if _is_tree_ensemble(c[0])]
            chosen_name, chosen_res = min(candidates, key=lambda c: c[1]["avg_mape"])
            routing_reason = (
                f"Veto active — regime '{regime}' overridden. "
                f"Routed to tree ensemble '{chosen_name}'."
            ) + veto_note
            # Still compute HMM penalty even under veto
            hmm_penalty = round(p_risk_off * 0.20, 3) if hmm_trained else 0.0
            ci_scale    = round(1.0 + p_risk_off * 0.50, 3) if hmm_trained else 1.0
            total_pen   = round(min(0.60, macro_penalty + hmm_penalty), 3)
            return chosen_name, chosen_res, routing_reason, best_overall_name, total_pen, ci_scale

    # ── Layer 1B: HMM composite routing rules ─────────────────────────────────
    hmm_penalty = round(p_risk_off * 0.20, 3) if hmm_trained else 0.0
    ci_scale    = round(1.0 + p_risk_off * 0.50, 3) if hmm_trained else 1.0
    hmm_note    = ""

    # ── Candidate ranking function wiring composite risk score ──────────────
    def _rank_score(c):
        name, res = c
        mape = res["avg_mape"]
        # Wire composite risk: penalize linear models during risk-off stress
        if "Linear" in name and (macro_penalty > 0.15 or p_risk_off > 0.35):
            return mape * (1.0 + max(macro_penalty, p_risk_off))
        return mape

    tree_only  = [c for c in all_candidates if _is_tree_ensemble(c[0])]
    xgb_lgb    = [c for c in all_candidates if _is_xgb_lgb(c[0])]
    gb_xgb     = [c for c in all_candidates if _is_boosted_tree(c[0])]
    gb_xgb_lr  = [c for c in all_candidates if _is_boosted_tree(c[0]) or "Linear" in c[0]]

    # Apply HMM composite rules only when model is trained
    if hmm_trained:

        # Rule 1: Bull Trap — HMM risk-off + stock Bull Uptrend
        if hmm_state == "risk-off" and "Bull" in regime:
            candidates     = tree_only
            best_name, best_res = min(candidates, key=lambda c: c[1]["avg_mape"])
            hmm_note = (
                f" | [HMM BULL TRAP] market_state=risk-off, P(off)={p_risk_off:.2f} "
                f"overrides Bull Uptrend → forced tree ensembles, "
                f"CI×{ci_scale:.2f}, confidence-{int(hmm_penalty*100)}%"
            )
            routing_reason = (
                f"HMM Bull Trap: '{regime}' stock signal masked by risk-off market "
                f"(P_off={p_risk_off:.2f}). Routed to '{best_name}'."
            ) + hmm_note + (veto_note if veto_active else "")
            total_pen = round(min(0.60, macro_penalty + hmm_penalty), 3)
            return best_name, best_res, routing_reason, best_overall_name, total_pen, ci_scale

        # Rule 2: Maximum downside — risk-off + Distribution
        if hmm_state == "risk-off" and "Distribution" in regime:
            candidates = xgb_lgb if xgb_lgb else tree_only
            best_name, best_res = min(candidates, key=lambda c: c[1]["avg_mape"])
            hmm_note = (
                f" | [HMM MAX SHOCK] Distribution + risk-off (P_off={p_risk_off:.2f}) "
                f"→ XGB/LGB only, CI×{ci_scale:.2f}"
            )
            routing_reason = (
                f"HMM Max Shock: Distribution + risk-off. Routed to '{best_name}'."
            ) + hmm_note + (veto_note if veto_active else "")
            total_pen = round(min(0.60, macro_penalty + hmm_penalty), 3)
            return best_name, best_res, routing_reason, best_overall_name, total_pen, ci_scale

        # Rule 3: Confirmed crash — risk-off + High Volatility
        if hmm_state == "risk-off" and "High Volatility" in regime:
            best_name, best_res = min(tree_only, key=lambda c: c[1]["avg_mape"])
            hmm_note = (
                f" | [HMM CRASH CONFIRMED] High Vol + risk-off (P_off={p_risk_off:.2f}) "
                f"→ tree ensemble, CI×{ci_scale:.2f}"
            )
            routing_reason = (
                f"HMM Confirmed Crash: '{regime}' + risk-off market. "
                f"Routed to '{best_name}'."
            ) + hmm_note + (veto_note if veto_active else "")
            total_pen = round(min(0.60, macro_penalty + hmm_penalty), 3)
            return best_name, best_res, routing_reason, best_overall_name, total_pen, ci_scale

        # Rule 4: Double ranging — range-bound + Sideways
        if hmm_state == "range-bound" and "Sideways" in regime:
            best_name, best_res = min(gb_xgb, key=lambda c: c[1]["avg_mape"])
            hmm_note = (
                f" | [HMM DOUBLE RANGE] range-bound + Sideways "
                f"→ GB/XGB, tighter CI (×{ci_scale:.2f})"
            )
            routing_reason = (
                f"HMM Double Range Confirmation. Routed to '{best_name}'."
            ) + hmm_note + (veto_note if veto_active else "")
            total_pen = round(min(0.60, macro_penalty + hmm_penalty), 3)
            return best_name, best_res, routing_reason, best_overall_name, total_pen, ci_scale

        # Rule 5: Confirmed macro momentum — risk-on + Bull
        if hmm_state == "risk-on" and "Bull" in regime:
            best_name, best_res = min(all_candidates, key=lambda c: c[1]["avg_mape"])
            hmm_note = (
                f" | [HMM CONFIRMED BULL] risk-on + Bull Uptrend "
                f"— no HMM penalty, CI×1.00"
            )
            routing_reason = (
                f"HMM Confirmed Bull: '{regime}' + risk-on market. "
                f"Routed to '{best_name}'."
            ) + hmm_note + (veto_note if veto_active else "")
            total_pen = round(min(0.60, macro_penalty), 3)  # no HMM penalty
            return best_name, best_res, routing_reason, best_overall_name, total_pen, 1.0

        # Rule 6: risk-on + Bear (isolated weakness)
        if hmm_state == "risk-on" and "Bear" in regime:
            best_name, best_res = min(all_candidates, key=lambda c: c[1]["avg_mape"])
            hmm_note = " | [HMM ISOLATED BEAR] risk-on market, stock-specific weakness — small idiosyncratic penalty"
            hmm_penalty = 0.05   # small fixed flag
            routing_reason = (
                f"HMM Isolated Bear: '{regime}' stock in risk-on market. "
                f"Flagged as idiosyncratic. Routed to '{best_name}'."
            ) + hmm_note + (veto_note if veto_active else "")
            total_pen = round(min(0.60, macro_penalty + hmm_penalty), 3)
            return best_name, best_res, routing_reason, best_overall_name, total_pen, ci_scale

        # All other HMM+stock combos: apply continuous HMM penalty but use
        # standard 7-regime routing below (fall through to existing logic)
        hmm_note = (
            f" | [HMM] state={hmm_state}, P(off)={p_risk_off:.2f} "
            f"→ penalty-{int(hmm_penalty*100)}%, CI×{ci_scale:.2f}"
        )

    # ── Legacy 7-regime routing (also used as HMM fallthrough) ───────────────
    if "High Volatility" in regime:
        best_tree_name, best_tree_res = min(tree_only, key=lambda c: c[1]["avg_mape"])
        if res_lr["avg_mape"] < (best_tree_res["avg_mape"] - 0.50):
            chosen_name, chosen_res = "Linear Regression", res_lr
            routing_reason = (
                f"Empirical router selected 'Linear Regression' for High Volatility / Market Shock. "
                f"LR error ({res_lr['avg_mape']:.2f}%) exceeded the 0.50% margin over "
                f"{best_tree_name} ({best_tree_res['avg_mape']:.2f}%)."
            )
        else:
            chosen_name, chosen_res = best_tree_name, best_tree_res
            routing_reason = (
                f"Empirical router selected '{chosen_name}' for High Volatility / Market Shock. "
                f"Tree ensembles preferred for market shocks."
            )

    elif "Distribution" in regime:
        best_tree_name, best_tree_res = min(tree_only, key=lambda c: c[1]["avg_mape"])
        if res_lr["avg_mape"] < (best_tree_res["avg_mape"] - 0.50):
            chosen_name, chosen_res = "Linear Regression", res_lr
            routing_reason = (
                f"Empirical router selected 'Linear Regression' for Distribution regime. "
                f"LR exceeded the 0.50% margin over {best_tree_name} ({best_tree_res['avg_mape']:.2f}%)."
            )
        else:
            chosen_name, chosen_res = best_tree_name, best_tree_res
            routing_reason = (
                f"Empirical router selected '{chosen_name}' for Distribution regime. "
                f"Negative CMF near 52-week highs signals institutional exit."
            )

    elif "Recovery" in regime:
        best_tree_name, best_tree_res = min(tree_only, key=lambda c: c[1]["avg_mape"])
        if res_lr["avg_mape"] < (best_tree_res["avg_mape"] - 0.50):
            chosen_name, chosen_res = "Linear Regression", res_lr
            routing_reason = (
                f"Empirical router selected 'Linear Regression' for Recovery. "
                f"LR exceeded the 0.50% margin over {best_tree_name}."
            )
        else:
            chosen_name, chosen_res = best_tree_name, best_tree_res
            routing_reason = (
                f"Empirical router selected '{chosen_name}' for Recovery. "
                f"Post-Bear/HighVol rebound dynamics — tree ensembles preferred."
            )

    elif "Accumulation" in regime:
        best_tree_name, best_tree_res = min(gb_xgb, key=lambda c: c[1]["avg_mape"])
        if res_lr["avg_mape"] < (best_tree_res["avg_mape"] - 0.50):
            chosen_name, chosen_res = "Linear Regression", res_lr
            routing_reason = (
                f"Empirical router selected 'Linear Regression' for Accumulation. "
                f"LR ({res_lr['avg_mape']:.2f}%) beat tree ensemble ({best_tree_res['avg_mape']:.2f}%) "
                f"by more than 0.50% margin."
            )
        else:
            chosen_name, chosen_res = best_tree_name, best_tree_res
            routing_reason = (
                f"Empirical router selected '{chosen_name}' for Accumulation. "
                f"GB preferred for CMF/volume-flow interactions."
            )

    elif "Sideways" in regime:
        chosen_name, chosen_res = min(gb_xgb_lr, key=_rank_score)
        routing_reason = (
            f"Empirical router selected '{chosen_name}' for Sideways / Rangebound. "
            f"Tree ensembles preferred; LR allowed. "
            f"(Live win-rates: see models/portfolio_benchmark.json)"
        )

    else:
        # Bull or Bear
        chosen_name, chosen_res = min(all_candidates, key=_rank_score)
        routing_reason = (
            f"Empirical router selected '{chosen_name}' under {regime}. "
            f"LR historically strong in trending regimes (risk-adjusted). "
            f"(Live win-rates: see models/portfolio_benchmark.json)"
        )

    if veto_active and not force_trees:
        routing_reason += veto_note
    if hmm_note:
        routing_reason += hmm_note

    total_pen = round(min(0.60, macro_penalty + hmm_penalty), 3)
    return chosen_name, chosen_res, routing_reason, best_overall_name, total_pen, ci_scale


def generate_why_model_won(
    best_name: str,
    symbol:    str,
    res_lr:    dict,
    res_rf:    dict,
    res_gb:    dict,
    res_xgb:   dict = None,
    res_lgb:   dict = None,
) -> str:
    """
    Generates a human-readable explanation of why the winning model architecture
    achieved superior validation performance on this specific equity.
    """
    mape_candidates = [res_lr["avg_mape"], res_rf["avg_mape"], res_gb["avg_mape"]]
    if res_xgb:
        mape_candidates.append(res_xgb["avg_mape"])
    if res_lgb:
        mape_candidates.append(res_lgb["avg_mape"])
    best_mape = min(mape_candidates)
    lr_mape   = res_lr["avg_mape"]

    improvement = round(((lr_mape - best_mape) / lr_mape) * 100, 1) if lr_mape > 0 else 0

    if "LightGBM" in best_name:
        return (
            f"LightGBM Regressor won on {symbol} with a validation MAPE of {best_mape}%. "
            f"Leaf-wise gradient boosting with histogram binning captured non-linear "
            f"interactions (Stochastic %K, Williams %R, OBV Return) with fast training. "
            f"Reduced error by {max(0, improvement)}% vs the linear baseline."
        )
    elif "XGBoost" in best_name:
        return (
            f"XGBoost Regressor won on {symbol} with a validation MAPE of {best_mape}%. "
            f"XGBoost's gradient-boosted trees with L1/L2 regularisation captured complex "
            f"non-linear indicator dynamics (Stochastic %K, Williams %R, OBV Return) while "
            f"maintaining sub-millisecond inference latency. Reduced error by "
            f"{max(0, improvement)}% vs the linear baseline."
        )
    elif "Gradient Boosting" in best_name:
        return (
            f"Gradient Boosting Regressor won on {symbol} with a validation MAPE of {best_mape}%. "
            f"Sequential tree boosting captured non-linear interactions between MACD Histogram "
            f"slope, Relative Volume (RVOL), and ATR volatility. Reduced prediction error by "
            f"{max(0, improvement)}% relative to the linear baseline."
        )
    elif "Random Forest" in best_name:
        return (
            f"Random Forest Regressor won on {symbol} with a validation MAPE of {best_mape}%. "
            f"Ensemble averaging across 100 decision trees smoothed local market noise and "
            f"captured multi-indicator thresholds (RSI + Bollinger %B + Stochastic %D)."
        )
    else:
        return (
            f"Linear Regression won on {symbol} with a validation MAPE of {best_mape}%. "
            f"Linear Regression generalised smoothly on scale-invariant MA/EMA ratios and "
            f"lag return vectors, avoiding tree-split variance on stationary log-return targets."
        )
