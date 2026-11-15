"""
combined  —  Regime-Conditioned Price Band Engine
=================================================
Integrates:
  * shankh/   (price band + conformal calibration engine)
  * pipeline/ (market regime router + macro/news veto layer)

Neither original package is modified. This package imports both as
read-only dependencies and orchestrates them with explicit, auditable
integration points.

Public surface
--------------
  combined.config   : UnifiedConfig  (superset of both configs)
  combined.regime   : label_regime() — no-lookahead regime labeler
  combined.features : build_panel()  — adds regime column to shankh panel
  combined.scaler   : RegimeScaler   — per-regime band post-processing
  combined.evaluate : per-regime Kupiec + Winkler scorecard
  combined.pipeline : run_combined() — end-to-end orchestration

Design invariants
-----------------
1. Regime label at row t uses ONLY information from [t-H_max .. t].
   No forward features, no future target columns.
2. Band width is conditioned on regime ONLY as a post-processing
   step on top of the unconditional conformal corridors. The
   underlying quantile models are not retrained per regime
   (not enough test rows per bucket for that to be valid).
3. Per-regime Kupiec POF is reported alongside the marginal score.
   If conditional coverage is not better than marginal, the scaler
   is marked INCONCLUSIVE and the unconditional band is used.
4. All loopholes from the integration analysis are addressed here.
   See docs/INTEGRATION_LOOPHOLES.md for a checklist.
"""

__version__ = "0.1.0"
