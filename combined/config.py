"""
combined/config.py
==================
UnifiedConfig — single source of truth for every tunable in the
integrated regime-conditioned price band engine.

Inherits all shankh.Config fields by composition (not inheritance,
to avoid breaking shankh's dataclass __post_init__ contract) and
adds the regime-layer tunables.

Usage
-----
    from combined.config import UnifiedConfig
    cfg = UnifiedConfig()                  # all defaults
    shankh_cfg = cfg.to_shankh_config()   # pass to shankh pipeline
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

# ── Re-export shankh constants so downstream code only imports from here ──
TRADING_DAYS: int = 252
EPS: float = 1e-12
FELLER_RANGE_CONSTANT: float = round(math.sqrt(8.0 / math.pi), 10)


@dataclass
class UnifiedConfig:
    # ── IO & Environment ────────────────────────────────────────────────
    universe_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SHANKH_UNIVERSE_DIR", "./data/universe"))
    )
    out_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SHANKH_OUT_DIR", "./combined_out"))
    )
    price_col_adjust: bool = True
    file_glob: str = "*.csv"

    # ── Horizons ────────────────────────────────────────────────────────
    horizons: Sequence[int] = (1, 5, 10)

    # ── Universe Screening ──────────────────────────────────────────────
    min_rows: int = 1250
    min_median_turnover: float = 1.0e7
    max_zero_volume_frac: float = 0.02
    max_tickers: int = 25
    n_strata: int = 5
    seed: int = 42

    # ── Feature / Target Engine ─────────────────────────────────────────
    vol_window: int = 20
    vol_floor_daily: float = 5.0e-4
    vol_cap_daily: float = 0.25
    feature_clip: float = 5.0
    min_history_warmup: int = 260

    # ── EDA / Redundancy Pruning ────────────────────────────────────────
    spearman_threshold: float = 0.70
    adf_alpha: float = 0.05
    eda_sample_rows: int = 60_000
    max_retained_features: int = 14

    # ── Walk-Forward Validation ─────────────────────────────────────────
    test_block: int = 126
    cal_block: int = 252
    min_fit_days: int = 504
    embargo_extra: int = 1

    # ── Model & Quantile Ensembles ──────────────────────────────────────
    backend: str = "auto"
    n_estimators: int = 450
    learning_rate: float = 0.025
    max_depth: int = 4
    min_child_samples: int = 60
    subsample: float = 0.8
    colsample_bytree: float = 0.85
    early_stopping_rounds: int = 50

    # ── Point Drift Model ───────────────────────────────────────────────
    point_max_depth: int = 3
    point_min_child_samples: int = 50
    point_huber_delta: float = 0.5

    # ── Coverage Levels ─────────────────────────────────────────────────
    coverage_inner: float = 0.6827   # ~1.0 sigma
    coverage_outer: float = 0.9000   # ~1.645 sigma

    # ── Dashboard / Reporting ───────────────────────────────────────────
    dashboard_ticker: str | None = None
    dashboard_year: int | None = None

    # ── Regime Layer ────────────────────────────────────────────────────
    # Minimum non-overlapping test dates per regime bucket for a
    # conditional Kupiec test to be considered valid. Below this, the
    # scaler falls back to unconditional band (scale = 1.0).
    regime_min_bucket_dates: int = 60

    # Regime sigma scalers applied to the corridor half-width.
    # Scalers are capped to [scale_floor, scale_cap] to prevent
    # the regime layer from creating extreme band distortions.
    # Keys must match the label strings produced by label_regime().
    regime_scale_floor: float = 0.70    # minimum allowed scaler
    regime_scale_cap: float = 1.50      # maximum allowed scaler

    # Default regime scalers (conservative starting points, not backtested).
    # These are only applied if the regime bucket passes the min-date guard.
    # Override per experiment in the config JSON.
    regime_scalers: dict = field(default_factory=lambda: {
        "High Volatility / Market Shock": 1.25,
        "Distribution":                   1.15,
        "Recovery":                        1.10,
        "Accumulation":                    1.00,
        "Sideways / Rangebound":           0.90,
        "Bull Uptrend":                    0.95,
        "Bear Downtrend":                  1.10,
        "Unknown":                         1.00,
    })

    # ── Macro Override ──────────────────────────────────────────────────
    # Thresholds that widen the band independent of regime label.
    # Source: Indian Technical Indicators Reference, June 2026.
    # These are starting points — not empirically backtested thresholds.
    macro_vix_threshold: float = 20.0
    macro_fii_sell_threshold: float = -2000.0
    macro_usdinr_threshold: float = 85.0

    # Multiplier applied to the band on top of regime scaler
    # when at least one macro threshold is breached.
    macro_breach_extra_scale: float = 1.10

    # ── Regime Label Stability ──────────────────────────────────────────
    # If autocorrelation of the regime label series (encoded as int)
    # falls below this threshold, emit a warning — the labels are
    # too noisy to provide useful conditioning.
    regime_stability_warn_threshold: float = 0.50

    # ────────────────────────────────────────────────────────────────────
    def __post_init__(self) -> None:
        self.universe_dir = Path(self.universe_dir)
        self.out_dir = Path(self.out_dir)
        self.horizons = tuple(int(h) for h in self.horizons)
        if not (0.0 < self.coverage_inner < self.coverage_outer < 1.0):
            raise ValueError(
                f"Invalid coverage levels: 0 < coverage_inner ({self.coverage_inner}) "
                f"< coverage_outer ({self.coverage_outer}) < 1.0 required."
            )
        # Clamp scaler bounds
        for regime, sc in self.regime_scalers.items():
            clamped = max(self.regime_scale_floor, min(self.regime_scale_cap, sc))
            if clamped != sc:
                self.regime_scalers[regime] = clamped

    @property
    def alphas_lower(self) -> tuple[float, float]:
        alpha_outer = (1.0 - self.coverage_outer) / 2.0
        alpha_inner = (1.0 - self.coverage_inner) / 2.0
        return (round(alpha_outer, 4), round(alpha_inner, 4))

    @property
    def alphas_upper(self) -> tuple[float, float]:
        alpha_inner = (1.0 - self.coverage_inner) / 2.0
        alpha_outer = (1.0 - self.coverage_outer) / 2.0
        return (round(1.0 - alpha_inner, 4), round(1.0 - alpha_outer, 4))

    @property
    def alphas_terminal(self) -> tuple[float, float, float, float]:
        lo, up = self.alphas_lower, self.alphas_upper
        return (lo[0], lo[1], up[0], up[1])

    def dirs(self) -> dict[str, Path]:
        """Create and return standard operational directory structure."""
        d = {
            "root":     self.out_dir,
            "datasets": self.out_dir / "datasets",
            "reports":  self.out_dir / "reports",
            "models":   self.out_dir / "models",
            "figures":  self.out_dir / "figures",
            "eval":     self.out_dir / "eval_results",
        }
        for p in d.values():
            p.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, path: Path | str) -> None:
        """Serialize config to auditable JSON."""
        payload = {
            k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v)
            for k, v in asdict(self).items()
        }
        Path(path).write_text(json.dumps(payload, indent=2))

    def to_shankh_config(self):
        """
        Return a shankh.Config instance populated from this UnifiedConfig.
        Lets the shankh pipeline run unchanged.
        """
        from shankh.config import Config as ShankhConfig
        return ShankhConfig(
            universe_dir=self.universe_dir,
            out_dir=self.out_dir,
            price_col_adjust=self.price_col_adjust,
            file_glob=self.file_glob,
            horizons=self.horizons,
            min_rows=self.min_rows,
            min_median_turnover=self.min_median_turnover,
            max_zero_volume_frac=self.max_zero_volume_frac,
            max_tickers=self.max_tickers,
            n_strata=self.n_strata,
            seed=self.seed,
            vol_window=self.vol_window,
            vol_floor_daily=self.vol_floor_daily,
            vol_cap_daily=self.vol_cap_daily,
            feature_clip=self.feature_clip,
            min_history_warmup=self.min_history_warmup,
            spearman_threshold=self.spearman_threshold,
            adf_alpha=self.adf_alpha,
            eda_sample_rows=self.eda_sample_rows,
            max_retained_features=self.max_retained_features,
            test_block=self.test_block,
            cal_block=self.cal_block,
            min_fit_days=self.min_fit_days,
            embargo_extra=self.embargo_extra,
            backend=self.backend,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            early_stopping_rounds=self.early_stopping_rounds,
            point_max_depth=self.point_max_depth,
            point_min_child_samples=self.point_min_child_samples,
            point_huber_delta=self.point_huber_delta,
            coverage_inner=self.coverage_inner,
            coverage_outer=self.coverage_outer,
            dashboard_ticker=self.dashboard_ticker,
            dashboard_year=self.dashboard_year,
        )
