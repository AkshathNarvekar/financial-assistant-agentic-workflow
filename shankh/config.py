"""
bandforge.config / shankh.config
================================
Single source of truth for every tunable in the Price Band & Volatility
Corridor Engine (Project BE1).

Nothing in this module reads data or trains anything; it only declares the
contract the other modules obey.
"""

# shankh

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

TRADING_DAYS: int = 252
EPS: float = 1e-12

# Feller (1951) / Parkinson (1980) expectation constant: E[range / (sigma * sqrt(H))] = sqrt(8 / pi)
FELLER_RANGE_CONSTANT: float = round(math.sqrt(8.0 / math.pi), 10)  # ~1.5957691216


@dataclass
class Config:
    # ---------------- IO & Environment ----------------
    # Portable path resolution: defaults to relative local repo directories
    universe_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("SHANKH_UNIVERSE_DIR", "./data/universe")
        )
    )
    out_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("SHANKH_OUT_DIR", "./bandforge_out")
        )
    )
    price_col_adjust: bool = True          # back-adjust OHLC by AdjClose/Close
    file_glob: str = "*.csv"

    # ---------------- Horizons ----------------
    horizons: Sequence[int] = (1, 5, 10)

    # ---------------- Universe Screening ----------------
    min_rows: int = 1250                   # >= ~5y of daily bars
    min_median_turnover: float = 1.0e7     # INR/day (1 Crore INR/day liquidity floor)
    max_zero_volume_frac: float = 0.02
    max_tickers: int = 25
    n_strata: int = 5                      # quintiles of log median turnover
    seed: int = 42

    # ---------------- Feature / Target Engine ----------------
    vol_window: int = 20                   # baseline realised-vol window (bars)
    vol_floor_daily: float = 5.0e-4        # 5bp/day floor on the normaliser
    vol_cap_daily: float = 0.25            # 25%/day cap (bad prints / circuit halts)
    feature_clip: float = 5.0              # winsorisation threshold on z-like features (±5.0 sigma)
    min_history_warmup: int = 260          # rows dropped at the head per ticker (~1 trading year)

    # ---------------- EDA / Redundancy Pruning ----------------
    spearman_threshold: float = 0.70       # aggressive collinearity pruning: |rho| >= 0.70 => redundant
    adf_alpha: float = 0.05                # ADF test p-value threshold for stationarity gating
    eda_sample_rows: int = 60_000          # cap for rank-correlation computation
    max_retained_features: int = 14        # hard ceiling to prevent noise memorisation & leaf dilution

    # ---------------- Walk-Forward Validation (Trading Bars) ----------------
    test_block: int = 126                  # trading bars per test fold (~6 months)
    cal_block: int = 252                   # trading bars reserved for conformal calibration (~1 year)
    min_fit_days: int = 504                # trading bars minimum for fit set (~2 years)
    embargo_extra: int = 1                 # purge buffer: embargo = H + embargo_extra

    # ---------------- Model & Quantiles (Anti-Collapse Hyperparameters) ----------------
    backend: str = "auto"                  # auto | catboost | lightgbm | sklearn
    n_estimators: int = 450                # regularised tree count to prevent overfitting
    learning_rate: float = 0.025           # conservative shrinkage parameter
    max_depth: int = 4                     # structural constraint on corridor quantile ensembles
    min_child_samples: int = 60            # allows capturing localized regime states without single-bar noise
    subsample: float = 0.8                 # row subsampling fraction (bagging)
    colsample_bytree: float = 0.85         # feature subsampling: breaks dominance of primary vol features
    early_stopping_rounds: int = 50

    # ---------------- Point Drift Model (Dedicated Anti-Persistence Controls) ----------------
    point_max_depth: int = 3               # shallow trees for weak directional signal (prevents 0-shrinkage)
    point_min_child_samples: int = 50      # terminal leaf support for drift regressor
    point_huber_delta: float = 0.5         # Huber threshold in standardized return units (L1 tail penalty)

    # Coverage levels: inner ~ 1.0 sigma (68.27%), outer ~ 1.645 sigma (90.00%)
    coverage_inner: float = 0.6827
    coverage_outer: float = 0.9000

    # ---------------- Dashboard / Reporting ----------------
    dashboard_ticker: str | None = None
    dashboard_year: int | None = None

    # ---------------- Derived & Contract Enforcements ----------------
    def __post_init__(self) -> None:
        self.universe_dir = Path(self.universe_dir)
        self.out_dir = Path(self.out_dir)
        self.horizons = tuple(int(h) for h in self.horizons)
        if not (0.0 < self.coverage_inner < self.coverage_outer < 1.0):
            raise ValueError(
                f"Invalid coverage levels: 0 < coverage_inner ({self.coverage_inner}) "
                f"< coverage_outer ({self.coverage_outer}) < 1.0 required."
            )

    @property
    def alphas_lower(self) -> tuple[float, float]:
        """
        Symmetric lower quantile levels fitted on downside excursions.
        For 90% outer and 68.27% inner two-sided coverage:
            outer tail = (1 - 0.9000) / 2 = 0.0500  (~ -1.645 sigma)
            inner tail = (1 - 0.6827) / 2 = 0.1587  (~ -1.000 sigma)
        """
        alpha_outer_tail = (1.0 - self.coverage_outer) / 2.0
        alpha_inner_tail = (1.0 - self.coverage_inner) / 2.0
        return (round(alpha_outer_tail, 4), round(alpha_inner_tail, 4))

    @property
    def alphas_upper(self) -> tuple[float, float]:
        """
        Symmetric upper quantile levels fitted on upside excursions.
        For 90% outer and 68.27% inner two-sided coverage:
            inner tail = 1 - (1 - 0.6827) / 2 = 0.8413  (~ +1.000 sigma)
            outer tail = 1 - (1 - 0.9000) / 2 = 0.9500  (~ +1.645 sigma)
        """
        alpha_inner_tail = (1.0 - self.coverage_inner) / 2.0
        alpha_outer_tail = (1.0 - self.coverage_outer) / 2.0
        return (round(1.0 - alpha_inner_tail, 4), round(1.0 - alpha_outer_tail, 4))

    @property
    def alphas_terminal(self) -> tuple[float, float, float, float]:
        """Monotonic quantile levels for terminal drift (q05, q16, q84, q95)."""
        lo, up = self.alphas_lower, self.alphas_upper
        return (lo[0], lo[1], up[0], up[1])

    def dirs(self) -> dict[str, Path]:
        """Create and return standard operational directory structure."""
        d = {
            "root": self.out_dir,
            "datasets": self.out_dir / "datasets",
            "reports": self.out_dir / "reports",
            "models": self.out_dir / "models",
            "figures": self.out_dir / "figures",
            "eval": self.out_dir / "eval_results",
        }
        for p in d.values():
            p.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, path: Path | str) -> None:
        """Serialize configuration state to an auditable JSON file."""
        payload = {
            k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v)
            for k, v in asdict(self).items()
        }
        Path(path).write_text(json.dumps(payload, indent=2))