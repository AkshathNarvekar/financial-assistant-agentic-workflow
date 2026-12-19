"""Empirical-Bayes style shrinkage of stock estimates toward sector, then market.

All numbers are Nifty-relative medians in percent, so the market-level prior is 0
(the market minus itself). With pseudo-count ``K`` (default 5) and ``n`` events:

    w(n)        = n / (n + K)
    sector_est  = w(n_sector) * sector_median + (1 - w(n_sector)) * 0
    stock_est   = w(n_stock)  * stock_median  + (1 - w(n_stock))  * sector_est

so the effective weights on (stock, sector, market) are

    w_stock   = w(n_stock)
    w_sector  = (1 - w_stock) * w(n_sector)
    w_market  = (1 - w_stock) * (1 - w(n_sector))

``shrunk_to`` records the largest of the three (ties go stock > sector > market).
A stock with no sector label uses the market prior directly. A stock with no
observations (n = 0) is estimated entirely from its sector, and is not published.
p25 / p75 are shifted by the same amount as the median (interval width unchanged);
``hit_rate`` and ``n_events`` stay the raw, unshrunk values. Deterministic: no
randomness, no fitted parameters.
"""

from __future__ import annotations

import numpy as np

K_PRIOR = 5.0


def weight(n: np.ndarray | float, k: float = K_PRIOR) -> np.ndarray | float:
    n = np.asarray(n, dtype=float)
    return n / (n + k)


def shrink_estimates(
    stock_median: np.ndarray,
    stock_n: np.ndarray,
    sector_idx: np.ndarray,
    sector_median: np.ndarray,
    sector_n: np.ndarray,
    k: float = K_PRIOR,
) -> dict[str, np.ndarray]:
    """Return shrunk stock medians, sector-prior values and per-stock weights.

    ``sector_idx`` is -1 for stocks without a sector. NaN medians count as n = 0.
    """
    stock_median = np.asarray(stock_median, dtype=float)
    stock_n = np.where(np.isfinite(stock_median), np.asarray(stock_n, dtype=float), 0.0)
    sector_median = np.asarray(sector_median, dtype=float)
    sector_n = np.where(np.isfinite(sector_median), np.asarray(sector_n, dtype=float), 0.0)

    w_c = weight(sector_n, k)
    sector_est = np.where(np.isfinite(sector_median), w_c * np.nan_to_num(sector_median), 0.0)

    has_sector = sector_idx >= 0
    safe = np.where(has_sector, sector_idx, 0)
    if len(sector_est):
        prior = np.where(has_sector, sector_est[safe], 0.0)
        w_c_stock = np.where(has_sector, w_c[safe], 0.0)
    else:
        prior = np.zeros(len(stock_median))
        w_c_stock = np.zeros(len(stock_median))

    w_s = weight(stock_n, k)
    est = w_s * np.nan_to_num(stock_median) + (1.0 - w_s) * prior
    w_sector = (1.0 - w_s) * w_c_stock
    w_market = 1.0 - w_s - w_sector
    return {
        "estimate": est, "sector_prior": prior,
        "w_stock": w_s, "w_sector": w_sector, "w_market": w_market,
        "sector_estimate": sector_est,
    }


def shrunk_to(w_stock: float, w_sector: float, w_market: float) -> str:
    """Name of the dominant component (ties: stock, then sector, then market)."""
    best = max((w_stock, 3), (w_sector, 2), (w_market, 1))
    return {3: "stock", 2: "sector", 1: "market"}[best[1]]
