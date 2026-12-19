"""Scenario simulation: many simulated paths for the index, and for a stock or sector tied to the same market paths.

Method (filtered historical simulation):
  * Daily volatility today is an exponentially weighted estimate of recent returns; over the horizon it decays back toward
    its long-run level at a fixed daily persistence ``phi``.
  * A scheduled event multiplies the volatility of the day it reacts on (multipliers come from similar past situations,
    see events.py).
  * The shocks are real past returns divided by their own day's volatility, resampled with replacement, so fat tails and
    skew are kept instead of assuming a bell curve.
  * Drift is a shrunk historical mean. No direction view is built in.
  * A stock or sector is ``beta x market + its own residual``: it reuses the market paths, so it stays consistent with the
    index, and the residual is resampled from its own standardized residuals.

Point in time: every estimate uses data up to and including ``as_of`` only. The output is a spread of outcomes, not a prediction.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


class InsufficientHistory(ValueError):
    """Not enough clean history to estimate the model."""


@dataclass(frozen=True)
class SimParams:
    n_paths: int = 1000
    ewma_lambda: float = 0.94        # RiskMetrics decay for today's volatility
    phi: float = 0.97                # daily persistence of the gap between today's and long-run variance (half-life about 23 sessions)
    lr_window: int = 1000            # sessions for the long-run variance, the shocks and the drift
    drift_shrink: float = 0.5        # share of the historical mean return kept as drift
    min_history: int = 250
    beta_window: int = 252
    beta_shrink: float = 0.67        # weight on the estimated beta; the rest pulls toward 1
    resid_window: int = 500
    index_block: int = 1             # resample runs of this many consecutive index shocks (1 = independent draws)
    resid_block: int = 1             # the same for a stock's or sector's own residual
    seed: int = 7
    keep_paths: int = 40             # paths kept for drawing
    stoch_vol: bool = False          # per-path uncertainty about the volatility level (docs/stochastic_vol_plan.md); index only


@dataclass
class SimResult:
    horizon: int
    qs: tuple[float, ...]
    quantiles: np.ndarray            # (horizon, len(qs)) cumulative simple return after 1..horizon sessions
    prob_up: np.ndarray              # (horizon,) share of paths above zero
    mean: np.ndarray                 # (horizon,)
    sigma: np.ndarray                # (horizon,) daily volatility used, event multipliers included
    logr: np.ndarray = field(repr=False, default_factory=lambda: np.empty((0, 0), dtype=np.float32))   # (n_paths, horizon) daily log returns
    sample_paths: np.ndarray = field(repr=False, default_factory=lambda: np.empty((0, 0)))
    last_date: Any = None
    last_close: float = math.nan
    meta: dict[str, Any] = field(default_factory=dict)
    relative: "SimResult | None" = None   # for a member: its return minus the index's, path by path

    def q(self, h: int, quantile: float) -> float:
        return float(self.quantiles[h - 1, self.qs.index(quantile)])

    def frame(self) -> pd.DataFrame:
        out = pd.DataFrame(self.quantiles, columns=[f"p{int(q * 100):02d}" for q in self.qs], index=pd.RangeIndex(1, self.horizon + 1, name="session"))
        out["prob_up"], out["mean"], out["sigma_daily"] = self.prob_up, self.mean, self.sigma
        return out


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------

def log_returns(close: pd.Series, as_of: Any = None) -> pd.Series:
    """Daily log returns from closes up to `as_of`; non-positive or missing closes are dropped, not bridged."""
    s = close.astype(float)
    if as_of is not None:
        s = s[s.index <= pd.Timestamp(as_of)]
    s = s[np.isfinite(s.to_numpy()) & (s.to_numpy() > 0)]
    return np.log(s).diff().dropna()


def ewma_variance(r: np.ndarray, lam: float) -> np.ndarray:
    """s2[t] is the variance expected for r[t] using returns before t; s2[len(r)] is the forecast for the next session."""
    s2 = np.empty(len(r) + 1)
    s2[0] = max(float(np.var(r[: min(30, len(r))])), 1e-10)
    for t in range(len(r)):
        s2[t + 1] = lam * s2[t] + (1.0 - lam) * r[t] * r[t]
    return s2


def standardized(r: np.ndarray, s2: np.ndarray, burn: int = 60) -> np.ndarray:
    """Returns divided by their own day's volatility, re-centred and scaled to mean 0, variance 1."""
    z = r[burn:] / np.sqrt(s2[burn:len(r)])
    z = z[np.isfinite(z)]
    if len(z) < 50:
        raise InsufficientHistory("fewer than 50 usable standardized returns")
    z = (z - z.mean()) / (z.std() or 1.0)
    return z


def draw_shocks(z: np.ndarray, shape: tuple[int, int], block: int, rng: np.random.Generator) -> np.ndarray:
    """Standardized shocks for `shape` = (paths, sessions). block 1 draws each independently; a longer block draws runs of
    consecutive shocks, so trends and clustering in the history carry into the simulated paths."""
    n, horizon = shape
    block = int(min(max(block, 1), len(z)))
    if block <= 1:
        return z[rng.integers(0, len(z), size=shape)]
    n_blocks = -(-horizon // block)
    starts = rng.integers(0, len(z) - block + 1, size=(n, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, n_blocks * block)[:, :horizon]
    return z[idx]


def variance_path(s2_next: float, long_run: float, phi: float, horizon: int) -> np.ndarray:
    h = np.arange(horizon)
    return long_run + (s2_next - long_run) * phi ** h


def svol_params(s2: np.ndarray, window: int = 1000, lag: int = 21) -> tuple[float, float]:
    """(rho, eta) of an AR(1) for log-variance, from the EWMA variance series only: rho from the lag-`lag` autocorrelation, eta from the
    series' own dispersion. Nothing is fitted to coverage."""
    x = np.log(np.maximum(s2[-window:], 1e-12))
    if len(x) <= lag + 30:
        return 0.97, 0.0
    c = float(np.corrcoef(x[:-lag], x[lag:])[0, 1])
    rho = float(min(0.999, max(0.90, (max(c, 1e-6)) ** (1.0 / lag))))
    eta = math.sqrt(float(np.var(x)) * (1.0 - rho * rho))
    return rho, eta


def svol_factors(rho: float, eta: float, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Multiplier on daily volatility per path and session: sqrt(exp(x_t - Var(x_t)/2)), x an AR(1) started at 0, so the mean variance is unchanged."""
    n, horizon = shape
    e = rng.standard_normal(size=shape)
    x = np.zeros(shape)
    prev = np.zeros(n)
    for t in range(horizon):
        prev = rho * prev + eta * e[:, t]
        x[:, t] = prev
    t = np.arange(1, horizon + 1)
    var_x = eta * eta * (1.0 - rho ** (2 * t)) / (1.0 - rho * rho)
    return np.exp(0.5 * (x - 0.5 * var_x[None, :]))


def _rng(seed: int, as_of: Any, key: str) -> np.random.Generator:
    """A generator seeded from (seed, as_of date, subject), so no two stocks or dates reuse the same draws (common random numbers
    would correlate sampling errors across them); still fully reproducible."""
    day = int(pd.Timestamp(as_of).normalize().toordinal())
    return np.random.default_rng(np.random.SeedSequence([int(seed), day, zlib.crc32(key.encode("utf-8"))]))


def _quantile_table(sim_ret: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    return np.quantile(sim_ret, qs, axis=0).T


def _finish(logr: np.ndarray, sigma: np.ndarray, params: SimParams, last_date: Any, last_close: float, meta: dict[str, Any],
            qs: tuple[float, ...] = QUANTILES) -> SimResult:
    sim = np.expm1(np.cumsum(logr, axis=1))
    return SimResult(horizon=logr.shape[1], qs=qs, quantiles=_quantile_table(sim, qs), prob_up=(sim > 0).mean(axis=0), mean=sim.mean(axis=0),
                     sigma=sigma, logr=logr.astype(np.float32), sample_paths=sim[: params.keep_paths].astype(np.float32),
                     last_date=last_date, last_close=last_close, meta=meta)


# ---------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------

def simulate_index(close: pd.Series, as_of: Any, horizon: int, params: SimParams = SimParams(),
                   event_mult: Mapping[int, float] | None = None, default_mult: float = 1.0, mu_day1_shift: float = 0.0) -> SimResult:
    """Fan of the index's cumulative return over 1..horizon sessions after `as_of`.
    `event_mult` maps a session offset (1 = the next session) to the volatility multiplier of that day; every other day
    uses `default_mult` (below 1 when event days are scaled up, see events.BaseRatio). `mu_day1_shift` moves the centre of the first session only
    (the previous US session, see overnight.py); stocks and sectors tied to this fan inherit beta times it."""
    r = log_returns(close, as_of)
    if len(r) < params.min_history:
        raise InsufficientHistory(f"{len(r)} returns before {as_of}, need {params.min_history}")
    rv = r.to_numpy()[-max(params.lr_window, params.min_history) - 200:]
    s2 = ewma_variance(rv, params.ewma_lambda)
    lr_var = float(np.mean(rv[-params.lr_window:] ** 2))
    var_h = variance_path(float(s2[-1]), lr_var, params.phi, horizon)
    mult = np.full(horizon, float(default_mult))
    for off, m in (event_mult or {}).items():
        if 1 <= off <= horizon:
            mult[off - 1] = float(m)
    sigma = np.sqrt(var_h) * mult
    z = standardized(rv, s2)[-params.lr_window:]
    mu = params.drift_shrink * float(np.mean(rv[-params.lr_window:]))
    rng = _rng(params.seed, as_of, "index")
    eps = draw_shocks(z, (params.n_paths, horizon), params.index_block, rng)
    sigma_paths = sigma[None, :]
    svol = None
    if params.stoch_vol:
        rho, eta = svol_params(s2, params.lr_window)
        sigma_paths = sigma_paths * svol_factors(rho, eta, (params.n_paths, horizon), _rng(params.seed + 2, as_of, "svol"))
        svol = {"rho": round(rho, 4), "eta": round(eta, 4)}
    logr = mu + sigma_paths * eps
    logr[:, 0] += mu_day1_shift
    meta = {"model": "index", "overnight_shift": float(mu_day1_shift), "n_hist": int(len(r)), "sigma_today_ann": float(math.sqrt(s2[-1] * 252)),
            "sigma_long_run_ann": float(math.sqrt(lr_var * 252)), "stoch_vol": svol, "mu_daily": mu, "event_mult": dict(event_mult or {}), "default_mult": float(default_mult),
            "params": params.__dict__.copy()}
    return _finish(logr, sigma, params, close.index[close.index <= pd.Timestamp(as_of)][-1], float(close[close.index <= pd.Timestamp(as_of)].iloc[-1]), meta)


# ---------------------------------------------------------------------------
# stock or sector
# ---------------------------------------------------------------------------

def simulate_member(market: SimResult, member_close: pd.Series, index_close: pd.Series, as_of: Any,
                    params: SimParams = SimParams(), relative_drift: float = 0.0, key: str | None = None) -> SimResult:
    """Fan for one stock or sector tied to `market` (from simulate_index with the same params): beta times the market's daily
    returns plus its own resampled residual. `relative_drift` is an optional daily drift versus the market (default none)."""
    rs = log_returns(member_close, as_of)
    rm = log_returns(index_close, as_of)
    both = pd.concat([rs.rename("s"), rm.rename("m")], axis=1, join="inner").dropna()
    if len(both) < max(params.beta_window, 120):
        raise InsufficientHistory(f"{len(both)} overlapping returns, need {max(params.beta_window, 120)}")
    s, m = both["s"].to_numpy(), both["m"].to_numpy()
    w = slice(-params.beta_window, None)
    var_m = float(np.var(m[w]))
    beta_raw = float(np.cov(s[w], m[w])[0, 1] / var_m) if var_m > 0 else 1.0
    beta = params.beta_shrink * beta_raw + (1.0 - params.beta_shrink)
    resid = s - beta * m
    rv = resid[-max(params.lr_window, params.resid_window) - 200:]
    s2 = ewma_variance(rv, params.ewma_lambda)
    lr_var = float(np.mean(rv[-params.lr_window:] ** 2))
    var_h = variance_path(float(s2[-1]), lr_var, params.phi, market.horizon)
    z = standardized(rv, s2)[-params.resid_window:]
    rng = _rng(params.seed + 1, as_of, key if key is not None else str(getattr(member_close, "name", "") or ""))
    eps = draw_shocks(z, market.logr.shape, params.resid_block, rng)
    logr = beta * market.logr.astype(float) + np.sqrt(var_h)[None, :] * eps + relative_drift
    last = member_close[member_close.index <= pd.Timestamp(as_of)].dropna()
    meta = {"model": "member", "beta_raw": beta_raw, "beta": beta, "n_overlap": int(len(both)),
            "resid_vol_ann": float(math.sqrt(lr_var * 252)), "resid_vol_today_ann": float(math.sqrt(s2[-1] * 252)),
            "relative_drift_daily": relative_drift, "params": params.__dict__.copy()}
    res = _finish(logr, np.sqrt(var_h), params, last.index[-1], float(last.iloc[-1]), meta)
    rel = np.expm1(np.cumsum(logr, axis=1)) - np.expm1(np.cumsum(market.logr.astype(float), axis=1))
    res.relative = SimResult(horizon=market.horizon, qs=QUANTILES, quantiles=_quantile_table(rel, QUANTILES), prob_up=(rel > 0).mean(axis=0),
                             mean=rel.mean(axis=0), sigma=np.sqrt(var_h), last_date=res.last_date, last_close=res.last_close,
                             meta={"model": "member_relative_to_index"})
    return res
