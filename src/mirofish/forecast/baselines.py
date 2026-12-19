"""Stronger competitors for the index fan, scoring rules and the comparison loop (plan: docs/baselines_plan.md, written before the run).

Every competitor returns the quantiles of the h-day simple return on the grid QS19, using only data up to the as-of date.
Numpy only (no arch or scipy).
"""

from __future__ import annotations

import math
from dataclasses import replace
from statistics import NormalDist
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from mirofish.forecast import simulate as sm

QS19 = tuple(round(0.05 * i, 2) for i in range(1, 20))
I25, I75, I05, I95 = QS19.index(0.25), QS19.index(0.75), QS19.index(0.05), QS19.index(0.95)
HORIZONS = (1, 5, 21, 63)
_ND = NormalDist()
_trapz = getattr(np, "trapezoid", None) or np.trapz
_Z = np.array([_ND.inv_cdf(q) for q in QS19])


# ---------------------------------------------------------------------------
# quantile builders
# ---------------------------------------------------------------------------

def normal_quantiles(sigma_h: float, mean_h: float = 0.0) -> np.ndarray:
    """h-day simple-return quantiles of a normal log return with total standard deviation `sigma_h` (log scale)."""
    return np.expm1(mean_h + sigma_h * _Z)


def _t_quantile(p: float, nu: float) -> float:
    """Student-t quantile by bisection on the cdf (numpy only); used with unit-variance scaling."""
    def cdf(x: float) -> float:
        # regularised incomplete beta via numerical integration of the density (nu >= 4.5, smooth); trapezoid on a fine grid
        xs = np.linspace(-60.0, x, 6001)
        c = math.gamma((nu + 1) / 2) / (math.sqrt(nu * math.pi) * math.gamma(nu / 2))
        return float(_trapz(c * (1 + xs ** 2 / nu) ** (-(nu + 1) / 2), xs))

    lo, hi = -60.0, 60.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_T_CACHE: dict[float, np.ndarray] = {}


def t_unit_quantiles(nu: float) -> np.ndarray:
    """QS19 quantiles of a Student-t with `nu` degrees of freedom scaled to unit variance (cached per rounded nu)."""
    key = round(float(nu) * 2) / 2
    if key not in _T_CACHE:
        scale = math.sqrt((key - 2.0) / key)
        _T_CACHE[key] = np.array([_t_quantile(q, key) for q in QS19]) * scale
    return _T_CACHE[key]


# ---------------------------------------------------------------------------
# volatility models
# ---------------------------------------------------------------------------

def ewma_normal(r: np.ndarray, h: int, lam: float = 0.94) -> np.ndarray:
    s2 = float(np.mean(r[:30] ** 2)) if len(r) >= 30 else float(np.var(r))
    for x in r:
        s2 = lam * s2 + (1 - lam) * x * x
    return normal_quantiles(math.sqrt(h * s2))


class GarchFit:
    """Variance-targeted GARCH(1,1) by grid-searched Gaussian quasi-likelihood. Refit by the caller when stale."""

    ALPHAS = np.arange(0.02, 0.2001, 0.02)
    BETAS = np.arange(0.70, 0.9801, 0.02)

    def __init__(self, r: np.ndarray):
        r = np.asarray(r, dtype=float)[-1500:]
        v = float(np.mean(r ** 2))
        a, b = np.meshgrid(self.ALPHAS, self.BETAS)
        a, b = a.ravel(), b.ravel()
        keep = a + b < 0.999
        a, b = a[keep], b[keep]
        omega = (1 - a - b) * v
        s2 = np.full(a.shape, v)
        ll = np.zeros(a.shape)
        for x in r:
            ll += -0.5 * (np.log(s2) + x * x / s2)
            s2 = omega + a * x * x + b * s2
        k = int(np.argmax(ll))
        self.alpha, self.beta, self.var = float(a[k]), float(b[k]), v
        # standardised residuals for the tail shape
        s2 = v
        z = np.empty(len(r))
        for i, x in enumerate(r):
            z[i] = x / math.sqrt(s2)
            s2 = (1 - self.alpha - self.beta) * v + self.alpha * x * x + self.beta * s2
        ex = float(np.mean(z ** 4) / max(np.mean(z ** 2) ** 2, 1e-12) - 3.0)
        self.nu = float(min(30.0, max(4.5, 4.0 + 6.0 / ex))) if ex > 0.1 else 30.0

    def next_variance(self, r: np.ndarray) -> float:
        r = np.asarray(r, dtype=float)[-1500:]
        s2 = self.var
        for x in r:
            s2 = (1 - self.alpha - self.beta) * self.var + self.alpha * x * x + self.beta * s2
        return s2

    def quantiles(self, r: np.ndarray, h: int) -> np.ndarray:
        s2_next = self.next_variance(r)
        p = self.alpha + self.beta
        k = np.arange(h)
        total = float(np.sum(self.var + (s2_next - self.var) * p ** k))
        sigma = math.sqrt(max(total, 1e-12))
        if h <= 5:
            return np.expm1(sigma * t_unit_quantiles(self.nu))
        return normal_quantiles(sigma)


def har_normal(r: np.ndarray, h: int, window: int = 1500) -> np.ndarray:
    r2 = np.asarray(r, dtype=float) ** 2
    r2 = r2[-(window + h + 25):]
    n = len(r2)
    cs = np.concatenate([[0.0], np.cumsum(r2)])

    def mean_last(t: int, k: int) -> float:  # mean of r2[t-k+1 .. t]
        return (cs[t + 1] - cs[t + 1 - k]) / k

    ts = np.arange(22, n - h)
    X = np.array([[1.0, r2[t], mean_last(t, 5), mean_last(t, 22)] for t in ts])
    y = np.array([(cs[t + 1 + h] - cs[t + 1]) / h for t in ts])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    t0 = n - 1
    pred = float(np.array([1.0, r2[t0], mean_last(t0, 5), mean_last(t0, 22)]) @ beta)
    floor = 0.25 * float(np.mean(r2[-63:]))
    return normal_quantiles(math.sqrt(h * max(pred, floor)))


def india_vix_normal(vix_level: float, h: int) -> np.ndarray:
    """Raw market-implied volatility: annualised percent level to an h-day normal (log) distribution, zero mean."""
    return normal_quantiles(vix_level / 100.0 * math.sqrt(h / 252.0))


def normal63(r: np.ndarray, h: int, drift_window: int | None = None) -> np.ndarray:
    mean_h = float(np.mean(r[-drift_window:])) * h if drift_window else 0.0
    return normal_quantiles(float(np.std(r[-63:])) * math.sqrt(h), mean_h)


def history1000(close_tail: np.ndarray, h: int) -> np.ndarray | None:
    if len(close_tail) <= h + 50:
        return None
    return np.quantile(close_tail[h:] / close_tail[:-h] - 1.0, QS19)


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def pinball19(qvals: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-observation mean quantile loss on QS19: qvals (n, 19), y (n,). Twice this approximates CRPS."""
    diff = y[:, None] - qvals
    q = np.array(QS19)[None, :]
    return np.maximum(q * diff, (q - 1.0) * diff).mean(axis=1)


def dm_test(loss_base: np.ndarray, loss_fan: np.ndarray, h: int, step: int = 5) -> tuple[float, float]:
    """Diebold-Mariano on d = base - fan (positive: fan better). Newey-West (Bartlett) lag ceil(h/step)-1. Returns (statistic, one-sided p
    for 'fan better')."""
    d = np.asarray(loss_base, dtype=float) - np.asarray(loss_fan, dtype=float)
    n = len(d)
    if n < 10:
        return math.nan, math.nan
    dm = d - d.mean()
    lag = max(0, math.ceil(h / step) - 1)
    var = float(np.sum(dm * dm) / n)
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        var += 2.0 * w * float(np.sum(dm[k:] * dm[:-k]) / n)
    if var <= 0:
        return math.nan, math.nan
    stat = float(d.mean() / math.sqrt(var / n))
    return stat, float(1.0 - _ND.cdf(stat))


def _metrics(q: np.ndarray, y: np.ndarray) -> dict[str, float]:
    loss = pinball19(q, y)
    return {"n": int(len(y)), "pinball19": round(float(loss.mean() * 100), 4), "crps_approx": round(float(2 * loss.mean() * 100), 4),
            "coverage_50": round(float(np.mean((y >= q[:, I25]) & (y <= q[:, I75]))), 3),
            "coverage_90": round(float(np.mean((y >= q[:, I05]) & (y <= q[:, I95]))), 3)}


# ---------------------------------------------------------------------------
# walk-forward comparison
# ---------------------------------------------------------------------------

COMPETITORS = ("ewma_normal", "garch", "har", "india_vix", "normal63", "drift_rw", "history1000")


def compare(close: pd.Series, as_ofs: Iterable, vix: pd.Series | None, horizons: tuple[int, ...] = HORIZONS, params: sm.SimParams = sm.SimParams(),
            event_fn: Callable[[pd.Timestamp, int], tuple[dict[int, float], float]] | None = None,
            shift_fn: Callable[[pd.Timestamp], float] | None = None, refit_every: int = 20, step: int = 5,
            progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Records, per date and horizon, the fan and every competitor; keeps only dates where all of them exist. Returns the records."""
    c = close.astype(float).sort_index()
    dates = c.index
    hmax = max(horizons)
    full = replace(params, keep_paths=params.n_paths)
    rec: dict[str, dict[int, dict[str, list]]] = {}
    when: dict[int, list] = {h: [] for h in horizons}
    garch: GarchFit | None = None
    since_fit = 10 ** 9
    as_ofs = [pd.Timestamp(a) for a in as_ofs]
    for i, as_of in enumerate(as_ofs):
        if progress:
            progress(i, len(as_ofs))
        pos = int(dates.searchsorted(as_of, side="right")) - 1
        if pos < params.min_history + 200:
            continue
        past = c.iloc[: pos + 1]
        r = np.log(past).diff().dropna().to_numpy()
        if vix is not None:
            v = vix[vix.index <= as_of]
            if v.empty or (as_of - v.index[-1]).days > 5:
                continue
            vlevel = float(v.iloc[-1])
        else:
            continue
        try:
            mult, dflt = event_fn(as_of, hmax) if event_fn else (None, 1.0)
            shift = float(shift_fn(as_of)) if shift_fn else 0.0
            fan = sm.simulate_index(past, as_of, hmax, full, mult, dflt, shift)
        except sm.InsufficientHistory:
            continue
        if garch is None or since_fit >= refit_every:
            garch, since_fit = GarchFit(r), 0
        since_fit += 1
        hist_tail = past.iloc[-1001:].to_numpy()
        for h in horizons:
            if pos + h >= len(c):
                continue
            y = float(c.iloc[pos + h] / c.iloc[pos] - 1.0)
            hq = history1000(hist_tail, h)
            if hq is None:
                continue
            row = {"fan": np.quantile(fan.sample_paths[:, h - 1], QS19), "ewma_normal": ewma_normal(r, h), "garch": garch.quantiles(r, h),
                   "har": har_normal(r, h), "india_vix": india_vix_normal(vlevel, h), "normal63": normal63(r, h),
                   "drift_rw": normal63(r, h, 1000), "history1000": hq}
            for name, q in row.items():
                d = rec.setdefault(name, {}).setdefault(h, {"q": [], "y": []})
                d["q"].append(q), d["y"].append(y)
            when[h].append(as_of)
    return {"records": rec, "dates": when, "horizons": horizons, "step": step}


def summarise(res: dict[str, Any], split: str = "2023-01-01") -> dict[str, Any]:
    """Per period (all, before split, from split) and horizon: metrics per method and the fan's skill and DM test against each competitor."""
    rec, when, step = res["records"], res["dates"], res["step"]
    out: dict[str, Any] = {}
    cut = pd.Timestamp(split)
    for label, sel in (("all", lambda d: True), (f"before_{split[:4]}", lambda d: d < cut), (f"{split[:4]}_onward", lambda d: d >= cut)):
        per: dict[str, Any] = {}
        for h in res["horizons"]:
            mask = np.array([sel(d) for d in when[h]], dtype=bool)
            if mask.sum() < 10 or "fan" not in rec or h not in rec["fan"]:
                continue
            y = np.array(rec["fan"][h]["y"])[mask]
            block: dict[str, Any] = {"methods": {}, "fan_vs": {}}
            loss: dict[str, np.ndarray] = {}
            for name in rec:
                q = np.array(rec[name][h]["q"])[mask]
                block["methods"][name] = _metrics(q, y)
                loss[name] = pinball19(q, y)
            for name in COMPETITORS:
                if name in loss:
                    stat, p = dm_test(loss[name], loss["fan"], h, step)
                    block["fan_vs"][name] = {"skill": round(1.0 - float(loss["fan"].mean() / loss[name].mean()), 4),
                                             "dm_stat": None if math.isnan(stat) else round(stat, 3), "dm_p_fan_better": None if math.isnan(p) else round(p, 4)}
            per[str(h)] = block
        out[label] = per
    # the pre-registered rule: skill > 0 and p < 0.05 in both periods
    verdict: dict[str, Any] = {}
    keys = [k for k in out if k != "all"]
    for h in res["horizons"]:
        verdict[str(h)] = {}
        for name in COMPETITORS:
            ok = True
            for k in keys:
                v = out.get(k, {}).get(str(h), {}).get("fan_vs", {}).get(name)
                if not v or v["dm_p_fan_better"] is None or not (v["skill"] > 0 and v["dm_p_fan_better"] < 0.05):
                    ok = False
            verdict[str(h)][name] = "beats" if ok else "does not beat"
    out["verdict_rule_fan_beats_in_both_periods"] = verdict
    return out
