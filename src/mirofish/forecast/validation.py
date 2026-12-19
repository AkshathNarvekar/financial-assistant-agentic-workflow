"""Phase 3 validation: criteria in docs/validation_plan.md, fixed before the results were computed.

A. calibrate_members: are stock and sector fans calibrated, walk-forward?
B. event_effect: after specific events, do stocks move differently from the Nifty in a way earlier similar events predicted?
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from mirofish.events import situations as sit
from mirofish.forecast import calibration as cal, panel as fpanel, simulate as sm

HORIZONS = (1, 5, 21, 63)
PRIMARY_HORIZON = 21
SPLIT = pd.Timestamp("2023-01-01")

CRITERIA = {
    "calibration": {"coverage_50": (0.43, 0.57), "coverage_90": (0.83, 0.97), "skill_min": 0.0},
    "event_effect": {"horizon": PRIMARY_HORIZON, "min_t": 2.0, "periods": ("2019-2022", "2023-now"), "spread_positive": True},
}


# ---------------------------------------------------------------------------
# A. calibration of stock and sector fans
# ---------------------------------------------------------------------------

def _group_stats(rows: list[tuple[np.ndarray, float, float, dict[str, float]]], qs=sm.QUANTILES) -> dict[str, Any]:
    q = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    pit = np.array([r[2] for r in rows])
    out = {"n": int(len(y)), "coverage_50": round(float(np.mean((y >= q[:, 1]) & (y <= q[:, 3]))), 3),
           "coverage_90": round(float(np.mean((y >= q[:, 0]) & (y <= q[:, 4]))), 3),
           "below_p05": round(float(np.mean(y < q[:, 0])), 3), "above_p95": round(float(np.mean(y > q[:, 4])), 3),
           "pit_ks": round(cal.ks_uniform(pit), 3)}
    loss = cal.pinball(qs, q, y)
    out["pinball"] = round(float(loss.mean() * 100), 4)
    for b in ("normal", "history"):
        bq = np.array([r[3][b] for r in rows if b in r[3]]) if all(b in r[3] for r in rows) else None
        if bq is not None:
            out[f"skill_vs_{b}"] = round(1.0 - float(loss.mean() / cal.pinball(qs, bq, y).mean()), 4)
    return out


def passes_calibration(stats: dict[str, Any]) -> dict[str, Any]:
    c = CRITERIA["calibration"]
    ok50 = c["coverage_50"][0] <= stats["coverage_50"] <= c["coverage_50"][1]
    ok90 = c["coverage_90"][0] <= stats["coverage_90"] <= c["coverage_90"][1]
    skills = [stats.get(k) for k in ("skill_vs_normal", "skill_vs_history") if stats.get(k) is not None]
    oks = all(s >= c["skill_min"] for s in skills)
    return {"coverage_50_ok": bool(ok50), "coverage_90_ok": bool(ok90), "skill_ok": bool(oks), "pass": bool(ok50 and ok90 and oks)}


def calibrate_members(panel: Any, nifty: pd.Series, as_ofs: Iterable, symbols: list[str], sectors: list[str], horizons=HORIZONS,
                      params: sm.SimParams = sm.SimParams(n_paths=400), events_fn: Callable | None = None,
                      group_of: dict[str, str] | None = None) -> dict[str, Any]:
    """Walk-forward calibration of stock fans (`symbols`) and sector basket fans (`sectors`).
    `events_fn(as_of, horizon)` -> ({offset: multiplier}, ordinary multiplier) as in calibrate_index (None: no event widening).
    Realized outcomes of windows that contain a data break (a 40% one-day move) are left out."""
    bench = fpanel.index_close(panel)
    hmax = max(horizons)
    full = replace(params, keep_paths=params.n_paths)
    series = {("stock", s): fpanel.stock_close(panel, s) for s in symbols}
    for sec in sectors:
        try:
            series[("sector", sec)] = fpanel.sector_close(panel, sec)
        except ValueError:
            continue
    rec: dict[tuple, list] = {}
    dates = bench.index
    n_dates = 0
    for as_of in as_ofs:
        as_of = pd.Timestamp(as_of)
        pos_b = int(dates.searchsorted(as_of, side="right")) - 1
        if pos_b < params.min_history + 200 or pos_b + 1 >= len(dates):
            continue
        mult, dflt = events_fn(as_of, hmax) if events_fn else (None, 1.0)
        market = sm.simulate_index(bench, as_of, hmax, full, mult, dflt)
        n_dates += 1
        for (kind, key), s in series.items():
            past = s[s.index <= as_of]
            if len(past) < 400 or (as_of - past.index[-1]).days > 7:
                continue
            try:
                fan = sm.simulate_member(market, s, bench, as_of, full, key=f"{kind}:{key}")
            except sm.InsufficientHistory:
                continue
            lr = np.log(past).diff().dropna().to_numpy()
            vol63 = float(np.std(lr[-63:]))
            hist = past.iloc[-1001:].to_numpy()
            pos_s = int(s.index.searchsorted(as_of, side="right")) - 1
            for h in horizons:
                if pos_s + h >= len(s):
                    continue
                window = s.iloc[pos_s: pos_s + h + 1].to_numpy()
                if np.any(np.abs(window[1:] / window[:-1] - 1.0) > fpanel.JUMP):
                    continue
                y = float(window[-1] / window[0] - 1.0)
                pit = float(np.mean(fan.sample_paths[:, h - 1] <= y))
                base = {"normal": cal._normal_q(vol63, h, sm.QUANTILES)}
                if len(hist) > h + 50:
                    base["history"] = np.quantile(hist[h:] / hist[:-h] - 1.0, sm.QUANTILES)
                rec.setdefault((kind, key, h), []).append((fan.quantiles[h - 1], y, pit, base))
    out: dict[str, Any] = {"n_dates": n_dates, "by_horizon": {}, "by_group": {}}
    for h in horizons:
        for kind in ("stock", "sector"):
            rows = [r for (k, key, hh), lst in rec.items() if k == kind and hh == h for r in lst]
            if len(rows) >= 30:
                st = _group_stats(rows)
                out["by_horizon"].setdefault(str(h), {})[kind] = {**st, **passes_calibration(st)}
    if group_of:
        h = PRIMARY_HORIZON
        groups: dict[str, list] = {}
        for (kind, key, hh), lst in rec.items():
            if kind == "stock" and hh == h:
                groups.setdefault(group_of.get(key, "Unclassified"), []).extend(lst)
        for g, rows in sorted(groups.items()):
            if len(rows) >= 30:
                st = _group_stats(rows)
                out["by_group"][g] = {**st, **passes_calibration(st)}
    return out


# ---------------------------------------------------------------------------
# B. event-specific effects relative to the Nifty
# ---------------------------------------------------------------------------

def relative_returns(panel: Any, situations: pd.DataFrame, horizons=HORIZONS) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """For each situation and stock: the stock's return minus the Nifty's from the close before the session over h sessions,
    NaN where a price is missing or the window holds a data break. Returns ({h: (n_situations, n_stocks)}, panel row of the base close)."""
    pos_of = {pd.Timestamp(d): i for i, d in enumerate(panel.dates)}
    n_sit, n_stk = len(situations), panel.close.shape[1]
    p0 = np.array([pos_of.get(pd.Timestamp(d), -1) for d in situations["regime_date"]])
    out = {h: np.full((n_sit, n_stk), np.nan, dtype=np.float32) for h in horizons}
    close, bench, jc = panel.close, panel.bench, panel.jump_cum
    T = close.shape[0]
    future = situations["future"].to_numpy(dtype=bool)
    for i in range(n_sit):
        if p0[i] < 0 or future[i]:
            continue
        for h in horizons:
            p1 = p0[i] + h
            if p1 >= T:
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                s = close[p1] / close[p0[i]] - 1.0
            b = bench[p1] / bench[p0[i]] - 1.0
            rel = s - b
            bad = (jc[p1] - jc[p0[i]]) > 0
            rel[bad | ~np.isfinite(rel)] = np.nan
            out[h][i] = rel
    return out, p0


def momentum_scores(panel: Any, p0: np.ndarray) -> np.ndarray:
    """12-month minus 1-month return at each base close (what was known before the session)."""
    n = len(p0)
    out = np.full((n, panel.close.shape[1]), np.nan, dtype=np.float32)
    for i, p in enumerate(p0):
        if p >= 252:
            with np.errstate(invalid="ignore", divide="ignore"):
                out[i] = panel.close[p - 21] / panel.close[p - 252] - 1.0
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    """Ranks with ties given their average rank (so a constant vector has no spread and no correlation)."""
    return pd.Series(x).rank(method="average").to_numpy()


def spearman(a: np.ndarray, b: np.ndarray, min_n: int = 200) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < min_n:
        return math.nan
    ra, rb = _rank(a[ok]), _rank(b[ok])
    sa, sb = ra.std(), rb.std()
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb)) if sa > 0 and sb > 0 else math.nan


def decile_spread(pred: np.ndarray, y: np.ndarray, min_n: int = 200) -> float:
    ok = np.isfinite(pred) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    p, v = pred[ok], y[ok]
    lo, hi = np.quantile(p, [0.1, 0.9])
    top, bot = v[p >= hi], v[p <= lo]
    return float(top.mean() - bot.mean()) if len(top) and len(bot) else math.nan


def event_effect_frame(idx: sit.SituationIndex, rr: np.ndarray, h: int, mom: np.ndarray, params: sit.SimilarityParams = sit.SimilarityParams(),
                       min_stocks: int = 200) -> pd.DataFrame:
    """One row per situation with the cross-sectional IC of (a) the event-conditioned forecast, (b) the stock's average relative return over all
    earlier situations, (c) momentum, and the decile spreads. Only information finished before the situation is used."""
    df = idx.df
    n = len(df)
    end = pd.to_datetime(df[f"end_{h}"]).to_numpy(dtype="datetime64[ns]")
    end = np.where(np.isnat(end), np.datetime64("2200-01-01"), end)               # unfinished windows sort last, never eligible
    date_pos = {pd.Timestamp(d): i for i, d in enumerate(df["date"])}
    clean = np.nan_to_num(rr, nan=0.0)
    finite = np.isfinite(rr).astype(np.float32)
    csum = np.vstack([np.zeros((1, rr.shape[1])), np.cumsum(clean, axis=0)])
    ccnt = np.vstack([np.zeros((1, rr.shape[1])), np.cumsum(finite, axis=0)])
    rows = []
    for i in range(n):
        row = df.iloc[i]
        y = rr[i]
        if not np.isfinite(y).any() or row["future"] or pd.isna(row["regime_date"]):
            continue
        as_of = pd.Timestamp(row["regime_date"])
        nb = idx.query(json.loads(row["feature_weights"]), idx.regime_of(i), as_of, h, exclude=row["date"], params=params)
        if len(nb.table) < params.min_neighbors:
            continue
        pos = np.array([date_pos[pd.Timestamp(d)] for d in nb.table["date"]])
        w = nb.table["weight"].to_numpy(dtype=np.float32)
        block = rr[pos]
        fin = np.isfinite(block)
        den = (w[:, None] * fin).sum(0)
        num = (w[:, None] * np.where(fin, block, 0.0)).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            p_event = np.where(den >= 0.5 * w.sum(), num / den, np.nan)
        m = int(np.searchsorted(end, np.datetime64(as_of), side="right"))          # earlier situations whose window had finished
        with np.errstate(invalid="ignore", divide="ignore"):
            p_base = np.where(ccnt[m] >= 20, csum[m] / ccnt[m], np.nan)
        rows.append({"i": i, "date": row["date"], "families": row["families"], "weight_sum": row["weight_sum"],
                     "ic_event": spearman(p_event, y, min_stocks), "ic_base": spearman(p_base, y, min_stocks),
                     "ic_mom": spearman(mom[i], y, min_stocks),
                     "spread_event": decile_spread(p_event, y, min_stocks), "spread_base": decile_spread(p_base, y, min_stocks),
                     "n_candidates": nb.n_candidates, "weak": nb.weak})
    out = pd.DataFrame(rows)
    if len(out):
        out["d_ic"] = out["ic_event"] - out["ic_base"]
        out["d_spread"] = out["spread_event"] - out["spread_base"]
    return out


def thin(dates: pd.Series, sessions: pd.DatetimeIndex, gap: int) -> np.ndarray:
    """Boolean mask keeping situations at least `gap` sessions apart (first come first kept)."""
    pos = sessions.searchsorted(pd.to_datetime(dates))
    keep = np.zeros(len(pos), dtype=bool)
    last = -10 ** 9
    for k, p in enumerate(pos):
        if p - last >= gap:
            keep[k], last = True, p
    return keep


def _t(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) < 5 or x.std(ddof=1) == 0:
        return math.nan, math.nan
    t = float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))
    return t, float(math.erfc(abs(t) / math.sqrt(2)))            # two-sided normal approximation


def summarize_effect(fr: pd.DataFrame, sessions: pd.DatetimeIndex, h: int) -> dict[str, Any]:
    """Mean IC and spread differences, naive and on non-overlapping situations, in both halves and overall."""
    out: dict[str, Any] = {"horizon": h, "periods": {}}
    for name, mask in (("2019-2022", fr["date"] < SPLIT), ("2023-now", fr["date"] >= SPLIT), ("all", np.ones(len(fr), dtype=bool))):
        sub = fr[mask].reset_index(drop=True)
        if not len(sub):
            continue
        keep = thin(sub["date"], sessions, h)
        no = sub[keep]
        t_all, _ = _t(sub["d_ic"].to_numpy())
        t_no, p_no = _t(no["d_ic"].to_numpy())
        out["periods"][name] = {
            "situations": int(len(sub)), "non_overlapping": int(len(no)),
            "ic_event": round(float(sub["ic_event"].mean()), 4), "ic_base": round(float(sub["ic_base"].mean()), 4), "ic_momentum": round(float(sub["ic_mom"].mean()), 4),
            "d_ic_mean": round(float(sub["d_ic"].mean()), 4), "d_ic_t_naive": round(t_all, 2), "d_ic_t_non_overlapping": round(t_no, 2), "p_non_overlapping": round(p_no, 4),
            "d_spread_mean_pct": round(float(sub["d_spread"].mean() * 100), 3), "spread_event_pct": round(float(sub["spread_event"].mean() * 100), 3),
        }
    return out


def verdict(summary_primary: dict[str, Any]) -> dict[str, Any]:
    c = CRITERIA["event_effect"]
    res = {}
    for name in c["periods"]:
        p = summary_primary["periods"].get(name)
        res[name] = bool(p and p["d_ic_mean"] > 0 and p["d_ic_t_non_overlapping"] >= c["min_t"] and (p["d_spread_mean_pct"] > 0 or not c["spread_positive"]))
    supported = all(res.values())
    return {"per_period": res, "supported": supported,
            "text": ("Event-specific skill supported in both periods." if supported else
                     "No evidence of event-specific skill: the pre-registered rule is not met in every period.")}


def family_effects(fr: pd.DataFrame, sessions: pd.DatetimeIndex, h: int, min_n: int = 15) -> dict[str, Any]:
    """The IC difference per event family, with Holm-adjusted significance across the families tested."""
    fams = sorted({f for s in fr["families"] for f in s.split("|") if f})
    rows = []
    for f in fams:
        sub = fr[fr["families"].str.contains(rf"(?:^|\|){f}(?:\||$)", regex=True)].reset_index(drop=True)
        no = sub[thin(sub["date"], sessions, h)]
        if len(no) < min_n:
            continue
        t, p = _t(no["d_ic"].to_numpy())
        rows.append({"family": f, "non_overlapping": int(len(no)), "d_ic_mean": round(float(no["d_ic"].mean()), 4), "t": round(t, 2), "p": p})
    rows.sort(key=lambda r: r["p"])
    m = len(rows)
    running = 0.0
    for k, r in enumerate(rows):
        running = max(running, min(1.0, r["p"] * (m - k)))        # Holm step-down
        r["p_holm"] = round(running, 4)
        r["p"] = round(r["p"], 4)
    return {"tested": m, "significant_uncorrected": int(sum(r["p"] < 0.05 for r in rows)), "significant_holm": int(sum(r["p_holm"] < 0.05 for r in rows)),
            "top": rows[:10]}
