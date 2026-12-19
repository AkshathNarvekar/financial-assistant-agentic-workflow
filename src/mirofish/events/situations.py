"""Situations: what the market is walking into on one NSE session, and the closest past sessions like it.

A situation is one session on which events can react. Everything released after the previous close up to this
session's close lands in it, so a Fed decision and a CPI print on the same day are one situation, and events of the
previous three sessions are carried in at half weight. Calendar events (events.parquet) and the verified catalogue
(config/events.yaml: budgets, elections, shocks) are merged.

Ex-ante and ex-post are kept apart:
  * ``feature_weights`` (which releases are scheduled, tier-weighted) and the regime (read from prices up to the
    previous close) are known before the session. Similarity uses only these.
  * ``surprise_signs`` (above / below the forecast) are known only after. They are used to condition scenarios
    ("if CPI is hot"), never to find neighbours.

Point in time: a past situation is a candidate only if its outcome window had finished by the as-of date, and an
event is never its own neighbour. When nothing is close enough the search says so (``weak``) instead of forcing a match.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 21, 63)
LOOKBACK_SESSIONS = 3
LOOKBACK_FACTOR = 0.5
Z_DEADBAND = 0.25
REGIME_COLS = ("vol63", "ret21", "dist200")

# Influence of a release on the similarity score (a prior, to be tuned in the parameter sweep, Phase 4).
# Weights follow a measured effect on the Nifty's move on the reacting session (weekday-adjusted, docs/india_events.md): India Budget, elections and global shocks
# stood out; the Fed decision and US ISM manufacturing next; most other releases, including US CPI and jobs and the RBI decision, showed no measurable extra
# move, so they carry a modest weight as widely watched context. These are priors for similarity, not forecasts.
_WEIGHTS = {
    3.0: {"in_budget", "in_election", "shock_budget", "shock_election", "shock_global_shock"},
    2.5: {"fed_rate"},
    2.0: {"ism_mfg", "rbi_rate", "rbi_press", "in_gdp", "gdp", "fomc_statement", "shock_geopolitical", "shock_short_seller_report", "shock_earnings_shock",
          "jackson_hole", "pce", "core_pce"},
    1.5: {"nfp", "cpi", "core_cpi", "fomc_projections", "pmi_mfg", "ism_services"},
    0.5: {"jobless_initial", "jobless_continuing", "jobless_4w", "crude_inventories", "in_trade", "in_pmi_mfg", "in_pmi_services", "in_iip", "in_wpi"},
}
_WEIGHT_OF = {fam: w for w, fams in _WEIGHTS.items() for fam in fams}


def family_weight(family: str) -> float:
    if family in _WEIGHT_OF:
        return _WEIGHT_OF[family]
    if family.startswith("shock_"):
        return 1.0                      # regulatory, governance and other catalogue shocks showed no larger index move
    return 1.0


@dataclass(frozen=True)
class SimilarityParams:
    w_events: float = 0.7          # share of the distance from which releases are scheduled
    w_regime: float = 0.3          # share from the market regime (volatility, 21-day trend, distance from the 200-day average)
    k: int = 15
    tau: float = 0.25              # neighbour weight = exp(-distance / tau)
    max_distance: float = 0.8      # a best match farther than this is flagged weak
    min_neighbors: int = 5


# ---------------------------------------------------------------------------
# Building the table
# ---------------------------------------------------------------------------

def nse_holidays() -> pd.DatetimeIndex:
    """Known NSE holidays beyond the price archive (config/nse_holidays.csv); empty when the file is missing."""
    path = Path(__file__).resolve().parents[3] / "config" / "nse_holidays.csv"
    if not path.exists():
        return pd.DatetimeIndex([])
    df = pd.read_csv(path, comment="#")
    return pd.DatetimeIndex(pd.to_datetime(df["date"])).normalize()


def _calendar(sessions: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, pd.Timestamp]:
    """Real sessions, then business days after the last one minus the known NSE holidays."""
    last = sessions.max()
    extra = pd.bdate_range(last + pd.Timedelta(days=1), last + pd.Timedelta(days=500))
    extra = extra.difference(nse_holidays())
    return sessions.append(extra), last


def calendar_rows(events: pd.DataFrame) -> pd.DataFrame:
    """Three-star, non-holiday rows of events.parquet in the shape the grouping needs."""
    e = events[events["star3"].astype(bool) & (events["family"] != "holiday")]
    return pd.DataFrame({
        "date": pd.to_datetime(e["india_reaction_date"]).dt.normalize().to_numpy(), "family": e["family"].to_numpy(),
        "event_id": e["event_id"].to_numpy(), "forecast": e["forecast"].to_numpy(dtype=float),
        "previous": e["previous"].to_numpy(dtype=float), "z": e["surprise_z"].to_numpy(dtype=float),
        "direction": e["direction"].fillna("").astype(str).to_numpy(), "rate_move": e["rate_move"].to_numpy(dtype=float),
        "released": e["released"].astype(bool).to_numpy(), "origin": "calendar",
    })


def catalogue_rows(path: Path | None, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Verified catalogue events (budgets, elections, shocks, rate decisions) as rows on their first reacting session.
    Rate decisions are skipped: the calendar already carries them with actual numbers."""
    cols = ["date", "family", "event_id", "forecast", "previous", "z", "direction", "rate_move", "released", "origin"]
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=cols)
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out = []
    vals = sessions.to_numpy(dtype="datetime64[ns]")
    for ev in raw.get("events", []):
        et = str(ev.get("event_type", "OTHER")).upper()
        if et == "RATE_DECISION":
            continue
        d = pd.Timestamp(ev["event_date"])
        pos = int(np.searchsorted(vals, np.datetime64(d), side="left")) + (1 if ev.get("after_close") else 0)
        if pos >= len(sessions):
            continue
        out.append({"date": sessions[pos], "family": f"shock_{et.lower()}", "event_id": f"cat:{ev.get('id', d.date())}",
                    "forecast": math.nan, "previous": math.nan, "z": math.nan, "direction": str(ev.get("direction") or ""),
                    "rate_move": math.nan, "released": True, "origin": "catalogue"})
    return pd.DataFrame(out, columns=cols)


def _sign(z: float, direction: str) -> int | None:
    if direction in ("UP", "DOWN", "HOLD"):
        return {"UP": 1, "DOWN": -1, "HOLD": 0}[direction]
    if z is None or not math.isfinite(z):
        return None
    return 1 if z > Z_DEADBAND else -1 if z < -Z_DEADBAND else 0


def _regime_arrays(close: pd.Series) -> dict[str, np.ndarray]:
    c = close.astype(float)
    logret = np.log(c).diff()
    return {
        "vol63": (logret.rolling(63, min_periods=40).std() * math.sqrt(252)).to_numpy(),
        "ret21": (c / c.shift(21) - 1).to_numpy(),
        "ret252": (c / c.shift(252) - 1).to_numpy(),
        "dist200": (c / c.rolling(200, min_periods=150).mean() - 1).to_numpy(),
    }


def build_situations(events: pd.DataFrame, nifty: pd.Series, catalogue_path: Path | None = None) -> pd.DataFrame:
    """One row per reacting session. `nifty` is the Nifty close series (its dates are the NSE sessions)."""
    nifty = nifty.sort_index().astype(float)
    sessions = pd.DatetimeIndex(nifty.index)
    cal, last = _calendar(sessions)
    rows = pd.concat([calendar_rows(events), catalogue_rows(catalogue_path, sessions)], ignore_index=True)
    rows = rows[rows["date"] >= sessions[0]]
    regime = _regime_arrays(nifty)
    closes = nifty.to_numpy()
    cal_vals = cal.to_numpy(dtype="datetime64[ns]")

    by_day: dict[pd.Timestamp, dict[str, Any]] = {}
    for d, g in rows.groupby("date"):
        fams = sorted(set(g["family"]))
        signs: dict[str, list[int]] = {}
        for fam_, z, direction, released in zip(g["family"], g["z"], g["direction"], g["released"]):
            if released:
                s = _sign(z, direction)
                if s is not None:
                    signs.setdefault(fam_, []).append(s)
        rate = g[g["family"].isin(["fed_rate", "rbi_rate"])]
        by_day[pd.Timestamp(d)] = {
            "families": fams, "event_ids": list(g["event_id"]), "n_events": int(len(g)), "n_shock": int((g["origin"] == "catalogue").sum()),
            "rate_expected_bp": float(((rate["forecast"] - rate["previous"]) * 100).mean()) if len(rate) else math.nan,
            "rate_actual_bp": float((rate["rate_move"] * 100).mean()) if len(rate) and rate["rate_move"].notna().any() else math.nan,
            "surprise_signs": {f: int(np.sign(np.sum(v))) for f, v in signs.items()},
        }

    days = sorted(by_day)
    pos_of = {d: int(np.searchsorted(cal_vals, np.datetime64(d), side="left")) for d in days}
    out = []
    for d in days:
        info = by_day[d]
        own = {f: family_weight(f) for f in info["families"]}
        weights = dict(own)
        for j in range(1, LOOKBACK_SESSIONS + 1):                      # earlier sessions' releases still matter, at half weight
            p = pos_of[d] - j
            if p < 0:
                continue
            prev = by_day.get(pd.Timestamp(cal_vals[p]))
            if prev:
                for f in prev["families"]:
                    weights[f] = max(weights.get(f, 0.0), LOOKBACK_FACTOR * family_weight(f))
        idx = int(np.searchsorted(sessions.to_numpy(dtype="datetime64[ns]"), np.datetime64(d), side="left")) - 1   # last close before d
        stale = d > last
        if stale:
            idx = len(sessions) - 1
        row: dict[str, Any] = {
            "date": d, "n_events": info["n_events"], "n_families": len(info["families"]), "n_shock": info["n_shock"],
            "families": "|".join(info["families"]), "weight_sum": float(sum(own.values())),
            "feature_weights": json.dumps(weights, sort_keys=True), "event_ids": json.dumps(info["event_ids"]),
            "rate_expected_bp": info["rate_expected_bp"], "rate_actual_bp": info["rate_actual_bp"],
            "surprise_signs": json.dumps(info["surprise_signs"], sort_keys=True), "future": bool(stale),
            "regime_date": sessions[idx] if idx >= 0 else pd.NaT,
        }
        for key in ("vol63", "ret21", "ret252", "dist200"):
            row[key] = float(regime[key][idx]) if idx >= 0 else math.nan
        for h in HORIZONS:
            end = idx + h
            ok = (not stale) and idx >= 0 and end < len(closes)
            row[f"ret_{h}"] = float(closes[end] / closes[idx] - 1) if ok else math.nan
            row[f"end_{h}"] = sessions[end] if ok else pd.NaT
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Nearest past situations
# ---------------------------------------------------------------------------

@dataclass
class Neighbors:
    table: pd.DataFrame            # date, distance, similarity, weight, families, ret_<h>; best first
    weak: bool                     # nothing close enough, or too few: treat as "no similar situation"
    reason: str
    n_candidates: int
    effective_n: float             # (sum w)^2 / sum w^2 of the neighbour weights


class SituationIndex:
    def __init__(self, situations: pd.DataFrame):
        df = situations.sort_values("date").reset_index(drop=True)
        self.df = df
        self.families = sorted({f for s in df["feature_weights"] for f in json.loads(s)})
        col = {f: i for i, f in enumerate(self.families)}
        self.W = np.zeros((len(df), len(self.families)))
        for i, s in enumerate(df["feature_weights"]):
            for f, w in json.loads(s).items():
                self.W[i, col[f]] = w
        self._col = col
        self.R = df[list(REGIME_COLS)].to_numpy(dtype=float)
        self.dates = pd.to_datetime(df["date"]).to_numpy(dtype="datetime64[ns]")
        self.signs = [json.loads(s) for s in df["surprise_signs"]]

    def vector(self, weights: dict[str, float]) -> np.ndarray:
        v = np.zeros(len(self.families))
        for f, w in weights.items():
            if f in self._col:
                v[self._col[f]] = w
        return v

    def query(self, weights: dict[str, float], regime: dict[str, float] | None, as_of: date | pd.Timestamp, horizon: int,
              exclude: date | pd.Timestamp | None = None, surprise_signs: dict[str, int] | None = None,
              params: SimilarityParams = SimilarityParams()) -> Neighbors:
        """Closest past situations to a scheduled set of releases (`weights` by family) and a regime, as known at `as_of`.
        `exclude` removes one date (the situation itself in a replay); `surprise_signs` keeps only past situations whose
        released surprises had those signs ({"cpi": 1} means CPI above its forecast)."""
        as_of_ts = np.datetime64(pd.Timestamp(as_of).normalize())
        end = pd.to_datetime(self.df.get(f"end_{horizon}")).to_numpy(dtype="datetime64[ns]")
        ok = (end <= as_of_ts) & ~np.isnat(end)                                  # the outcome window had finished
        if exclude is not None:
            ok &= self.dates != np.datetime64(pd.Timestamp(exclude).normalize())
        if surprise_signs:
            ok &= np.array([all(s.get(f) == v for f, v in surprise_signs.items()) for s in self.signs])
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            return Neighbors(self.df.iloc[0:0], True, "no past situation with a finished outcome window", 0, 0.0)
        q = self.vector(weights)
        M = self.W[idx]
        num, den = np.minimum(M, q).sum(1), np.maximum(M, q).sum(1)
        d_ev = 1.0 - np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        d_rg = np.full(len(idx), np.nan)
        if regime is not None:
            qr = np.array([regime.get(c, math.nan) for c in REGIME_COLS], dtype=float)
            R = self.R[idx]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # a column with no finite value has no spread
                scale = np.nanstd(R, axis=0)
            scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, 1.0)
            diff = (R - qr) / scale
            miss = np.isnan(diff)
            cnt = (~miss).sum(1)
            msq = np.where(miss, 0.0, diff ** 2).sum(1)
            d_rg = np.where(cnt > 0, np.minimum(1.0, np.sqrt(msq / np.maximum(cnt, 1)) / 3.0), np.nan)
        have = ~np.isnan(d_rg)
        dist = np.where(have, params.w_events * d_ev + params.w_regime * np.where(have, d_rg, 0.0), d_ev)
        order = np.argsort(dist, kind="stable")[: params.k]
        sel = idx[order]
        w = np.exp(-dist[order] / params.tau)
        cols = ["date", "families", "weight_sum", "vol63"] + [f"ret_{h}" for h in HORIZONS]
        tab = self.df.iloc[sel][cols].copy()
        tab.insert(1, "distance", dist[order])
        tab.insert(2, "similarity", 1.0 - dist[order])
        tab.insert(3, "weight", w / w.sum())
        close = int((dist[order] <= params.max_distance).sum())
        weak = close < params.min_neighbors
        reason = "" if not weak else (f"only {close} past situation(s) within distance {params.max_distance}" if close else
                                       f"closest past situation is {dist[order][0]:.2f} away (limit {params.max_distance})")
        eff = float(w.sum() ** 2 / (w ** 2).sum())
        return Neighbors(tab.reset_index(drop=True), weak, reason, int(len(idx)), eff)

    def regime_of(self, i: int) -> dict[str, float]:
        return dict(zip(REGIME_COLS, self.R[i]))


def _wquantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    c = np.cumsum(w) - 0.5 * w
    return float(np.interp(q * w.sum(), c, v))


def describe_upcoming(situations: pd.DataFrame, as_of: date | pd.Timestamp, horizon: int = 5,
                      params: SimilarityParams = SimilarityParams()) -> pd.DataFrame:
    """For each situation after the last known session: which releases, how close the nearest past situations are, and the
    weighted spread of the Nifty's move over `horizon` sessions in those neighbours (descriptive, not a forecast)."""
    idx = SituationIndex(situations)
    rows = []
    for i in np.flatnonzero(idx.df["future"].to_numpy(dtype=bool)):
        r = idx.df.iloc[i]
        nb = idx.query(json.loads(r["feature_weights"]), idx.regime_of(int(i)), as_of, horizon, params=params)
        x = nb.table[f"ret_{horizon}"].to_numpy(dtype=float) if len(nb.table) else np.array([])
        w = nb.table["weight"].to_numpy() if len(nb.table) else np.array([])
        ok = ~np.isnan(x)
        stats = ([_wquantile(x[ok], w[ok], q) for q in (0.25, 0.5, 0.75)] if ok.sum() >= 3 else [math.nan] * 3)
        rows.append({"date": r["date"], "families": r["families"], "weight_sum": r["weight_sum"], "n_candidates": nb.n_candidates,
                     "best_distance": float(nb.table["distance"].iloc[0]) if len(nb.table) else math.nan, "weak": nb.weak,
                     "effective_n": round(nb.effective_n, 1), f"p25_{horizon}": stats[0], f"median_{horizon}": stats[1], f"p75_{horizon}": stats[2],
                     "reason": nb.reason})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Diagnostic: does similarity say anything?
# ---------------------------------------------------------------------------

def _welch(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return math.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    return float((a.mean() - b.mean()) / math.sqrt(va + vb)) if va + vb > 0 else math.nan


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def event_day_effect(situations: pd.DataFrame, nifty: pd.Series, min_n: int = 25) -> dict[str, Any]:
    """Is the size of the Nifty's one-day move bigger on reacting sessions than on others? By family and in total.
    Each |move| is divided by the trailing 63-day volatility (so calm and turbulent stretches compare fairly) and then by the average of its weekday
    (Mondays are naturally larger than Wednesdays), so a release that always falls on a Monday or Friday is not credited with the weekday effect."""
    daily = nifty.astype(float).pct_change()
    raw = daily.abs().dropna()
    vol = daily.rolling(63, min_periods=40).std().shift(1)
    norm = (daily.abs() / vol).replace([np.inf, -np.inf], np.nan).dropna()
    ret = norm / norm.groupby(norm.index.dayofweek).transform("mean")
    days = set(pd.to_datetime(situations["date"]))
    on = ret[ret.index.isin(days)]
    off = ret[~ret.index.isin(days)]
    out: dict[str, Any] = {"all": {"n_event_days": int(len(on)), "n_other_days": int(len(off)),
                                    "mean_abs_event_pct": round(float(raw[raw.index.isin(days)].mean() * 100), 3), "mean_abs_other_pct": round(float(raw[~raw.index.isin(days)].mean() * 100), 3),
                                    "weekday_adjusted": True,
                                    "ratio": round(float(on.mean() / off.mean()), 3), "welch_t": round(_welch(on.to_numpy(), off.to_numpy()), 2)},
                           "by_family": {}}
    for f in sorted({x for s in situations["families"] for x in s.split("|") if x}):
        d = pd.to_datetime(situations[situations["families"].str.contains(rf"(?:^|\|){f}(?:\||$)", regex=True)]["date"])
        sub = ret[ret.index.isin(set(d))]
        if len(sub) >= min_n:
            out["by_family"][f] = {"n": int(len(sub)), "ratio": round(float(sub.mean() / off.mean()), 2),
                                   "welch_t": round(_welch(sub.to_numpy(), off.to_numpy()), 1)}
    out["by_family"] = dict(sorted(out["by_family"].items(), key=lambda kv: -kv[1]["welch_t"]))
    return out


def walk_forward(situations: pd.DataFrame, horizon: int = 5, start: str = "2020-01-01", k: int = 15,
                 params: SimilarityParams = SimilarityParams()) -> dict[str, Any]:
    """For each past situation, use only situations whose outcome had finished before it to predict (a) the size and (b) the
    direction of the Nifty's move over `horizon` sessions. Compared with plain volatility and with always-up / momentum."""
    idx = SituationIndex(situations)
    df = idx.df
    col = f"ret_{horizon}"
    pred_abs, act_abs, base_mean, base_vol, pred_dir, act_dir, mom_dir, pred_ratio = [], [], [], [], [], [], [], []
    scale_of = lambda vol: vol * math.sqrt(horizon / 252) * math.sqrt(2 / math.pi)  # noqa: E731  expected |move| for that volatility
    for i in range(len(df)):
        row = df.iloc[i]
        if row["date"] < pd.Timestamp(start) or math.isnan(row[col]) or math.isnan(row["vol63"]):
            continue
        as_of = pd.Timestamp(row["regime_date"])                       # the last close before the session
        w = json.loads(row["feature_weights"])
        nb = idx.query(w, idx.regime_of(i), as_of, horizon, exclude=row["date"], params=SimilarityParams(**{**params.__dict__, "k": k}))
        if len(nb.table) < params.min_neighbors or nb.n_candidates < 30:
            continue
        r = nb.table[col].to_numpy(dtype=float)
        wt = nb.table["weight"].to_numpy()
        ok = ~np.isnan(r)
        if ok.sum() < params.min_neighbors:
            continue
        nv = nb.table["vol63"].to_numpy(dtype=float)[ok]
        r, wt = r[ok], wt[ok] / wt[ok].sum()
        past = idx.df[(pd.to_datetime(idx.df[f"end_{horizon}"]) <= as_of)][col].dropna().to_numpy()
        pred_abs.append(float(np.sum(wt * np.abs(r))))
        base_mean.append(float(np.abs(past).mean()))
        base_vol.append(float(scale_of(row["vol63"])))
        valid = np.isfinite(nv) & (nv > 0)               # how many times larger than its own volatility implied were the neighbours' moves
        ratio = float(np.sum(wt[valid] * np.abs(r[valid]) / scale_of(nv[valid])) / wt[valid].sum()) if valid.any() else 1.0
        pred_ratio.append(float(scale_of(row["vol63"])) * ratio)
        act_abs.append(abs(float(row[col])))
        pred_dir.append(float(np.sum(wt * r)) > 0)
        act_dir.append(float(row[col]) > 0)
        mom_dir.append((row["ret252"] > 0) if not math.isnan(row["ret252"]) else True)
    n = len(act_abs)
    if n == 0:
        return {"horizon": horizon, "n": 0}
    pa, aa, bm, bv, pr = map(np.array, (pred_abs, act_abs, base_mean, base_vol, pred_ratio))
    ad, pdx, md = map(np.array, (act_dir, pred_dir, mom_dir))
    rank = lambda x: pd.Series(x).rank().to_numpy()  # noqa: E731
    corr = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else math.nan  # noqa: E731
    hit = lambda p: (int((p == ad).sum()), n)  # noqa: E731
    out = {"horizon": horizon, "n": n, "first": str(start),
           "size": {"mae_neighbors_pct": round(float(np.abs(pa - aa).mean() * 100), 3),
                    "mae_unconditional_pct": round(float(np.abs(bm - aa).mean() * 100), 3),
                    "mae_vol_scaled_pct": round(float(np.abs(bv - aa).mean() * 100), 3),
                    "mae_vol_x_event_ratio_pct": round(float(np.abs(pr - aa).mean() * 100), 3),
                    "rank_corr_neighbors": round(corr(pa, aa), 3), "rank_corr_vol_scaled": round(corr(bv, aa), 3),
                    "rank_corr_vol_x_event_ratio": round(corr(pr, aa), 3)},
           "direction": {}}
    for name, p in (("neighbors", pdx), ("always_up", np.ones(n, dtype=bool)), ("momentum_12m", md)):
        k_, n_ = hit(p)
        lo, hi = _wilson(k_, n_)
        out["direction"][name] = {"hit_rate": round(k_ / n_, 3), "ci95": [round(lo, 3), round(hi, 3)]}
    out["caveat"] = ("Consecutive situations have overlapping outcome windows, so the effective sample is smaller than n "
                     "and the intervals are too narrow.")
    return out


def load_situations(path: Path | None = None, config: Any = None) -> pd.DataFrame:
    if path is None:
        root = Path(getattr(config, "root", None) or Path(__file__).resolve().parents[3])
        path = root / "data" / "events" / "situations.parquet"
    return pd.read_parquet(path)


def save_situations(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path
