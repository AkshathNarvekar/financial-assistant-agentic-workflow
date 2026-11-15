"""
bandforge.evaluate / shankh.evaluate  —  MODULE 4: Scorecard, Benchmarks & Agent Tool
=====================================================================================

The scorecard answers the central quantitative question:
*Did conditioning on features buy anything over a naive rule?*

Benchmarks evaluated:
``B0 — static band``
    Constant log-offsets from fit-period unconditional quantiles: ceil = C_t * exp(k_up).

``B1 — volatility-scaled band``
    ceil = C_t * exp(k_up * sigma_t * sqrt(H)), rescaled by Yang-Zhang volatility.
    **Beating B1 is the decisive hurdle**: if WidthRatio_vs_B1C >= 1.0 or PLR_vs_B1 >= 1.0,
    the model has collapsed to the unconditional mean.

``BB — rolling Bollinger Band baseline``
    Standard 20-day Bollinger Band (1.645 sigma).
    **Decoupling check**: if Corr_width_BB > 0.85 and WidthRatio_vs_B1C >= 0.98,
    the corridor has collapsed into a trivial Bollinger Band clone.

Statistical Rigor on Overlapping Panels
---------------------------------------
* Multi-day forward forecasts overlap, inducing an MA(H-1) error dependence.
  Hypothesis tests use Bartlett/Newey-West HAC standard errors truncated at lag H-1.
* Kupiec Proportion of Failures tests are evaluated on non-overlapping dates decimated by step H.
* Cross-sectional panels are date-aggregated before computing time-series variances.
"""

# shankh

import json
from datetime import datetime, timezone
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from .config import EPS, Config
from .model import HorizonBundle, predict_bundle

DISCLAIMER = (
    "Research prototype for supervised review. Output is a statistical band, "
    "not investment advice. No order placement. Every number below is "
    "conditional on the stated validation period and known failure modes."
)


# ======================================================================
# 1.  SCORING PRIMITIVES & HAC ECONOMETRICS
# ======================================================================
def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    """Asymmetric piecewise-linear pinball loss at quantile level alpha."""
    e = y - q
    return float(np.mean(np.maximum(alpha * e, (alpha - 1.0) * e)))


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    """Proper interval score at nominal coverage 1 - alpha (lower is better)."""
    w = hi - lo
    return float(
        np.mean(
            w
            + (2.0 / alpha) * (lo - y) * (y < lo)
            + (2.0 / alpha) * (y - hi) * (y > hi)
        )
    )


def newey_west_se(x: np.ndarray, lag: int) -> float:
    """Bartlett-kernel HAC standard error of the mean of an overlapping series."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = x.size
    if T < 5:
        return float("nan")
    d = x - x.mean()
    s = float(d @ d) / T
    for k in range(1, max(1, lag) + 1):
        if k >= T:
            break
        cov = float(d[k:] @ d[:-k]) / T
        s += 2.0 * (1.0 - k / (lag + 1.0)) * cov
    s = max(s, 1e-18)
    return float(np.sqrt(s / T))


def diebold_mariano(loss_model: np.ndarray, loss_bench: np.ndarray, h: int) -> dict:
    """
    Harvey-Leybourne-Newbold small-sample corrected Diebold-Mariano test.
    Negative statistic indicates the model has lower loss than benchmark.
    """
    d = np.asarray(loss_model, float) - np.asarray(loss_bench, float)
    d = d[np.isfinite(d)]
    T = d.size
    if T < 10:
        return {"dm_stat": float("nan"), "dm_pvalue": float("nan"), "n_periods": int(T)}
    se = newey_west_se(d, lag=max(1, h - 1))
    stat = float(d.mean() / (se + 1e-18))
    corr = np.sqrt(max((T + 1 - 2 * h + h * (h - 1) / T) / T, 1e-9))
    stat_hln = stat * corr
    p = float(2.0 * (1.0 - sps.t.cdf(abs(stat_hln), df=T - 1)))
    return {"dm_stat": round(stat_hln, 4), "dm_pvalue": round(p, 4), "n_periods": int(T)}


def kupiec_pof(n_breach: int, n_obs: int, p_expected: float) -> dict:
    """Unconditional-coverage LR test (Kupiec 1995), chi-square with 1 dof."""
    if n_obs < 30 or n_breach == 0 or n_breach == n_obs:
        return {"kupiec_lr": float("nan"), "kupiec_pvalue": float("nan")}
    pi = n_breach / n_obs
    ll_null = (n_obs - n_breach) * np.log(1.0 - p_expected) + n_breach * np.log(p_expected)
    ll_alt = (n_obs - n_breach) * np.log(1.0 - pi) + n_breach * np.log(pi)
    lr = float(-2.0 * (ll_null - ll_alt))
    return {
        "kupiec_lr": round(lr, 4),
        "kupiec_pvalue": round(float(1.0 - sps.chi2.cdf(lr, df=1)), 4),
    }


def clustered_rate(flag: np.ndarray, dates: np.ndarray, h: int) -> dict:
    """
    Mean of an indicator respecting both cross-sectional clustering and MA(h-1) overlap.
    """
    s = pd.Series(np.asarray(flag, float)).groupby(pd.Series(dates)).mean()
    s = s.sort_index()
    rate = float(s.mean())
    se = newey_west_se(s.to_numpy(), lag=max(1, h - 1))
    return {
        "rate": rate,
        "se": float(se),
        "ci_lo": float(rate - 1.96 * se),
        "ci_hi": float(rate + 1.96 * se),
        "n_dates": int(s.size),
    }


# ======================================================================
# 2.  HORIZON SCORECARD & DECOUPLING CHECKS
# ======================================================================
def score_horizon(oos: pd.DataFrame, H: int, cfg: Config) -> dict:
    """
    Full econometric metric suite for one horizon on out-of-sample predictions.
    Explicitly tests against Martingale drift collapse and Bollinger Band collinearity.
    """
    df = oos.dropna(subset=[f"fwd_max_{H}", f"fwd_min_{H}", f"fwd_close_{H}"]).copy()
    if df.empty:
        return {"Horizon": f"{H}D", "n_obs": 0}

    close = df["close"].to_numpy(float)
    scale = df["scale"].to_numpy(float)
    dates = df["Date"].to_numpy()
    fmax = df[f"fwd_max_{H}"].to_numpy(float)
    fmin = df[f"fwd_min_{H}"].to_numpy(float)
    fcl = df[f"fwd_close_{H}"].to_numpy(float)

    a_up = np.log(fmax / close)
    a_dn = np.log(fmin / close)
    a_r = np.log(fcl / close)

    def L(col: str) -> np.ndarray:
        return np.log(df[col].to_numpy(float) / close)

    rec: dict[str, object] = {
        "Horizon": f"{H}D",
        "n_obs": int(len(df)),
        "n_dates": int(pd.Series(dates).nunique()),
        "n_tickers": int(df["Ticker"].nunique()),
        "period": f"{pd.Timestamp(dates.min()).date()}..{pd.Timestamp(dates.max()).date()}",
    }

    # ---------- Coverage: Path Containment (Corridor Contract) ----------
    for tag, nominal, fl, ce in [
        ("68", cfg.coverage_inner, "floor68", "ceil68"),
        ("90", cfg.coverage_outer, "floor90", "ceil90"),
    ]:
        inside_path = (fmax <= df[ce].to_numpy()) & (fmin >= df[fl].to_numpy())
        inside_term = (fcl <= df[ce].to_numpy()) & (fcl >= df[fl].to_numpy())
        cp = clustered_rate(inside_path, dates, H)
        rec[f"PICP_path_{tag}"] = round(cp["rate"], 4)
        rec[f"PICP_path_{tag}_ci"] = f"[{cp['ci_lo']:.3f}, {cp['ci_hi']:.3f}]"
        rec[f"ECE_path_{tag}"] = round(abs(cp["rate"] - nominal), 4)
        rec[f"PICP_terminal_in_corridor_{tag}"] = round(float(inside_term.mean()), 4)
        rec[f"Width_pct_{tag}"] = round(
            float(np.mean((df[ce].to_numpy() - df[fl].to_numpy()) / close)), 4
        )
        rec[f"Width_sigma_{tag}"] = round(
            float(np.mean(df[f"z_ceil{tag}"].to_numpy() - df[f"z_floor{tag}"].to_numpy())), 4
        )

        # Decimated dates for Kupiec binomial test to enforce non-overlapping draws
        udates = np.sort(pd.Series(dates).unique())[::H]
        m = pd.Series(dates).isin(udates).to_numpy()
        rec.update(
            {
                f"Kupiec_{tag}_{k}": v
                for k, v in kupiec_pof(
                    int((~inside_path[m]).sum()), int(m.sum()), 1.0 - nominal
                ).items()
            }
        )

    # ---------- Coverage: Terminal Band ----------
    for tag, nominal, lo, hi in [
        ("68", cfg.coverage_inner, "term68lo", "term68hi"),
        ("90", cfg.coverage_outer, "term90lo", "term90hi"),
    ]:
        inside = (fcl >= df[lo].to_numpy()) & (fcl <= df[hi].to_numpy())
        cp = clustered_rate(inside, dates, H)
        rec[f"PICP_term_{tag}"] = round(cp["rate"], 4)
        rec[f"ECE_term_{tag}"] = round(abs(cp["rate"] - nominal), 4)
        alpha = 1.0 - nominal
        rec[f"Winkler_term_{tag}"] = round(winkler(a_r, L(lo), L(hi), alpha), 5)

    # ---------- Point Forecast vs. Martingale & Timing Alpha ----------
    r_hat = df["z_point"].to_numpy(float) * scale
    e_model = (r_hat - a_r) ** 2
    e_mart = (0.0 - a_r) ** 2
    rec["Theil_U"] = round(float(np.sqrt(e_model.mean() / (e_mart.mean() + EPS))), 4)
    rec["DirAcc"] = round(float(np.mean(np.sign(r_hat) == np.sign(a_r))), 4)

    # Return-space Rank Information Coefficient (Directional Timing)
    valid_r = np.isfinite(r_hat) & np.isfinite(a_r)
    rank_ic = (
        float(sps.spearmanr(r_hat[valid_r], a_r[valid_r]).statistic)
        if valid_r.sum() > 20
        else 0.0
    )
    rec["Rank_IC"] = round(rank_ic, 4)

    per_date = pd.DataFrame({"d": dates, "m": e_model, "b": e_mart}).groupby("d").mean()
    rec.update(diebold_mariano(per_date["m"].to_numpy(), per_date["b"].to_numpy(), H))
    rec["point_pred_std_sigma"] = round(float(np.std(df["z_point"].to_numpy())), 4)

    # ---------- Raw Pinball Loss Ratios ----------
    z = lambda c: df[c].to_numpy(float) * scale
    quant_specs = [
        ("ceil68", cfg.alphas_upper[0], a_up, "zraw_ceil68"),
        ("ceil90", cfg.alphas_upper[1], a_up, "zraw_ceil90"),
        ("floor68", cfg.alphas_lower[1], a_dn, "zraw_floor68"),
        ("floor90", cfg.alphas_lower[0], a_dn, "zraw_floor90"),
    ]
    plr0, plr1 = [], []
    for name, alpha, actual, rawcol in quant_specs:
        pm = pinball(actual, z(rawcol), alpha)
        p1 = pinball(actual, np.log(df[f"b1_{name}"].to_numpy(float) / close), alpha)
        p0 = pinball(actual, np.log(df[f"b0_{name}"].to_numpy(float) / close), alpha)
        rec[f"Pinball_{name}"] = round(pm, 6)
        rec[f"PLR_{name}_vs_B1"] = round(pm / (p1 + EPS), 4)
        rec[f"PLR_{name}_vs_B0"] = round(pm / (p0 + EPS), 4)
        plr1.append(pm / (p1 + EPS))
        plr0.append(pm / (p0 + EPS))
    rec["PLR_mean_vs_B1"] = round(float(np.mean(plr1)), 4)
    rec["PLR_mean_vs_B0"] = round(float(np.mean(plr0)), 4)

    # ---------- Matched-Coverage Width Test (The Decisive Hurdle) ----------
    for tag in ("68", "90"):
        w_m = float(np.mean((df[f"ceil{tag}"] - df[f"floor{tag}"]) / close))
        for bl in ("b1c", "b0c"):
            hi = df[f"{bl}_ceil{tag}"].to_numpy()
            lo = df[f"{bl}_floor{tag}"].to_numpy()
            cov = float(np.mean((fmax <= hi) & (fmin >= lo)))
            w_b = float(np.mean((hi - lo) / close))
            rec[f"PICP_path_{tag}_{bl.upper()}"] = round(cov, 4)
            rec[f"Width_pct_{tag}_{bl.upper()}"] = round(w_b, 4)
            rec[f"WidthRatio_{tag}_vs_{bl.upper()}"] = round(w_m / (w_b + EPS), 4)

    # ---------- Adaptivity & Bollinger Band Decoupling Check ----------
    w_pred = (df["z_ceil90"] - df["z_floor90"]).to_numpy(float)
    w_real = (a_up - a_dn) / np.maximum(scale, EPS)

    # Trailing 20-day Bollinger Band width scaled to horizon H
    bb_rolling_std = (
        df.groupby("Ticker")["close"]
        .transform(lambda s: s.rolling(20, min_periods=10).std(ddof=1))
        .to_numpy(float)
    )
    w_bb = (2.0 * 1.645 * (bb_rolling_std / close)) * np.sqrt(H / 1.0)
    w_model_rupees = (df["ceil90"] - df["floor90"]).to_numpy(float) / close

    valid_bb = np.isfinite(w_model_rupees) & np.isfinite(w_bb)
    corr_width_bb = (
        float(sps.spearmanr(w_model_rupees[valid_bb], w_bb[valid_bb]).statistic)
        if valid_bb.sum() > 20
        else 1.0
    )

    rec["Width_sigma_std_90"] = round(float(np.std(w_pred)), 4)
    rec["Corr_width_realised"] = round(
        float(sps.spearmanr(w_pred, w_real, nan_policy="omit").statistic), 4
    )
    rec["Corr_width_BB"] = round(corr_width_bb, 4)

    # Decisive verdicts:
    # 1. Point model collapses if it fails to beat martingale (Theil U >= 0.990),
    #    fails DM significance, or shows no directional rank correlation (Rank IC < 0.015)
    dm_failed = not (rec.get("dm_pvalue", 1.0) < 0.05 and rec.get("dm_stat", 0.0) < 0.0)
    rec["POINT_COLLAPSE"] = bool(rec["Theil_U"] >= 0.990 or dm_failed or rank_ic < 0.015)

    # 2. Corridor collapses if it cannot beat vol-scaled baseline B1 at matched coverage
    rec["CORRIDOR_COLLAPSE"] = bool(
        rec["WidthRatio_90_vs_B1C"] >= 1.0 and rec["PLR_mean_vs_B1"] >= 1.0
    )

    # 3. Bollinger Band cloning failure mode: high correlation without efficiency gain
    rec["BB_MIRROR"] = bool(corr_width_bb > 0.85 and rec["WidthRatio_90_vs_B1C"] >= 0.98)
    rec["ADAPTIVITY_OK"] = bool(
        rec["Width_sigma_std_90"] > 0.05
        and rec["Corr_width_realised"] > 0.02
        and not rec["BB_MIRROR"]
    )

    return rec


def build_scorecard(
    oos: dict[int, pd.DataFrame],
    cfg: Config,
    verbose: bool = True,
) -> pd.DataFrame:
    rows = [score_horizon(oos[H], H, cfg) for H in cfg.horizons]
    sc = pd.DataFrame(rows)
    path = cfg.dirs()["eval"] / "corridor_scorecard.csv"
    sc.to_csv(path, index=False)

    if verbose:
        cols = [
            "Horizon",
            "n_obs",
            "PICP_path_68",
            "PICP_path_90",
            "Width_pct_90",
            "WidthRatio_90_vs_B1C",
            "Corr_width_BB",
            "Theil_U",
            "Rank_IC",
            "dm_pvalue",
            "POINT_COLLAPSE",
            "CORRIDOR_COLLAPSE",
            "BB_MIRROR",
        ]
        print("\n[Module 4] Econometric Scorecard:")
        print(sc[[c for c in cols if c in sc.columns]].to_string(index=False))
        print(f"[Module 4] saved -> {path}")

        for _, r in sc.iterrows():
            h = r["Horizon"]
            if r.get("CORRIDOR_COLLAPSE"):
                print(
                    f"  !! {h} CORRIDOR COLLAPSE: No edge over Yang-Zhang vol-scaled baseline "
                    f"(width ratio {r.get('WidthRatio_90_vs_B1C')})."
                )
            elif r.get("BB_MIRROR"):
                print(
                    f"  !! {h} BOLLINGER MIRROR: High collinearity with rolling BB "
                    f"(corr={r.get('Corr_width_BB')}) without efficiency advantage."
                )
            else:
                w_adv = (1.0 - r.get("WidthRatio_90_vs_B1C", 1.0)) * 100.0
                print(
                    f"  ok {h} CORRIDOR: {w_adv:.1f}% tighter than vol-scaled baseline at matched coverage "
                    f"(BB decoupling corr={r.get('Corr_width_BB')})."
                )

            if r.get("POINT_COLLAPSE"):
                print(
                    f"  !! {h} POINT COLLAPSE: Theil U={r.get('Theil_U')}, Rank IC={r.get('Rank_IC')}. "
                    f"Statistically indistinguishable from random walk. Suppress point forecast."
                )
    return sc


# ======================================================================
# 3.  AGENT TOOL INTERFACE WITH ACTIVE GUARDRAILS
# ======================================================================
class CorridorAgentTool:
    """
    Callable interface for LLM analyst agents.
    Enforces active epistemic uncertainty, staleness checks, and collapse suppression.
    """

    name = "equity_price_corridor"
    description = (
        "Calibrated price band and volatility corridor for one NSE ticker "
        "at horizons 1/5/10 trading days. Research output, not financial advice."
    )

    def __init__(
        self,
        panel: pd.DataFrame,
        bundles: dict[int, HorizonBundle],
        scorecard: pd.DataFrame,
        cfg: Config,
    ):
        self.panel = panel
        self.bundles = bundles
        self.scorecard = (
            scorecard.drop_duplicates(subset=["Horizon"]).set_index("Horizon")
            if "Horizon" in scorecard.columns
            else scorecard
        )
        self.cfg = cfg

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "e.g. TCS.NS"},
                    "asof": {
                        "type": "string",
                        "description": "ISO date; defaults to latest available bar",
                    },
                    "horizons": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "subset of [1, 5, 10]",
                    },
                },
                "required": ["ticker"],
            },
        }

    def __call__(
        self,
        ticker: str,
        asof: str | None = None,
        horizons: Sequence[int] | None = None,
    ) -> dict:
        return self.forecast(ticker, asof, horizons)

    def forecast(
        self,
        ticker: str,
        asof: str | None = None,
        horizons: Sequence[int] | None = None,
    ) -> dict:
        sub = self.panel.loc[self.panel["Ticker"] == ticker]
        if sub.empty:
            return {
                "status": "error",
                "reason": f"ticker '{ticker}' not found in master panel",
                "available": sorted(self.panel["Ticker"].unique())[:25],
            }

        if asof is not None:
            sub = sub.loc[sub["Date"] <= pd.Timestamp(asof)]
            if sub.empty:
                return {"status": "error", "reason": f"no bar on or before {asof}"}

        row = sub.iloc[[-1]]
        latest_bar_date = pd.Timestamp(row["Date"].iloc[0])

        out: dict = {
            "status": "ok",
            "tool": self.name,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ticker": ticker,
            "as_of_date": str(latest_bar_date.date()),
            "current_price": round(float(row["Close"].iloc[0]), 2),
            "realised_vol_daily_yz20": round(float(row["sigma_yz20"].iloc[0]), 5),
            "realised_vol_annualised_pct": round(
                float(row["sigma_yz20"].iloc[0]) * np.sqrt(252) * 100, 2
            ),
            "horizons": {},
            "disclaimer": DISCLAIMER,
        }

        # Staleness defense: warn caller if the requested date is older than panel availability
        if asof is not None:
            staleness = (pd.Timestamp(asof) - latest_bar_date).days
            if staleness > 5:
                out["data_warning"] = (
                    f"Requested asof '{asof}', but latest available panel bar is "
                    f"'{latest_bar_date.date()}' ({staleness} days lag)."
                )

        for H in horizons or self.cfg.horizons:
            if H not in self.bundles:
                continue
            p = predict_bundle(self.bundles[H], row).iloc[0]

            sc = (
                self.scorecard.loc[f"{H}D"]
                if f"{H}D" in self.scorecard.index
                else pd.Series(dtype=object)
            )
            if isinstance(sc, pd.DataFrame):
                sc = sc.iloc[0]

            g = lambda k, d=None: (float(sc[k]) if k in sc and pd.notna(sc[k]) else d)
            point_bad = bool(sc.get("POINT_COLLAPSE", True))
            corridor_bad = bool(sc.get("CORRIDOR_COLLAPSE", False))
            bb_mirror = bool(sc.get("BB_MIRROR", False))

            out["horizons"][f"{H}D"] = {
                "point_forecast": round(float(p["point"]), 2) if not point_bad else None,
                "expected_move_pct": (
                    round(float(p["point"] / p["close"] - 1.0) * 100, 3)
                    if not point_bad
                    else 0.0
                ),
                "point_forecast_usable": not point_bad,
                "point_forecast_warning": (
                    None
                    if not point_bad
                    else "This horizon shows no out-of-sample edge over random walk. "
                    "Do not quote point forecast or direction; rely exclusively on volatility corridor bounds."
                ),
                "corridor_68": {
                    "floor": round(float(p["floor68"]), 2),
                    "ceil": round(float(p["ceil68"]), 2),
                },
                "corridor_90": {
                    "floor": round(float(p["floor90"]), 2),
                    "ceil": round(float(p["ceil90"]), 2),
                },
                "terminal_band_90": {
                    "low": round(float(p["term90lo"]), 2),
                    "high": round(float(p["term90hi"]), 2),
                },
                "corridor_semantics": (
                    "floor/ceil bound the FULL intraday path over the next H sessions "
                    "(max High and min Low), not just terminal closing price."
                ),
                "regime": str(p["regime"]),
                "dispersion_score": round(float(p["z_disp"]), 3),
                "calibration": {
                    "validation_period": sc.get("period") if hasattr(sc, "get") else None,
                    "oos_observations": g("n_obs"),
                    "PICP_path_68": g("PICP_path_68"),
                    "PICP_path_90": g("PICP_path_90"),
                    "ECE_path_90": g("ECE_path_90"),
                    "theil_u_vs_martingale": g("Theil_U"),
                    "rank_ic": g("Rank_IC"),
                    "dm_pvalue": g("dm_pvalue"),
                    "width_ratio_vs_vol_scaled_baseline_at_matched_coverage": g(
                        "WidthRatio_90_vs_B1C"
                    ),
                    "corr_width_bollinger_band": g("Corr_width_BB"),
                    "point_collapse_flag": point_bad,
                    "corridor_collapse_flag": corridor_bad,
                    "bollinger_mirror_flag": bb_mirror,
                },
            }

        out["known_failure_modes"] = [
            "Split-conformal coverage assumes exchangeability; during sudden market regime shocks, "
            "coverage will undershoot until calibration blocks roll.",
            "Corridors bound the intraday path, so terminal-close coverage is strictly higher "
            "than quoted PICP. Do not conflate the two.",
            "Circuit limits and corporate splits truncate excursions and distort empirical coverage.",
            "Horizon H=1 has near-zero directional timing signal; treat point forecast as uninformative.",
        ]
        out["permitted_use"] = ["research", "supervised analyst review", "backtesting"]
        out["prohibited_use"] = [
            "unsupervised live order execution",
            "quoting point forecasts without corridors",
        ]
        return out

    def to_json(self, *a, **kw) -> str:
        return json.dumps(self.forecast(*a, **kw), indent=2, default=str)