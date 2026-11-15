"""
bandforge.model / shankh.model  —  MODULE 3: Training & Conformal Calibration
=============================================================================

Three products per horizon, deliberately kept separate:

* **corridor**  — path containment. Built from the two one-sided excursion
  targets y_up / y_dn. The event it covers is:
  max High_{t+1..t+H} <= ceil  AND  min Low_{t+1..t+H} >= floor.
* **terminal**  — terminal containment of Close_{t+H} only. Built from
  y_drift quantiles. Strictly narrower than the corridor.
* **point**     — Huber regression on standardised drift with dedicated
  anti-persistence capacity controls (depth=3, leaf_support=50, delta=0.5).

Split geometry per fold (H = horizon, e = H + embargo_extra):

    [ ........ fit (inner_fit [e] inner_val) ........ ][ e ][ cal (252 b) ][ e ][ test (126 b) ]
"""



from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from typing import Sequence 

import numpy as np
import pandas as pd

from shankh.config import Config


# ======================================================================
# 1.  BACKEND ADAPTER & ENSEMBLES
# ======================================================================
def resolve_backend(name: str = "auto") -> str:
    if name != "auto":
        return name
    for mod, tag in (("catboost", "catboost"), ("lightgbm", "lightgbm")):
        try:
            __import__(mod)
            return tag
        except ImportError:
            continue
    return "sklearn"


class QuantileEnsemble:
    """
    Fits a vector of quantiles on one target.
    CatBoost uses MultiQuantile. LightGBM and scikit-learn fit one model per level.
    """

    def __init__(self, alphas: Sequence[float], cfg: Config, backend: str):
        self.alphas = [float(a) for a in alphas]
        self.cfg = cfg
        self.backend = backend
        self._models: list = []
        self._multi = False

    def _cat_params(self, loss: str) -> dict:
        return dict(
            loss_function=loss,
            iterations=self.cfg.n_estimators,
            learning_rate=self.cfg.learning_rate,
            depth=self.cfg.max_depth,
            min_data_in_leaf=self.cfg.min_child_samples,
            subsample=self.cfg.subsample,
            rsm=self.cfg.colsample_bytree,
            bootstrap_type="Bernoulli",
            random_seed=self.cfg.seed,
            allow_writing_files=False,
            verbose=0,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> QuantileEnsemble:
        if self.backend == "catboost":
            from catboost import CatBoostRegressor

            loss = "MultiQuantile:alpha=" + ",".join(f"{a:.4f}" for a in self.alphas)
            m = CatBoostRegressor(**self._cat_params(loss))
            fit_kw = {}
            if X_val is not None and len(X_val) > 50:
                fit_kw = dict(
                    eval_set=(X_val, y_val),
                    early_stopping_rounds=self.cfg.early_stopping_rounds,
                )
            m.fit(X, y, **fit_kw)
            self._models = [m]
            self._multi = True
            return self

        if self.backend == "lightgbm":
            import lightgbm as lgb

            for a in self.alphas:
                m = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=a,
                    n_estimators=self.cfg.n_estimators,
                    learning_rate=self.cfg.learning_rate,
                    max_depth=self.cfg.max_depth,
                    min_child_samples=self.cfg.min_child_samples,
                    subsample=self.cfg.subsample,
                    subsample_freq=1,
                    colsample_bytree=self.cfg.colsample_bytree,
                    random_state=self.cfg.seed,
                    verbose=-1,
                )
                if X_val is not None and len(X_val) > 50:
                    m.fit(
                        X,
                        y,
                        eval_set=[(X_val, y_val)],
                        eval_metric="quantile",
                        callbacks=[
                            lgb.early_stopping(self.cfg.early_stopping_rounds, verbose=False)
                        ],
                    )
                else:
                    m.fit(X, y)
                self._models.append(m)
            return self

        # scikit-learn fallback: disable random-shuffle early stopping to prevent temporal leakage
        from sklearn.ensemble import HistGradientBoostingRegressor

        for a in self.alphas:
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=a,
                max_iter=self.cfg.n_estimators,
                learning_rate=self.cfg.learning_rate,
                max_depth=self.cfg.max_depth,
                min_samples_leaf=self.cfg.min_child_samples,
                early_stopping=False,
                random_state=self.cfg.seed,
            )
            m.fit(X, y)
            self._models.append(m)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._multi:
            p = np.asarray(self._models[0].predict(X), dtype=float)
            return p.reshape(len(X), -1)
        return np.column_stack([np.asarray(m.predict(X), dtype=float) for m in self._models])


class PointModel:
    """
    Robust conditional-drift regressor with anti-persistence capacity controls.
    Restricts depth and tightens Huber loss to prevent 0-shrinkage collapse.
    """

    def __init__(self, cfg: Config, backend: str, loss: str = "huber"):
        self.cfg, self.backend, self.loss = cfg, backend, loss
        self._m = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> PointModel:
        if self.backend == "catboost":
            from catboost import CatBoostRegressor

            lf = (
                f"Huber:delta={self.cfg.point_huber_delta}"
                if self.loss == "huber"
                else "RMSE"
            )
            m = CatBoostRegressor(
                loss_function=lf,
                iterations=self.cfg.n_estimators,
                learning_rate=self.cfg.learning_rate,
                depth=self.cfg.point_max_depth,
                min_data_in_leaf=self.cfg.point_min_child_samples,
                subsample=self.cfg.subsample,
                rsm=self.cfg.colsample_bytree,
                bootstrap_type="Bernoulli",
                random_seed=self.cfg.seed,
                allow_writing_files=False,
                verbose=0,
            )
            kw = {}
            if X_val is not None and len(X_val) > 50:
                kw = dict(
                    eval_set=(X_val, y_val),
                    early_stopping_rounds=self.cfg.early_stopping_rounds,
                )
            m.fit(X, y, **kw)
        elif self.backend == "lightgbm":
            import lightgbm as lgb

            m = lgb.LGBMRegressor(
                objective=self.loss if self.loss == "huber" else "regression",
                huber_delta=self.cfg.point_huber_delta,
                n_estimators=self.cfg.n_estimators,
                learning_rate=self.cfg.learning_rate,
                max_depth=self.cfg.point_max_depth,
                min_child_samples=self.cfg.point_min_child_samples,
                subsample=self.cfg.subsample,
                subsample_freq=1,
                colsample_bytree=self.cfg.colsample_bytree,
                random_state=self.cfg.seed,
                verbose=-1,
            )
            if X_val is not None and len(X_val) > 50:
                m.fit(
                    X,
                    y,
                    eval_set=[(X_val, y_val)],
                    eval_metric="huber" if self.loss == "huber" else "rmse",
                    callbacks=[
                        lgb.early_stopping(self.cfg.early_stopping_rounds, verbose=False)
                    ],
                )
            else:
                m.fit(X, y)
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor

            m = HistGradientBoostingRegressor(
                loss="absolute_error" if self.loss == "huber" else "squared_error",
                max_iter=self.cfg.n_estimators,
                learning_rate=self.cfg.learning_rate,
                max_depth=self.cfg.point_max_depth,
                min_samples_leaf=self.cfg.point_min_child_samples,
                early_stopping=False,
                random_state=self.cfg.seed,
            )
            m.fit(X, y)
        self._m = m
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._m.predict(X), dtype=float).ravel()


# ======================================================================
# 2.  PURGED / EMBARGOED WALK-FORWARD SPLITTER
# ======================================================================
@dataclass
class Fold:
    index: int
    fit_dates: np.ndarray
    cal_dates: np.ndarray
    test_dates: np.ndarray

    def describe(self) -> str:
        f = lambda a: f"{pd.Timestamp(a[0]).date()}..{pd.Timestamp(a[-1]).date()}"
        return (
            f"fold {self.index}: fit {f(self.fit_dates)} | "
            f"cal {f(self.cal_dates)} | test {f(self.test_dates)}"
        )


def walk_forward_folds(all_dates: np.ndarray, cfg: Config, H: int) -> list[Fold]:
    """
    Expanding fit window, rolling calibration block, contiguous test blocks,
    with an H + embargo_extra day purge on both internal boundaries.
    Operates strictly in integer trading-bar indices.
    """
    dates = np.sort(np.unique(all_dates))
    n = len(dates)
    e = H + cfg.embargo_extra
    first = cfg.min_fit_days + e + cfg.cal_block + e
    folds: list[Fold] = []
    idx = 0
    for start in range(first, n - cfg.test_block + 1, cfg.test_block):
        cal_end = start - e
        cal_start = cal_end - cfg.cal_block
        fit_end = cal_start - e
        if fit_end < cfg.min_fit_days:
            continue
        folds.append(
            Fold(
                idx,
                dates[:fit_end],
                dates[cal_start:cal_end],
                dates[start : start + cfg.test_block],
            )
        )
        idx += 1
    return folds


# ======================================================================
# 3.  CONFORMAL CALIBRATION & MONOTONICITY
# ======================================================================
def conformal_level(n: int, coverage: float) -> float:
    """Finite-sample split-conformal quantile level ceil((n+1)*coverage)/n."""
    if n <= 0:
        return coverage
    return float(min(1.0, np.ceil((n + 1.0) * coverage) / n))


def joint_corridor_eta(
    y_dn: np.ndarray,
    y_up: np.ndarray,
    q_lo: np.ndarray,
    q_up: np.ndarray,
    coverage: float,
) -> float:
    """
    Joint (two-sided) CQR non-conformity for simultaneous corridor path coverage:
        E_i = max( q_lo(X_i) - y_dn_i ,  y_up_i - q_up(X_i) )
    """
    mask = np.isfinite(y_dn) & np.isfinite(y_up) & np.isfinite(q_lo) & np.isfinite(q_up)
    if mask.sum() == 0:
        return 0.0
    E = np.maximum(q_lo[mask] - y_dn[mask], y_up[mask] - q_up[mask])
    return float(np.quantile(E, conformal_level(E.size, coverage), method="higher"))


def two_sided_eta(
    y: np.ndarray,
    q_lo: np.ndarray,
    q_up: np.ndarray,
    coverage: float,
) -> float:
    """Standard CQR non-conformity for a terminal interval on a single target."""
    mask = np.isfinite(y) & np.isfinite(q_lo) & np.isfinite(q_up)
    if mask.sum() == 0:
        return 0.0
    E = np.maximum(q_lo[mask] - y[mask], y[mask] - q_up[mask])
    return float(np.quantile(E, conformal_level(E.size, coverage), method="higher"))


def enforce_monotone(
    point: np.ndarray,
    f90: np.ndarray,
    f68: np.ndarray,
    c68: np.ndarray,
    c90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Guarantee: floor90 <= floor68 <= point <= ceil68 <= ceil90.
    Implemented as conservative outward clamping from the point forecast.
    """
    c68 = np.maximum(c68, point)
    c90 = np.maximum(c90, c68)
    f68 = np.minimum(f68, point)
    f90 = np.minimum(f90, f68)
    return f90, f68, c68, c90


# ======================================================================
# 4.  THE HORIZON ENGINE
# ======================================================================
@dataclass
class HorizonBundle:
    """Artifact bundle needed to score one horizon at inference time."""

    horizon: int
    features: list[str]
    upper: QuantileEnsemble
    lower: QuantileEnsemble
    terminal: QuantileEnsemble
    point: PointModel
    disp: PointModel
    etas: dict[str, float] = field(default_factory=dict)
    disp_quantiles: dict[str, float] = field(default_factory=dict)
    baseline: dict[str, float] = field(default_factory=dict)


def _xy(df: pd.DataFrame, features: Sequence[str], target: str) -> tuple[np.ndarray, np.ndarray]:
    y = df[target].to_numpy(float)
    m = np.isfinite(y)
    return df.loc[m, list(features)].to_numpy(float), y[m]


def fit_horizon(
    df_fit: pd.DataFrame,
    df_cal: pd.DataFrame,
    features: Sequence[str],
    H: int,
    cfg: Config,
    backend: str,
) -> HorizonBundle:
    """
    Fit models on df_fit and calibrate conformal offsets on disjoint df_cal
    with strict internal purging buffers.
    """
    al_lo, al_up = cfg.alphas_lower, cfg.alphas_upper
    al_term = cfg.alphas_terminal

    # Internal time-ordered split for early stopping with explicit purging embargo
    d = np.sort(df_fit["Date"].unique())
    embargo_bars = H + cfg.embargo_extra
    if len(d) > (embargo_bars + 40):
        cut_idx = int(0.85 * len(d))
        inner_val_start = d[cut_idx]
        inner_fit_end = d[cut_idx - embargo_bars]
        inner_fit = df_fit.loc[df_fit["Date"] <= inner_fit_end]
        inner_val = df_fit.loc[df_fit["Date"] >= inner_val_start]
    else:
        inner_fit = df_fit
        inner_val = None

    def _fit(model, target):
        X, y = _xy(inner_fit, features, target)
        if inner_val is None:
            return model.fit(X, y)
        Xv, yv = _xy(inner_val, features, target)
        return model.fit(X, y, Xv, yv)

    upper = _fit(QuantileEnsemble(al_up, cfg, backend), f"y_up_{H}")
    lower = _fit(QuantileEnsemble(al_lo, cfg, backend), f"y_dn_{H}")
    terminal = _fit(QuantileEnsemble(al_term, cfg, backend), f"y_drift_{H}")
    point = _fit(PointModel(cfg, backend, "huber"), f"y_drift_{H}")
    disp = _fit(PointModel(cfg, backend, "rmse"), f"y_disp_{H}")

    # ---- Conformal calibration on disjoint block ----
    cal = df_cal.dropna(subset=[f"y_up_{H}", f"y_dn_{H}", f"y_drift_{H}"])
    Xc = cal[list(features)].to_numpy(float)
    q_up_c = upper.predict(Xc)
    q_lo_c = lower.predict(Xc)
    q_tm_c = terminal.predict(Xc)
    y_up_c = cal[f"y_up_{H}"].to_numpy(float)
    y_dn_c = cal[f"y_dn_{H}"].to_numpy(float)
    y_dr_c = cal[f"y_drift_{H}"].to_numpy(float)

    etas = {
        "corridor_inner": joint_corridor_eta(
            y_dn_c, y_up_c, q_lo_c[:, 1], q_up_c[:, 0], cfg.coverage_inner
        ),
        "corridor_outer": joint_corridor_eta(
            y_dn_c, y_up_c, q_lo_c[:, 0], q_up_c[:, 1], cfg.coverage_outer
        ),
        "terminal_inner": two_sided_eta(
            y_dr_c, q_tm_c[:, 1], q_tm_c[:, 2], cfg.coverage_inner
        ),
        "terminal_outer": two_sided_eta(
            y_dr_c, q_tm_c[:, 0], q_tm_c[:, 3], cfg.coverage_outer
        ),
    }

    # ---- Unconditional baselines: Symmetric 68.27% and 90.00% empirical quantiles ----
    fit_ok = df_fit.dropna(subset=[f"y_up_{H}", f"y_dn_{H}", f"y_drift_{H}"])
    lo_a, hi_a = (1.0 - cfg.coverage_inner) / 2.0, 1.0 - (1.0 - cfg.coverage_inner) / 2.0
    lo_b, hi_b = (1.0 - cfg.coverage_outer) / 2.0, 1.0 - (1.0 - cfg.coverage_outer) / 2.0
    scale = fit_ok[f"scale_{H}"].to_numpy(float)

    baseline = {
        # B1: Vol-scaled unconditional quantiles
        "z_up_inner": float(np.quantile(fit_ok[f"y_up_{H}"], hi_a)),
        "z_up_outer": float(np.quantile(fit_ok[f"y_up_{H}"], hi_b)),
        "z_dn_inner": float(np.quantile(fit_ok[f"y_dn_{H}"], lo_a)),
        "z_dn_outer": float(np.quantile(fit_ok[f"y_dn_{H}"], lo_b)),
        "z_drift_inner_lo": float(np.quantile(fit_ok[f"y_drift_{H}"], lo_a)),
        "z_drift_inner_hi": float(np.quantile(fit_ok[f"y_drift_{H}"], hi_a)),
        "z_drift_outer_lo": float(np.quantile(fit_ok[f"y_drift_{H}"], lo_b)),
        "z_drift_outer_hi": float(np.quantile(fit_ok[f"y_drift_{H}"], hi_b)),
        # B0: Static log bands
        "log_up_inner": float(np.quantile(fit_ok[f"y_up_{H}"] * scale, hi_a)),
        "log_up_outer": float(np.quantile(fit_ok[f"y_up_{H}"] * scale, hi_b)),
        "log_dn_inner": float(np.quantile(fit_ok[f"y_dn_{H}"] * scale, lo_a)),
        "log_dn_outer": float(np.quantile(fit_ok[f"y_dn_{H}"] * scale, lo_b)),
        "log_drift_inner_lo": float(np.quantile(fit_ok[f"y_drift_{H}"] * scale, lo_a)),
        "log_drift_inner_hi": float(np.quantile(fit_ok[f"y_drift_{H}"] * scale, hi_a)),
        "log_drift_outer_lo": float(np.quantile(fit_ok[f"y_drift_{H}"] * scale, lo_b)),
        "log_drift_outer_hi": float(np.quantile(fit_ok[f"y_drift_{H}"] * scale, hi_b)),
    }

    # Conformalise baselines on the same calibration block for matched-coverage width testing
    ones = np.ones(len(cal), dtype=float)
    scale_c = cal[f"scale_{H}"].to_numpy(float)
    b = baseline
    etas.update(
        {
            "b1_inner": joint_corridor_eta(
                y_dn_c,
                y_up_c,
                ones * b["z_dn_inner"],
                ones * b["z_up_inner"],
                cfg.coverage_inner,
            ),
            "b1_outer": joint_corridor_eta(
                y_dn_c,
                y_up_c,
                ones * b["z_dn_outer"],
                ones * b["z_up_outer"],
                cfg.coverage_outer,
            ),
            "b0_inner": joint_corridor_eta(
                y_dn_c * scale_c,
                y_up_c * scale_c,
                ones * b["log_dn_inner"],
                ones * b["log_up_inner"],
                cfg.coverage_inner,
            ),
            "b0_outer": joint_corridor_eta(
                y_dn_c * scale_c,
                y_up_c * scale_c,
                ones * b["log_dn_outer"],
                ones * b["log_up_outer"],
                cfg.coverage_outer,
            ),
        }
    )

    disp_pred = disp.predict(Xc)
    dq = {
        "p33": float(np.quantile(disp_pred, 1.0 / 3.0)),
        "p67": float(np.quantile(disp_pred, 2.0 / 3.0)),
    }

    return HorizonBundle(
        H, list(features), upper, lower, terminal, point, disp, etas, dq, baseline
    )


def predict_bundle(bundle: HorizonBundle, df: pd.DataFrame) -> pd.DataFrame:
    """
    Calibrated, non-crossing forecasts for every row of df.
    """
    H = bundle.horizon
    X = df[bundle.features].to_numpy(float)
    q_up = bundle.upper.predict(X)
    q_lo = bundle.lower.predict(X)
    q_tm = bundle.terminal.predict(X)
    point = bundle.point.predict(X)
    disp = bundle.disp.predict(X)
    e = bundle.etas

    c68 = q_up[:, 0] + e["corridor_inner"]
    c90 = q_up[:, 1] + e["corridor_outer"]
    f68 = q_lo[:, 1] - e["corridor_inner"]
    f90 = q_lo[:, 0] - e["corridor_outer"]
    f90, f68, c68, c90 = enforce_monotone(point, f90, f68, c68, c90)

    t68lo = q_tm[:, 1] - e["terminal_inner"]
    t68hi = q_tm[:, 2] + e["terminal_inner"]
    t90lo = q_tm[:, 0] - e["terminal_outer"]
    t90hi = q_tm[:, 3] + e["terminal_outer"]
    t90lo, t68lo, t68hi, t90hi = enforce_monotone(point, t90lo, t68lo, t68hi, t90hi)

    close = df["Close"].to_numpy(float)
    scale = df[f"scale_{H}"].to_numpy(float)

    out = pd.DataFrame(
        {
            "Date": df["Date"].to_numpy(),
            "Ticker": df["Ticker"].to_numpy(),
            "horizon": H,
            "close": close,
            "scale": scale,
            "z_point": point,
            "z_floor90": f90,
            "z_floor68": f68,
            "z_ceil68": c68,
            "z_ceil90": c90,
            "z_term90lo": t90lo,
            "z_term68lo": t68lo,
            "z_term68hi": t68hi,
            "z_term90hi": t90hi,
            "z_disp": disp,
            "zraw_ceil68": q_up[:, 0],
            "zraw_ceil90": q_up[:, 1],
            "zraw_floor68": q_lo[:, 1],
            "zraw_floor90": q_lo[:, 0],
        }
    )

    for a, b_col in [
        ("point", "z_point"),
        ("floor90", "z_floor90"),
        ("floor68", "z_floor68"),
        ("ceil68", "z_ceil68"),
        ("ceil90", "z_ceil90"),
        ("term90lo", "z_term90lo"),
        ("term68lo", "z_term68lo"),
        ("term68hi", "z_term68hi"),
        ("term90hi", "z_term90hi"),
    ]:
        out[a] = close * np.exp(out[b_col].to_numpy() * scale)

    b = bundle.baseline
    out["b1_ceil68"] = close * np.exp(b["z_up_inner"] * scale)
    out["b1_ceil90"] = close * np.exp(b["z_up_outer"] * scale)
    out["b1_floor68"] = close * np.exp(b["z_dn_inner"] * scale)
    out["b1_floor90"] = close * np.exp(b["z_dn_outer"] * scale)
    out["b0_ceil68"] = close * np.exp(b["log_up_inner"])
    out["b0_ceil90"] = close * np.exp(b["log_up_outer"])
    out["b0_floor68"] = close * np.exp(b["log_dn_inner"])
    out["b0_floor90"] = close * np.exp(b["log_dn_outer"])

    out["b1c_ceil68"] = close * np.exp((b["z_up_inner"] + e["b1_inner"]) * scale)
    out["b1c_ceil90"] = close * np.exp((b["z_up_outer"] + e["b1_outer"]) * scale)
    out["b1c_floor68"] = close * np.exp((b["z_dn_inner"] - e["b1_inner"]) * scale)
    out["b1c_floor90"] = close * np.exp((b["z_dn_outer"] - e["b1_outer"]) * scale)
    out["b0c_ceil68"] = close * np.exp(b["log_up_inner"] + e["b0_inner"])
    out["b0c_ceil90"] = close * np.exp(b["log_up_outer"] + e["b0_outer"])
    out["b0c_floor68"] = close * np.exp(b["log_dn_inner"] - e["b0_inner"])
    out["b0c_floor90"] = close * np.exp(b["log_dn_outer"] - e["b0_outer"])

    out["regime"] = np.where(
        out["z_disp"] >= bundle.disp_quantiles["p67"],
        "EXPANSION",
        np.where(out["z_disp"] <= bundle.disp_quantiles["p33"], "COMPRESSION", "NEUTRAL"),
    )
    return out


# ======================================================================
# 5.  ORCHESTRATION & PRODUCTION SERIALIZATION
# ======================================================================
def cross_validate(
    panel: pd.DataFrame,
    features: Sequence[str],
    cfg: Config,
    verbose: bool = True,
) -> dict[int, pd.DataFrame]:
    """
    Purged walk-forward cross validation across multiple contiguous folds.
    """
    backend = resolve_backend(cfg.backend)
    if verbose:
        print(f"[Module 3] backend = {backend} | active features = {len(features)}")
    dates = panel["Date"].to_numpy()
    oos: dict[int, pd.DataFrame] = {}

    for H in cfg.horizons:
        folds = walk_forward_folds(dates, cfg, H)
        if not folds:
            raise RuntimeError(
                f"H={H}: no folds generated. Need >= "
                f"{cfg.min_fit_days + cfg.cal_block + cfg.test_block + 2 * (H + cfg.embargo_extra)} "
                f"trading bars; panel has {len(np.unique(dates))}."
            )
        frames = []
        for fold in folds:
            fit = panel.loc[panel["Date"].isin(fold.fit_dates)]
            cal = panel.loc[panel["Date"].isin(fold.cal_dates)]
            tst = panel.loc[panel["Date"].isin(fold.test_dates)]
            if len(fit) < 300 or len(cal) < 60 or tst.empty:
                continue
            bundle = fit_horizon(fit, cal, features, H, cfg, backend)
            pred = predict_bundle(bundle, tst)
            keep = [
                "Date",
                "Ticker",
                "High",
                "Low",
                "Close",
                f"fwd_max_{H}",
                f"fwd_min_{H}",
                f"fwd_close_{H}",
                f"y_up_{H}",
                f"y_dn_{H}",
                f"y_drift_{H}",
                f"y_disp_{H}",
                f"scale_{H}",
                "sigma_yz20",
            ]
            pred = pred.merge(tst[keep], on=["Date", "Ticker"], suffixes=("", "_actual"))
            pred["fold"] = fold.index
            frames.append(pred)
            if verbose:
                print(f"  H={H:>2} {fold.describe()} | test rows {len(pred):,}")
        oos[H] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return oos


def fit_production(
    panel: pd.DataFrame,
    features: Sequence[str],
    cfg: Config,
    verbose: bool = True,
) -> dict[int, HorizonBundle]:
    """
    Fit on full expanding history for live deployment.
    """
    backend = resolve_backend(cfg.backend)
    dates = np.sort(panel["Date"].unique())
    bundles: dict[int, HorizonBundle] = {}
    for H in cfg.horizons:
        e = H + cfg.embargo_extra
        cal_dates = dates[-cfg.cal_block :]
        fit_dates = dates[: len(dates) - cfg.cal_block - e]
        fit = panel.loc[panel["Date"].isin(fit_dates)]
        cal = panel.loc[panel["Date"].isin(cal_dates)]
        bundles[H] = fit_horizon(fit, cal, features, H, cfg, backend)
        if verbose:
            print(
                f"[Module 3] production H={H}: fit {len(fit):,} rows, cal {len(cal):,} rows, "
                f"etas={ {k: round(v, 4) for k, v in bundles[H].etas.items()} }"
            )
    return bundles


def save_bundles(bundles: dict[int, HorizonBundle], cfg: Config) -> None:
    d = cfg.dirs()["models"]
    for H, b in bundles.items():
        with open(d / f"bundle_h{H}.pkl", "wb") as f:
            pickle.dump(b, f, protocol=pickle.HIGHEST_PROTOCOL)
        meta = {
            "horizon": H,
            "features": b.features,
            "etas": b.etas,
            "disp_quantiles": b.disp_quantiles,
            "baseline": b.baseline,
            "coverage_inner": cfg.coverage_inner,
            "coverage_outer": cfg.coverage_outer,
        }
        (d / f"meta_h{H}.json").write_text(json.dumps(meta, indent=2))


def load_bundles(cfg: Config) -> dict[int, HorizonBundle]:
    d = cfg.dirs()["models"]
    out = {}
    for H in cfg.horizons:
        p = d / f"bundle_h{H}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                out[H] = pickle.load(f)
    return out