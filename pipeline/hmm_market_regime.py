"""
pipeline/hmm_market_regime.py
==============================
Layer 1B -- HMM Market Regime Detector for FinAssist-Mini.

Trains a 3-state Gaussian HMM on daily cross-sectional market features
computed from the NSE-500 universe, then provides per-day state assignments
and posterior probability vectors for downstream routing.

Production Configuration
------------------------
K=3 states, seed=42, selected via K-sweep (run_hmm_k_sweep.py).

Key findings from the sweep (see data/hmm_k_sweep_results.json):
  - AIC/BIC elbow exists at K=7 (BIC turns up at K=8). K=7 is the
    statistical winner but has 2 persistent micro-states (~1.1%, ~1.4%)
    at K>=5 -- a fixed data artifact, not a real regime. Ruled out.
  - K=3 selected: no micro-states (min ~11%%), clean vol/return/breadth
    separation, corroborated by Financial Chaos Index paper (arXiv:2504.18958).
  - K=3 has bimodal seed instability (two local optima):
      Optimum A (seeds 42, 2024): ~48%% / 40%% / 12%% (low/mid/high-vol)
      Optimum B (seeds 7, 123, 999): ~66%% / 24%% / 9%% (low/mid/high-vol)
    seed=42 is fixed for reproducibility. Regime distribution is seed-dependent.
  - This is an INTERPRETABILITY OVERRIDE of AIC/BIC, explicitly documented.
  - Full walk-forward validation (Priority 5 in overhaul doc) still required
    before these numbers are guide-presentable.

State labeling (deterministic post-fit)
---------------------------------------
After fitting, states are sorted by mean mkt_volatility ascending:
  lowest-vol state  -> "risk-on"
  mid-vol state     -> "range-bound"
  highest-vol state -> "risk-off"

This eliminates the HMM label-switching problem without requiring a fixed seed.
Note: seed=42 is still fixed (see above) to select a specific local optimum.

Scaler configuration
--------------------
The StandardScaler is fitted on the first SCALER_TRAIN_FRAC of the chronological
feature sequence, then the fixed transform is applied to the full series.
Fitting on the full history would leak future mean/std into early-date estimates.

Passthrough mode
----------------
If the model artifacts don't exist yet, every call returns an untrained
HMMContext (is_trained=False, market_state="range-bound", all probs=0.0).
The router treats is_trained=False as "no HMM signal" and falls back to the
existing 7-regime rule-based routing -- fully backward-compatible.

Usage
-----
  # Train (once, before main training loop):
  from pipeline.hmm_market_regime import HMMMarketRegimeDetector
  detector = HMMMarketRegimeDetector()
  detector.fit_from_csv_dir("Data NSE500 26Feb24 without outstanding shares")
  detector.save()

  # Inference (per stock, per day):
  lookup = detector.get_daily_lookup()   # dict[date_str -> HMMContext]
  hmm_ctx = lookup.get("2023-06-15", HMMContext())
"""

# pipeline/hmm_market_regime.py
# sys.path fix MUST come before any pipeline.* imports so this file
# can be run directly as: python pipeline/hmm_market_regime.py
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

# ── Path bootstrap (runs before pipeline.* imports) ───────────────────────────
_THIS_DIR     = Path(__file__).resolve().parent   # .../infinitydemo/pipeline/
_PROJECT_ROOT = _THIS_DIR.parent                  # .../infinitydemo/
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
# Set cwd to project root so relative paths (data/, models/) resolve correctly
# when the file is invoked as python pipeline/hmm_market_regime.py
os.chdir(str(_PROJECT_ROOT))
# ──────────────────────────────────────────────────────────────────────────────

import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from pipeline.market_context import HMMContext
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from pipeline.market_context import HMMContext

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
MODELS_DIR     = Path("models") / "hmm"
MODEL_PATH     = MODELS_DIR / "hmm_model.pkl"
SCALER_PATH    = MODELS_DIR / "hmm_scaler.pkl"
LOOKUP_PATH    = MODELS_DIR / "hmm_lookup.json"

# 20 representative tickers from the NSE-500 CSV dataset
# Spread across sectors to capture broad market cross-section
UNIVERSE_TICKERS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "SBIN", "BAJFINANCE", "BHARTIARTL", "KOTAKBANK",
    "LT", "AXISBANK", "ASIANPAINT", "MARUTI", "SUNPHARMA",
    "WIPRO", "ULTRACEMCO", "TITAN", "TATAMOTORS", "ADANIPORTS",
]

FEATURE_COLS = [
    "mkt_return_20d",
    "mkt_volatility",
    "parkinson_volatility",
    "composite_breadth",
    "ad_index",
    "volume_breadth_ratio",
    "correlation_density",
]

N_STATES  = 3    # K=3: selected by K-sweep (run_hmm_k_sweep.py).
                 # Statistical elbow is K=7 (BIC turns at K=8), but K>=5
                 # introduces persistent micro-states (~1.1%). K=3 chosen
                 # on interpretability grounds. See module docstring.
SCALER_SEED = 42 # Fixed seed to select Optimum A (~48/40/12% distribution).
                 # K=3 has bimodal instability; Optimum B exists at seeds 7,
                 # 123, 999 (~66/24/9%). Changing this seed changes the regime
                 # distribution. Document any change.
SCALER_TRAIN_FRAC = 0.20  # Fraction of chronological obs used to FIT the
                          # StandardScaler. Prevents future mean/std from
                          # contaminating early-date feature scaling.
                          # Min 50 obs enforced at runtime.
CORR_WIN  = 20
ANN_FACTOR = 252


# ── Cross-sectional feature builder (inline, no extra file dependency) ────────

def _build_cross_sectional_features(csv_dir: str) -> pd.DataFrame:
    """
    Load OHLCV CSVs for UNIVERSE_TICKERS, compute 7 daily cross-sectional
    aggregates, and return a feature DataFrame indexed by date.
    """
    csv_dir = Path(csv_dir)
    frames = []

    for ticker in UNIVERSE_TICKERS:
        for suffix in [f"{ticker}.NS.csv", f"{ticker}.csv"]:
            fpath = csv_dir / suffix
            if fpath.exists():
                try:
                    df = pd.read_csv(fpath)
                    df.columns = [c.lower() for c in df.columns]
                    df = df.rename(columns={"date": "date"})
                    df["date"] = pd.to_datetime(df["date"], errors="coerce")
                    df = df.dropna(subset=["date", "open", "high", "low", "close"])
                    df = df[(df[["open","high","low","close"]] > 0).all(axis=1)]
                    df["ticker"] = ticker
                    df = df[["date","open","high","low","close","volume","ticker"]]
                    df = df.sort_values("date").reset_index(drop=True)
                    if len(df) >= 60:
                        frames.append(df)
                except Exception as e:
                    logger.warning("Could not load %s: %s", fpath.name, e)
                break

    if not frames:
        raise RuntimeError(f"No usable ticker CSVs found in {csv_dir}")

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all.sort_values(["ticker","date"]).reset_index(drop=True)

    # Per-ticker derived columns
    df_all["log_return"] = df_all.groupby("ticker")["close"].transform(
        lambda s: np.log(s / s.shift(1))
    )
    df_all["above_sma20"] = df_all.groupby("ticker")["close"].transform(
        lambda s: (s > s.rolling(20).mean()).astype(int)
    )
    df_all["above_sma50"] = df_all.groupby("ticker")["close"].transform(
        lambda s: (s > s.rolling(50).mean()).astype(int)
    )
    df_all["is_positive"] = (df_all["log_return"] > 0).astype(int)
    df_all["turnover"]    = df_all["close"] * df_all["volume"]
    df_all["up_turn"]     = np.where(df_all["log_return"] > 0, df_all["turnover"], 0.0)
    df_all["dn_turn"]     = np.where(df_all["log_return"] < 0, df_all["turnover"], 0.0)
    df_all["park_var"]    = (
        np.log(df_all["high"] / (df_all["low"] + 1e-8)) ** 2
    ) / (4 * np.log(2))

    pivot = df_all.pivot(index="date", columns="ticker", values="log_return")
    dates = pivot.index.sort_values()
    pivot = pivot.reindex(dates)

    metrics = []
    for i, dt in enumerate(dates):
        if i < CORR_WIN:
            continue
        day_data = df_all[df_all["date"] == dt]
        if len(day_data) < 5:
            continue

        window = pivot.iloc[i - CORR_WIN: i]

        # Correlation density
        corr_mat = window.corr().values
        triu = np.triu_indices_from(corr_mat, k=1)
        corr_density = float(np.nanmean(corr_mat[triu])) if len(triu[0]) > 0 else 0.0

        mkt_ret_20d   = float(window.mean(axis=1).sum())
        mkt_vol       = float(window.mean(axis=1).std() * np.sqrt(ANN_FACTOR) * 100)
        park_vol      = float(np.sqrt(day_data["park_var"].mean() * ANN_FACTOR) * 100)
        b20           = float(day_data["above_sma20"].mean() * 100)
        b50           = float(day_data["above_sma50"].mean() * 100)
        comp_breadth  = (b20 + b50) / 2.0
        adv           = float(day_data["is_positive"].sum())
        dec           = float(len(day_data) - adv)
        ad_index      = (adv - dec) / max(adv + dec, 1.0)
        up_v          = day_data["up_turn"].sum() + 1e-5
        dn_v          = day_data["dn_turn"].sum() + 1e-5
        vol_breadth   = float(np.log(up_v / dn_v))

        metrics.append({
            "date":                dt,
            "mkt_return_20d":      mkt_ret_20d,
            "mkt_volatility":      mkt_vol,
            "parkinson_volatility": park_vol,
            "composite_breadth":   comp_breadth,
            "ad_index":            ad_index,
            "volume_breadth_ratio": vol_breadth,
            "correlation_density": corr_density,
        })

    if not metrics:
        raise RuntimeError("Feature matrix is empty — not enough overlapping data.")

    feat_df = pd.DataFrame(metrics).dropna().set_index("date")
    logger.info("HMM feature matrix: %d daily observations, %d features",
                len(feat_df), len(FEATURE_COLS))
    return feat_df


# ── HMM Detector ─────────────────────────────────────────────────────────────

class HMMMarketRegimeDetector:
    """
    Gaussian HMM (3-state) trained on NSE-500 cross-sectional features.
    Provides daily state assignments and posterior probability vectors.
    """

    def __init__(self, n_states: int = N_STATES, seed: int = 42):
        self.n_states  = n_states
        self.seed      = seed
        self.model:    Optional[GaussianHMM]    = None
        self.scaler:   Optional[StandardScaler] = None
        self.feat_df:  Optional[pd.DataFrame]   = None
        # Mapping: HMM internal state id → label string
        self.state_map: Dict[int, str] = {}

    # ── Training ──────────────────────────────────────────────────────────────

    def fit_from_csv_dir(self, csv_dir: str) -> "HMMMarketRegimeDetector":
        """
        Load NSE-500 CSVs, build cross-sectional features, fit the HMM.
        """
        logger.info("Building cross-sectional features from %s ...", csv_dir)
        self.feat_df = _build_cross_sectional_features(csv_dir)
        return self._fit(self.feat_df)

    def fit_from_dataframe(self, feat_df: pd.DataFrame) -> "HMMMarketRegimeDetector":
        """
        Fit directly from a pre-built feature DataFrame (e.g. from tests).
        """
        self.feat_df = feat_df.copy()
        return self._fit(self.feat_df)

    def _fit(self, feat_df: pd.DataFrame) -> "HMMMarketRegimeDetector":
        X_raw = feat_df[FEATURE_COLS].values
        N     = len(X_raw)

        # Scaler fitted on first SCALER_TRAIN_FRAC of chronological observations.
        # Prevents future mean/std from leaking into early-date causal estimates.
        train_cutoff = max(int(N * SCALER_TRAIN_FRAC), 50)
        self.scaler = StandardScaler()
        self.scaler.fit(X_raw[:train_cutoff])
        X = self.scaler.transform(X_raw)
        logger.info(
            "Scaler fitted on first %d obs (%d%% of %d total).",
            train_cutoff, int(SCALER_TRAIN_FRAC * 100), N,
        )

        self.model = GaussianHMM(
            n_components=self.n_states,
            covariance_type="full",
            n_iter=200,
            random_state=self.seed,
        )
        self.model.fit(X)

        # Deterministic state labeling by volatility rank
        states        = self.model.predict(X)
        feat_df       = feat_df.copy()
        feat_df["state"] = states
        mean_vol      = feat_df.groupby("state")["mkt_volatility"].mean()
        sorted_states = mean_vol.sort_values().index.tolist()
        labels        = ["risk-on", "range-bound", "risk-off"]
        self.state_map = {int(s): labels[i] for i, s in enumerate(sorted_states)}

        counts = feat_df["state"].map(self.state_map).value_counts(normalize=True) * 100
        logger.info("HMM fitted. State distribution: %s",
                    {k: f"{v:.1f}%" for k, v in counts.items()})
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_daily_states(
        self,
        feat_df: Optional[pd.DataFrame] = None,
        causal: bool = True,
    ) -> Dict[str, HMMContext]:
        """
        Compute per-date HMMContext objects for every date in feat_df.

        Parameters
        ----------
        feat_df : Preprocessed feature DataFrame.
        causal  : If True, computes look-ahead-free forward-only probabilities
                  using sequence slicing up to date t. If False, runs retrospective
                  Viterbi decoding and sequence smoothing.

        Returns
        -------
        dict mapping ISO date string → HMMContext
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("HMM not fitted. Call fit_from_csv_dir() first.")

        df = feat_df if feat_df is not None else self.feat_df
        if df is None:
            raise RuntimeError("No feature DataFrame available.")

        X = self.scaler.transform(df[FEATURE_COLS].values)

        # Map internal state idx → label for probability columns
        risk_off_idx = next(k for k, v in self.state_map.items() if v == "risk-off")
        risk_on_idx  = next(k for k, v in self.state_map.items() if v == "risk-on")
        rng_idx      = next(k for k, v in self.state_map.items() if v == "range-bound")

        lookup: Dict[str, HMMContext] = {}

        if causal:
            for i, dt in enumerate(df.index):
                dt_str = str(dt.date()) if hasattr(dt, "date") else str(dt)[:10]
                # Slice sequence to only include days 0 to i (look-ahead free)
                X_slice = X[:i+1]
                proba_vector = self.model.predict_proba(X_slice)[-1]
                state_id     = int(np.argmax(proba_vector))
                
                label = self.state_map[state_id]
                p_off = float(proba_vector[risk_off_idx])
                p_on  = float(proba_vector[risk_on_idx])
                p_rng = float(proba_vector[rng_idx])
                corr  = float(df["correlation_density"].iloc[i])

                lookup[dt_str] = HMMContext(
                    market_state      = label,
                    state_probability = float(proba_vector[state_id]),
                    p_risk_off        = round(p_off, 4),
                    p_risk_on         = round(p_on,  4),
                    p_range_bound     = round(p_rng, 4),
                    is_trained        = True,
                    corr_density      = round(corr, 4),
                )
        else:
            hard_states = self.model.predict(X)
            proba       = self.model.predict_proba(X)
            for i, dt in enumerate(df.index):
                dt_str    = str(dt.date()) if hasattr(dt, "date") else str(dt)[:10]
                state_id  = int(hard_states[i])
                label     = self.state_map[state_id]
                p_off     = float(proba[i, risk_off_idx])
                p_on      = float(proba[i, risk_on_idx])
                p_rng     = float(proba[i, rng_idx])
                corr      = float(df["correlation_density"].iloc[i])

                lookup[dt_str] = HMMContext(
                    market_state      = label,
                    state_probability = float(proba[i, state_id]),
                    p_risk_off        = round(p_off, 4),
                    p_risk_on         = round(p_on,  4),
                    p_range_bound     = round(p_rng, 4),
                    is_trained        = True,
                    corr_density      = round(corr, 4),
                )

        logger.info("Generated %d daily HMMContext entries (causal=%s).", len(lookup), causal)
        return lookup

    def get_daily_lookup(self) -> Dict[str, HMMContext]:
        """Convenience: build lookup from self.feat_df (after fit_from_csv_dir)."""
        return self.predict_daily_states(self.feat_df)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, models_dir: Optional[Path] = None) -> None:
        """Save model, scaler, and pre-computed lookup to disk."""
        d = Path(models_dir or MODELS_DIR)
        d.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.model,   d / "hmm_model.pkl")
        joblib.dump(self.scaler,  d / "hmm_scaler.pkl")
        with open(d / "hmm_state_map.json", "w") as f:
            json.dump(self.state_map, f, indent=2)

        # Pre-compute and persist the lookup table
        lookup = self.get_daily_lookup()
        serializable = {
            dt: {
                "market_state":      ctx.market_state,
                "state_probability": ctx.state_probability,
                "p_risk_off":        ctx.p_risk_off,
                "p_risk_on":         ctx.p_risk_on,
                "p_range_bound":     ctx.p_range_bound,
                "corr_density":      ctx.corr_density,
            }
            for dt, ctx in lookup.items()
        }
        with open(d / "hmm_lookup.json", "w") as f:
            json.dump(serializable, f, indent=2)

        logger.info("HMM artifacts saved to %s", d)

    @classmethod
    def load(cls, models_dir: Optional[Path] = None) -> "HMMMarketRegimeDetector":
        """Load a previously saved detector from disk."""
        d = Path(models_dir or MODELS_DIR)
        detector = cls()
        detector.model  = joblib.load(d / "hmm_model.pkl")
        detector.scaler = joblib.load(d / "hmm_scaler.pkl")
        with open(d / "hmm_state_map.json") as f:
            detector.state_map = {int(k): v for k, v in json.load(f).items()}
        logger.info("HMM artifacts loaded from %s", d)
        return detector


# ── Lookup loader (lightweight, no model object needed) ───────────────────────

def load_hmm_lookup(models_dir: Optional[Path] = None) -> Dict[str, HMMContext]:
    """
    Load the pre-computed daily lookup JSON and return a dict of HMMContext.
    Fast path for train_forecast_model.py — no need to reload the full model.
    Returns empty dict (passthrough mode) if lookup file doesn't exist.
    """
    path = Path(models_dir or MODELS_DIR) / "hmm_lookup.json"
    if not path.exists():
        logger.warning("HMM lookup not found at %s — running in passthrough mode.", path)
        return {}

    with open(path) as f:
        raw = json.load(f)

    lookup: Dict[str, HMMContext] = {}
    for dt_str, v in raw.items():
        lookup[dt_str] = HMMContext(
            market_state      = v.get("market_state", "range-bound"),
            state_probability = v.get("state_probability", 0.0),
            p_risk_off        = v.get("p_risk_off", 0.0),
            p_risk_on         = v.get("p_risk_on",  0.0),
            p_range_bound     = v.get("p_range_bound", 0.0),
            is_trained        = True,
            corr_density      = v.get("corr_density", 0.0),
        )

    logger.info("HMM lookup loaded: %d dates.", len(lookup))
    return lookup


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    csv_dir = sys.argv[1] if len(sys.argv) > 1 else \
              "Data NSE500 26Feb24 without outstanding shares"

    print(f"\nTraining HMM on universe from: {csv_dir}")
    detector = HMMMarketRegimeDetector()
    detector.fit_from_csv_dir(csv_dir)
    detector.save()

    lookup = detector.get_daily_lookup()
    dates  = sorted(lookup.keys())
    print(f"\nSample of last 10 trading days:")
    for dt in dates[-10:]:
        ctx = lookup[dt]
        print(f"  {dt}  {ctx.market_state:<12}  "
              f"P(off)={ctx.p_risk_off:.2f}  "
              f"P(on)={ctx.p_risk_on:.2f}  "
              f"corr={ctx.corr_density:.3f}")

    print(f"\nArtifacts saved to models/hmm/")
