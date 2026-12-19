"""Reproducible backtest scorecard: MiroFish rule path vs two naive baselines.

Pure computation. Nothing here touches the network, an LLM, the calibration
model, or `data/`. Given the same price series it always returns the same
numbers (the block bootstrap uses a fixed seed).

The comparison is the one `compare_to_baselines` already implements; this module
runs the walk-forward loop without its reporting side effects (no calibrator is
fitted or saved) and reshapes the result into a small, UI-friendly document.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from mirofish.contracts.market import SymbolSeries

ROW_NAMES = {
    "mirofish": "MiroFish rule path",
    "momentum_12m": "12-month momentum",
    "always_up": "Always up",
}

NOTES = [
    "Overlapping horizons: forecasts are made every few sessions over a multi-week "
    "horizon, so outcomes are correlated. The effective number of independent "
    "samples is far smaller than the number of calls, and the block bootstrap only "
    "approximately corrects for this.",
    "Index only: this scores the benchmark index, not individual stocks or sectors.",
    "Deterministic rule path only: the LLM agents were not invoked, so the LLM's "
    "marginal value is unmeasured.",
    "No transaction costs, slippage or taxes are modelled.",
    "Confidence is uncalibrated: Brier scores use the raw stated confidence, and "
    "no calibrator was fitted for this scorecard.",
]


class _NoConfig:
    """Stand-in config: the forecasting loop needs none, and this keeps it from
    loading settings or touching disk."""


def _pp(x: float) -> float:
    return round(x * 100.0, 2)


def _compare(name: str, ci: dict[str, float], brier_ci: dict[str, float]) -> str:
    lo, hi, diff = _pp(ci["ci_low"]), _pp(ci["ci_high"]), _pp(ci["diff"])
    if brier_ci["ci_high"] < 0:
        brier_txt = "its Brier score is clearly lower"
    elif brier_ci["ci_low"] > 0:
        brier_txt = "its Brier score is clearly higher"
    else:
        brier_txt = "the Brier difference is within noise"
    if lo > 0:
        head = f"MiroFish beats {name}"
    elif hi < 0:
        head = f"MiroFish does not beat {name}; it is worse"
    elif diff > 0:
        head = (f"MiroFish is nominally ahead of {name} but the gap is within noise, "
                f"so it has not shown it beats it")
    else:
        head = f"MiroFish does not beat {name}; the gap is within noise"
    return (f"{head} (accuracy difference {diff:+.1f}pp, 95% CI "
            f"{lo:+.1f} to {hi:+.1f}; {brier_txt}).")


def build_scorecard(
    series: SymbolSeries,
    start: date,
    end: date,
    horizon_days: int = 21,
    step_days: int = 5,
    min_history: int = 260,
    config: Any = None,
    n_boot: int = 2000,
    seed: int = 0,
    generated_on: date | None = None,
    benchmark: str | None = None,
) -> dict[str, Any]:
    """Run the deterministic walk-forward over `series` and score it."""
    from mirofish.backtest.metrics import compare_to_baselines
    from mirofish.backtest.walk_forward import WalkForwardBacktest

    bt = WalkForwardBacktest(
        config=config if config is not None else _NoConfig(), horizon_days=horizon_days
    )
    forecasts = bt.forecasts_from_series(
        series, start, end, step_days=step_days, min_history=min_history
    )
    scored = [f for f in forecasts if f.correct is not None]
    if not scored:
        raise ValueError("no scoreable forecasts produced")

    lag = max(1, -(-horizon_days // max(1, step_days)))
    cmp = compare_to_baselines(
        [f.direction_score for f in scored],
        [f.confidence for f in scored],
        [f.momentum_12m_pct for f in scored],
        [f.realised_move_pct or 0.0 for f in scored],
        lag=lag, n_boot=n_boot, seed=seed,
    )
    if not cmp.get("n_calls"):
        raise ValueError(str(cmp.get("verdict", "no directional calls")))

    acc, brier = cmp["accuracy"], cmp["brier_p_up"]
    rows = [
        {"name": ROW_NAMES[k], "accuracy": acc[k], "brier": brier[k]}
        for k in ("mirofish", "momentum_12m", "always_up")
    ]

    def block(key: str) -> dict[str, float]:
        d = cmp[f"accuracy_diff_vs_{key}"]
        return {"diff_pp": _pp(d["diff"]), "ci_low": _pp(d["ci_low"]),
                "ci_high": _pp(d["ci_high"])}

    verdict = (
        _compare("12-month momentum", cmp["accuracy_diff_vs_momentum"],
                 cmp["brier_diff_vs_momentum"])
        + " "
        + _compare("the always-up base rate", cmp["accuracy_diff_vs_always_up"],
                   cmp["brier_diff_vs_always_up"])
        + " With this few independent samples, treat all of it as weak evidence."
    )

    return {
        "generated_on": (generated_on or date.today()).isoformat(),
        "benchmark": benchmark or series.symbol,
        "period": {"start": scored[0].as_of, "end": scored[-1].as_of},
        "horizon_days": horizon_days,
        "n_calls": cmp["n_calls"],
        "n_effective": cmp["overlap"]["effective_n_approx"],
        "rows": rows,
        "vs_momentum": block("momentum"),
        "vs_always_up": block("always_up"),
        "verdict": verdict,
        "notes": list(NOTES),
    }
