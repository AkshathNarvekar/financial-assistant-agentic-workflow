"""Confidence calibration - turning a stated confidence into a real probability.

This module is the answer to the question a panel will and should ask:
"your agent says 80% confident - 80% of what?"

Until a calibrator is fitted, `SwarmConsensusOutput.is_calibrated` is False and
the whole system is required to describe its confidence as an uncalibrated
self-assessment. Once `mirofish backtest` has run over the 20-year history, a
mapping is fitted from stated confidence to realised accuracy and persisted; from
then on the decision layer uses the calibrated value.

Two methods are provided:
  * Platt scaling  - logistic fit, 2 parameters, stable on small samples
  * Isotonic       - non-parametric monotone fit, better on large samples

Neither invents skill. If the system is right 55% of the time when it says 90%,
calibration will faithfully map 0.90 -> ~0.55, which is exactly the point.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

CALIBRATOR_FILENAME = "calibration_model.json"


@dataclass
class Calibrator:
    """A fitted mapping from raw confidence to calibrated probability."""

    name: str
    method: str
    params: dict[str, Any] = field(default_factory=dict)
    n_samples: int = 0
    fitted_at: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)

    def transform(self, raw: float) -> float:
        raw = min(max(float(raw), 0.0), 1.0)
        if self.method == "platt":
            a = float(self.params.get("a", 1.0))
            b = float(self.params.get("b", 0.0))
            z = a * raw + b
            z = min(max(z, -30.0), 30.0)
            return 1.0 / (1.0 + math.exp(-z))
        if self.method == "isotonic":
            xs: list[float] = self.params.get("x", [])
            ys: list[float] = self.params.get("y", [])
            if not xs:
                return raw
            if raw <= xs[0]:
                return ys[0]
            if raw >= xs[-1]:
                return ys[-1]
            for i in range(1, len(xs)):
                if raw <= xs[i]:
                    span = xs[i] - xs[i - 1]
                    if span == 0:
                        return ys[i]
                    w = (raw - xs[i - 1]) / span
                    return ys[i - 1] + w * (ys[i] - ys[i - 1])
            return ys[-1]
        return raw

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "method": self.method,
            "params": self.params,
            "n_samples": self.n_samples,
            "fitted_at": self.fitted_at,
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibrator":
        return cls(
            name=data.get("name", "unknown"),
            method=data.get("method", "identity"),
            params=data.get("params", {}),
            n_samples=int(data.get("n_samples", 0)),
            fitted_at=data.get("fitted_at", ""),
            metrics=data.get("metrics", {}),
        )


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------
def fit_platt(confidences: Sequence[float], outcomes: Sequence[int]) -> Calibrator:
    """Logistic regression of outcome on raw confidence, via gradient descent.

    Implemented directly rather than pulling in scikit-learn: two parameters,
    a few hundred samples, and one fewer heavy dependency to justify.
    """
    from datetime import datetime, timezone

    a, b = 1.0, 0.0
    lr = 0.5
    n = len(confidences)

    for _ in range(3000):
        grad_a = grad_b = 0.0
        for x, y in zip(confidences, outcomes, strict=True):
            z = min(max(a * x + b, -30.0), 30.0)
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - y
            grad_a += err * x
            grad_b += err
        a -= lr * grad_a / n
        b -= lr * grad_b / n

    return Calibrator(
        name="platt_v1",
        method="platt",
        params={"a": round(a, 6), "b": round(b, 6)},
        n_samples=n,
        fitted_at=datetime.now(timezone.utc).isoformat(),
    )


def fit_isotonic(
    confidences: Sequence[float], outcomes: Sequence[int], bins: int = 10
) -> Calibrator:
    """Binned isotonic fit with pool-adjacent-violators to enforce monotonicity."""
    from datetime import datetime, timezone

    pairs = sorted(zip(confidences, outcomes, strict=True))
    if not pairs:
        return identity_calibrator()

    size = max(len(pairs) // bins, 1)
    xs: list[float] = []
    ys: list[float] = []
    for i in range(0, len(pairs), size):
        chunk = pairs[i : i + size]
        if not chunk:
            continue
        xs.append(sum(p for p, _ in chunk) / len(chunk))
        ys.append(sum(o for _, o in chunk) / len(chunk))

    # Pool adjacent violators: calibration must be non-decreasing.
    changed = True
    while changed:
        changed = False
        for i in range(len(ys) - 1):
            if ys[i] > ys[i + 1]:
                pooled = (ys[i] + ys[i + 1]) / 2.0
                ys[i] = ys[i + 1] = pooled
                changed = True

    return Calibrator(
        name="isotonic_v1",
        method="isotonic",
        params={"x": [round(v, 5) for v in xs], "y": [round(v, 5) for v in ys]},
        n_samples=len(pairs),
        fitted_at=datetime.now(timezone.utc).isoformat(),
    )


def identity_calibrator() -> Calibrator:
    return Calibrator(name="identity", method="identity", params={})


def fit_best(
    confidences: Sequence[float], outcomes: Sequence[int], min_samples: int = 60
) -> Calibrator | None:
    """Fit both methods, keep whichever lowers Brier score more on the data.

    Returns None below `min_samples`: a calibration model fitted on 20 forecasts
    is itself uncalibrated, and shipping one would defeat the purpose.
    """
    from mirofish.backtest.metrics import brier_score, expected_calibration_error

    n = len(confidences)
    if n < min_samples:
        log.warning(
            "only %d samples (need >= %d); refusing to fit a calibration model",
            n, min_samples,
        )
        return None

    candidates = [fit_platt(confidences, outcomes), fit_isotonic(confidences, outcomes)]
    baseline = brier_score(confidences, outcomes)

    best: Calibrator | None = None
    best_brier = baseline

    for cal in candidates:
        mapped = [cal.transform(c) for c in confidences]
        score = brier_score(mapped, outcomes)
        cal.metrics = {
            "brier_before": round(baseline, 5),
            "brier_after": round(score, 5),
            "ece_before": round(expected_calibration_error(confidences, outcomes), 5),
            "ece_after": round(expected_calibration_error(mapped, outcomes), 5),
        }
        if score < best_brier:
            best_brier = score
            best = cal

    if best is None:
        log.warning(
            "no calibration method improved on the raw confidences "
            "(baseline Brier %.4f); leaving the system uncalibrated", baseline
        )
    else:
        log.info(
            "fitted %s on %d samples: Brier %.4f -> %.4f",
            best.name, n, baseline, best_brier,
        )
    return best


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------
def calibrator_path(config: Any = None) -> Path:
    from mirofish.core.config import get_config

    cfg = config or get_config()
    return cfg.path("storage.processed_dir", "./data/processed") / CALIBRATOR_FILENAME


def save_calibrator(calibrator: Calibrator, config: Any = None) -> Path:
    path = calibrator_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibrator.to_dict(), indent=2), encoding="utf-8")
    log.info("calibration model saved -> %s", path)
    return path


def load_calibrator(config: Any = None) -> Calibrator | None:
    """Returns None when no model has been fitted - callers must handle that."""
    path = calibrator_path(config)
    if not path.exists():
        return None
    try:
        return Calibrator.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("could not load calibration model at %s: %s", path, exc)
        return None
