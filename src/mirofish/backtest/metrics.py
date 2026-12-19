"""Scoring metrics for forecast quality.

Accuracy alone is a poor measure for this system: a model that says BULLISH every
day in a bull market scores well and has learned nothing. These metrics separate
*being right* from *knowing how right you are*.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def brier_score(probabilities: Sequence[float], outcomes: Sequence[int]) -> float:
    """Mean squared error between stated probability and binary outcome.

    Lower is better. 0.25 is what you get by always saying 50%. A model whose
    Brier score is worse than 0.25 is actively misleading.
    """
    if not probabilities or len(probabilities) != len(outcomes):
        raise ValueError("probabilities and outcomes must be the same non-zero length")
    return sum((p - o) ** 2 for p, o in zip(probabilities, outcomes, strict=True)) / len(outcomes)


def brier_skill_score(probabilities: Sequence[float], outcomes: Sequence[int]) -> float:
    """Brier score relative to the base-rate forecast. Positive = genuine skill."""
    base_rate = sum(outcomes) / len(outcomes)
    reference = sum((base_rate - o) ** 2 for o in outcomes) / len(outcomes)
    if reference == 0:
        return 0.0
    return 1.0 - brier_score(probabilities, outcomes) / reference


def log_loss(probabilities: Sequence[float], outcomes: Sequence[int], eps: float = 1e-9) -> float:
    """Punishes confident wrong answers much harder than Brier does."""
    total = 0.0
    for p, o in zip(probabilities, outcomes, strict=True):
        p = min(max(p, eps), 1.0 - eps)
        total += -(o * math.log(p) + (1 - o) * math.log(1.0 - p))
    return total / len(outcomes)


def reliability_curve(
    probabilities: Sequence[float], outcomes: Sequence[int], bins: int = 10
) -> list[dict[str, float]]:
    """Bucket forecasts by stated confidence and measure realised frequency.

    This is the single most important diagnostic in the project. If the system
    says 80% and is right 55% of the time, that gap is visible here and nowhere
    else.
    """
    buckets: list[dict[str, float]] = []
    for i in range(bins):
        low, high = i / bins, (i + 1) / bins
        idx = [
            j for j, p in enumerate(probabilities)
            if (low <= p < high) or (i == bins - 1 and p == 1.0)
        ]
        if not idx:
            continue
        mean_p = sum(probabilities[j] for j in idx) / len(idx)
        realised = sum(outcomes[j] for j in idx) / len(idx)
        buckets.append(
            {
                "bin_low": round(low, 3),
                "bin_high": round(high, 3),
                "n": len(idx),
                "mean_predicted": round(mean_p, 4),
                "realised_frequency": round(realised, 4),
                "gap": round(mean_p - realised, 4),
            }
        )
    return buckets


def expected_calibration_error(
    probabilities: Sequence[float], outcomes: Sequence[int], bins: int = 10
) -> float:
    """Sample-weighted mean absolute gap between stated and realised. 0 is perfect."""
    curve = reliability_curve(probabilities, outcomes, bins)
    n = len(probabilities)
    if not curve or n == 0:
        return 0.0
    return sum(b["n"] * abs(b["gap"]) for b in curve) / n


def directional_accuracy(predicted: Sequence[float], actual: Sequence[float]) -> float:
    """Fraction of times the sign was right, ignoring flat actual moves."""
    hits = 0
    counted = 0
    for p, a in zip(predicted, actual, strict=True):
        if a == 0:
            continue
        counted += 1
        if (p > 0 and a > 0) or (p < 0 and a < 0):
            hits += 1
    return hits / counted if counted else 0.0


def hit_rate_by_confidence(
    confidences: Sequence[float],
    correct: Sequence[int],
    thresholds: Sequence[float] = (0.5, 0.6, 0.7, 0.8),
) -> list[dict[str, float]]:
    """Does accuracy actually rise with stated confidence? It often does not."""
    rows: list[dict[str, float]] = []
    for t in thresholds:
        idx = [i for i, c in enumerate(confidences) if c >= t]
        if not idx:
            continue
        rows.append(
            {
                "threshold": t,
                "n": len(idx),
                "hit_rate": round(sum(correct[i] for i in idx) / len(idx), 4),
                "mean_confidence": round(sum(confidences[i] for i in idx) / len(idx), 4),
            }
        )
    return rows


def summarise_forecasts(
    confidences: Sequence[float],
    correct: Sequence[int],
    predicted_moves: Sequence[float] | None = None,
    actual_moves: Sequence[float] | None = None,
) -> dict[str, object]:
    """Everything the validation report needs, in one call."""
    out: dict[str, object] = {
        "n": len(confidences),
        "accuracy": round(sum(correct) / len(correct), 4) if correct else 0.0,
        "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        "brier_score": round(brier_score(confidences, correct), 4),
        "brier_skill_score": round(brier_skill_score(confidences, correct), 4),
        "log_loss": round(log_loss(confidences, correct), 4),
        "expected_calibration_error": round(
            expected_calibration_error(confidences, correct), 4
        ),
        "reliability_curve": reliability_curve(confidences, correct),
        "hit_rate_by_confidence": hit_rate_by_confidence(confidences, correct),
    }
    # The headline diagnostic: does the system know what it knows?
    out["overconfidence_gap"] = round(
        float(out["mean_confidence"]) - float(out["accuracy"]), 4
    )
    if predicted_moves and actual_moves:
        out["directional_accuracy"] = round(
            directional_accuracy(predicted_moves, actual_moves), 4
        )
    return out


# ---------------------------------------------------------------------------
# Naive baselines
#
# Any directional claim needs something simple to beat. Two are used here:
#   * 12-month momentum: trailing 252-session benchmark return > 0 means "up".
#   * Always-up: the base rate of up-moves (an index that drifts upward makes
#     this surprisingly hard to beat).
# ---------------------------------------------------------------------------
def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Binomial (Wilson) confidence interval for a proportion. Assumes iid."""
    if n <= 0:
        return (0.0, 1.0)
    p = hits / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_block_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    block_len: int = 1,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """CI for mean(a) - mean(b) with a moving-block bootstrap.

    Forecasts made every few sessions over a multi-week horizon overlap, so their
    outcomes are positively dependent and an iid interval is too narrow. Resampling
    contiguous blocks of at least the overlap length preserves that dependence.
    Also returns the naive iid (Wald) interval for comparison.
    """
    if len(a) != len(b) or not a:
        raise ValueError("a and b must be the same non-zero length")
    n = len(a)
    d = [x - y for x, y in zip(a, b, strict=True)]
    mean_d = sum(d) / n

    var = sum((x - mean_d) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)
    naive = (mean_d - 1.96 * se, mean_d + 1.96 * se)

    block_len = max(1, min(block_len, n))
    rng = random.Random(seed)
    n_blocks = math.ceil(n / block_len)
    last_start = n - block_len
    means: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        count = 0
        for _ in range(n_blocks):
            start = rng.randint(0, last_start)
            chunk = d[start:start + block_len]
            total += sum(chunk)
            count += len(chunk)
        means.append(total / count)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return {
        "diff": mean_d, "ci_low": lo, "ci_high": hi,
        "naive_ci_low": naive[0], "naive_ci_high": naive[1],
        "block_len": block_len, "n": n,
    }


def _expanding_p(
    outcomes: Sequence[int], groups: Sequence[int], k: int, group: int, lag: int,
    min_n: int = 20,
) -> float:
    """Past-only smoothed frequency of outcome==1 within `group`, for sample k.

    Only samples at index <= k - lag are used, because later ones have horizons
    that had not finished at sample k's as-of date. Returns 0.5 until `min_n`
    samples exist.
    """
    upto = k - lag + 1
    if upto <= 0:
        return 0.5
    idx = [j for j in range(upto) if groups[j] == group]
    if len(idx) < min_n:
        return 0.5
    ones = sum(outcomes[j] for j in idx)
    return (ones + 1.0) / (len(idx) + 2.0)


def momentum_sign(momentum_12m_pct: float | None) -> int | None:
    """Naive baseline call: +1 (up) if trailing 12-month return > 0, else -1."""
    if momentum_12m_pct is None:
        return None
    return 1 if momentum_12m_pct > 0 else -1


def _verdict_vs(
    name: str, acc: dict[str, float], brier: dict[str, float],
    acc_mf: float, acc_other: float, n: int,
) -> str:
    if n < 30:
        return f"Too few directional calls ({n}) to compare against {name}."
    pct = f"{acc_mf:.1%} vs {acc_other:.1%}"
    if acc["ci_low"] > 0 and brier["ci_high"] < 0:
        return (
            f"Beats {name} on this sample ({pct}; accuracy-difference CI "
            f"[{acc['ci_low']:+.3f}, {acc['ci_high']:+.3f}], Brier lower). "
            f"Overlapping horizons mean this is weaker evidence than it looks."
        )
    if acc["diff"] <= 0:
        why = "its accuracy is no higher"
    elif acc["ci_low"] <= 0:
        why = (f"the accuracy gap is within noise (CI [{acc['ci_low']:+.3f}, "
               f"{acc['ci_high']:+.3f}] includes zero)")
    else:
        why = "its Brier score is not clearly better"
    return f"Does not beat {name} ({pct}): {why}."


def compare_to_baselines(
    scores: Sequence[float],
    confidences: Sequence[float],
    momentum_pct: Sequence[float | None],
    realised_pct: Sequence[float],
    lag: int = 1,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, object]:
    """Score a directional forecaster against naive baselines.

    Inputs are parallel sequences in time order: the forecaster's signed score,
    its stated confidence, the trailing 12-month benchmark return at the forecast
    date, and the realised forward return. `lag` is how many consecutive samples
    share an unfinished horizon (ceil(horizon / step)); it drives both the
    past-only baseline probabilities and the bootstrap block length.

    Evaluated only where the forecaster made a directional call (score != 0), on
    the same dates for every method. The 'up' event is realised return > 0.
    """
    rows = []
    for sc, cf, mom, rl in zip(scores, confidences, momentum_pct, realised_pct, strict=True):
        if sc == 0 or mom is None or rl == 0:
            continue
        rows.append((sc, cf, momentum_sign(mom), rl))
    n_total = len(scores)
    n = len(rows)
    if n == 0:
        return {"n_total": n_total, "n_calls": 0,
                "verdict": "No directional calls to compare against baselines."}

    up = [1 if r[3] > 0 else 0 for r in rows]
    mf_call = [1 if r[0] > 0 else -1 for r in rows]
    mom_call = [r[2] for r in rows]
    mf_hit = [1.0 if (c > 0) == bool(u) else 0.0 for c, u in zip(mf_call, up, strict=True)]
    mom_hit = [1.0 if (c > 0) == bool(u) else 0.0 for c, u in zip(mom_call, up, strict=True)]
    up_hit = [float(u) for u in up]

    # Probabilities of 'up' for Brier scoring.
    p_mf = [r[1] if r[0] > 0 else 1.0 - r[1] for r in rows]
    mom_group = [1 if c > 0 else 0 for c in mom_call]
    p_mom = [_expanding_p(up, mom_group, k, mom_group[k], lag) for k in range(n)]
    p_base = [_expanding_p(up, [0] * n, k, 0, lag) for k in range(n)]

    def sq(p: Sequence[float]) -> list[float]:
        return [(pi - ui) ** 2 for pi, ui in zip(p, up, strict=True)]

    b_mf, b_mom, b_base = sq(p_mf), sq(p_mom), sq(p_base)
    block = max(1, 2 * lag)

    acc_vs_mom = paired_block_bootstrap_ci(mf_hit, mom_hit, block, n_boot, seed)
    acc_vs_up = paired_block_bootstrap_ci(mf_hit, up_hit, block, n_boot, seed)
    brier_vs_mom = paired_block_bootstrap_ci(b_mf, b_mom, block, n_boot, seed)
    brier_vs_up = paired_block_bootstrap_ci(b_mf, b_base, block, n_boot, seed)

    acc = {k: sum(v) / n for k, v in
           (("mirofish", mf_hit), ("momentum_12m", mom_hit), ("always_up", up_hit))}
    brier = {k: sum(v) / n for k, v in
             (("mirofish", b_mf), ("momentum_12m", b_mom), ("always_up", b_base))}
    wilson = wilson_interval(int(sum(mf_hit)), n)

    verdict_mom = _verdict_vs("12-month momentum", acc_vs_mom, brier_vs_mom,
                              acc["mirofish"], acc["momentum_12m"], n)
    verdict_up = _verdict_vs("the always-up base rate", acc_vs_up, brier_vs_up,
                             acc["mirofish"], acc["always_up"], n)

    def rnd(d: dict[str, float]) -> dict[str, float]:
        return {k: round(v, 4) for k, v in d.items()}

    return {
        "n_total": n_total,
        "n_calls": n,
        "coverage": round(n / n_total, 4) if n_total else 0.0,
        "up_base_rate": round(sum(up) / n, 4),
        "accuracy": rnd(acc),
        "brier_p_up": rnd(brier),
        "mirofish_accuracy_wilson_ci": [round(wilson[0], 4), round(wilson[1], 4)],
        "accuracy_diff_vs_momentum": rnd(acc_vs_mom),
        "accuracy_diff_vs_always_up": rnd(acc_vs_up),
        "brier_diff_vs_momentum": rnd(brier_vs_mom),
        "brier_diff_vs_always_up": rnd(brier_vs_up),
        "overlap": {
            "samples_sharing_a_horizon": lag,
            "bootstrap_block_length": block,
            "effective_n_approx": round(n / max(lag, 1), 1),
            "note": (
                "Forecasts overlap, so outcomes are positively dependent. The "
                "block-bootstrap interval accounts for this approximately; the "
                "naive iid interval (naive_ci_*) is too narrow and is shown for "
                "contrast only."
            ),
        },
        "verdict": verdict_mom,
        "verdict_vs_always_up": verdict_up,
    }
