"""Pre-registered validation of the event-impact ranking (docs/implementation_plan.md).

The original protocol was fixed BEFORE any result was looked at. Two amendments were made
AFTER seeing the first result (a 149-event run); both make the test STRICTER, never looser,
and are recorded in the report (`protocol_amendments`, `legacy_rule_passed`).

Method, headline = FORWARD-CHAINED (amendment 2)
  For each catalogue event E (all types) and each horizon h in {5, 21} sessions:
    * Training events are only events EARLIER than E: events with usable prices whose T0 is
      more than ``PURGE`` = 21 sessions BEFORE E's T0. Nothing later than E, and nothing
      within 21 sessions of E, is ever used (no look-ahead, no window overlap). The earliest
      events therefore have no training set and are not evaluated.
    * Fallback order: same event type if it leaves at least ``MIN_TRAIN`` = 3 training
      events; else all event types if at least 3; else "market" (no ranking is possible,
      the event is skipped and counted).
    * Prediction = the engine's own estimate: per-stock and per-sector median of
      Nifty-relative return over the training events, shrunk stock -> sector -> market
      (impact.shrinkage, K = 5).
    * Target = realised stock (or equal-weight sector average) return minus Nifty
      return over the same horizon after E's close.
  An event is evaluated at (h) only if at least ``MIN_STOCKS`` = 30 stocks have a
  realised return, a 12-month momentum value and a prediction, so every method is
  scored on the same stocks and the same events.

  The ORIGINAL scheme, leave-one-event-out (LOEO: train on every other event more than
  21 sessions away, including later ones), is kept only as the additive
  ``exploratory_loeo`` block: it lets the model see the future of the held-out event.

Metrics (per event, then averaged over events: the event is the unit of analysis)
  stock_spearman   Spearman rank correlation, predicted vs realised, across stocks
  sector_spearman  same across sectors (needs >= 5 valid sectors)
  sector_hit_rate  share of sectors whose predicted sign equals the realised sign
  quintile_spread  mean realised return of the top-predicted fifth minus the bottom fifth

Baselines (same events, same stocks)
  stock_momentum   rank by 12-month (252 session) stock return before T0
  sector_momentum  rank / sign by equal-weight 12-month sector return minus the
                   universe average
  shuffle          1,000 random permutations of the model's predictions

Uncertainty: bootstrap over events (``N_BOOT`` = 2,000 resamples, 95% percentile
interval), fixed seed. Rows with fewer than 3 events carry no interval.

Headline: all event types pooled, horizon 21, ``stock_spearman``.
Decision rule (amendment 1, tightened after seeing a pass by 0.002): verdict "useful"
only if ALL of: the model's own CI excludes zero; its mean beats the stock-momentum
mean on the same events; AND the paired model-minus-momentum CI excludes zero (lower
bound above 0). Otherwise "no evidence of skill". The original rule lacked the third
condition; the result under that original rule is kept as ``legacy_rule_passed``.
Per-type and per-horizon rows are reported in full, never selected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mirofish.impact.loader import PricePanel
from mirofish.impact.shrinkage import K_PRIOR, shrink_estimates
from mirofish.impact.study import (
    EventWindow,
    HORIZONS,
    MIN_SECTOR_MEMBERS,
    column_stats,
    compute_event_returns,
    _field,
    _type_value,
    select_events,
)

SEED = 20261029
N_PERM = 1000
N_BOOT = 2000
PURGE = 21
MIN_TRAIN = 3
MIN_STOCKS = 30
MIN_SECTORS = 5
MOMENTUM_WINDOW = 252
VAL_HORIZONS = (5, 21)
SCHEMES = ("forward", "loeo")
HEADLINE = {"scope": "ALL", "horizon": 21, "metric": "stock_spearman"}
STOCK_METRICS = ("stock_spearman", "quintile_spread")
SECTOR_METRICS = ("sector_spearman", "sector_hit_rate")
ALL_METRICS = STOCK_METRICS + SECTOR_METRICS


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def training_set(
    e: int, t0: Sequence[int], types: Sequence[str], ok: Sequence[bool],
    purge: int = PURGE, min_train: int = MIN_TRAIN,
    directions: Sequence[str | None] | None = None,
    scheme: str = "loeo",
) -> tuple[list[int], str]:
    """Training indices for event ``e`` and the tier used.

    ``ok[j]`` says event j has usable prices at the horizon.

    ``scheme="loeo"`` (leave-one-event-out): events with ``abs(t0[j] - t0[e]) <= purge``
    sessions (and e itself) are excluded; later events may train. Exploratory only.
    ``scheme="forward"`` (the headline): only events with ``t0[e] - t0[j] > purge``, i.e.
    strictly earlier than e by more than the purge. Nothing later than e is ever used.

    ``directions`` is used only by the EXPLORATORY run: when event e has a direction
    other than NONE and at least ``min_train`` same-type same-direction events remain,
    those are used (tier ``same_type_direction``). The headline never passes it.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    if scheme == "forward":
        cand = [
            j for j in range(len(t0))
            if j != e and ok[j] and int(t0[e]) - int(t0[j]) > purge
        ]
    else:
        cand = [
            j for j in range(len(t0))
            if j != e and ok[j] and abs(int(t0[j]) - int(t0[e])) > purge
        ]
    same = [j for j in cand if types[j] == types[e]]
    if directions is not None and directions[e] not in (None, "NONE"):
        same_dir = [j for j in same if directions[j] == directions[e]]
        if len(same_dir) >= min_train:
            return same_dir, "same_type_direction"
    if len(same) >= min_train:
        return same, "same_type"
    if len(cand) >= min_train:
        return cand, "all_types"
    return [], "market"


def _rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float("nan") if d == 0 else float((x * y).sum() / d)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_rank(np.asarray(a, float)), _rank(np.asarray(b, float)))


def quintile_spread(pred: np.ndarray, real: np.ndarray) -> float:
    """Mean realised return of the top fifth by prediction minus the bottom fifth."""
    k = max(1, len(pred) // 5)
    order = np.argsort(pred, kind="stable")
    return float(real[order[-k:]].mean() - real[order[:k]].mean())


def sign_hit_rate(pred: np.ndarray, real: np.ndarray) -> float:
    m = (pred != 0) & (real != 0)
    if not m.any():
        return float("nan")
    return float((np.sign(pred[m]) == np.sign(real[m])).mean())


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float] | None:
    """95% percentile interval of the mean, resampling EVENTS. None if fewer than 3."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    return bootstrap_ci(np.asarray(a, float) - np.asarray(b, float), n_boot, seed)


# ---------------------------------------------------------------------------
# Panel -> matrices
# ---------------------------------------------------------------------------
@dataclass
class Prepared:
    windows: list[EventWindow]
    types: list[str]
    t0: np.ndarray
    horizons: tuple[int, ...]
    stock_rel: np.ndarray       # (E, H, N)
    sector_rel: np.ndarray      # (E, H, S)
    bench: np.ndarray           # (E, H)
    mom_stock: np.ndarray       # (E, N)
    mom_sector: np.ndarray      # (E, S)
    sector_idx: np.ndarray
    n_sectors: int
    directions: list[str | None] = field(default_factory=list)


def momentum_matrices(panel: PricePanel, windows: Sequence[EventWindow]) -> tuple[np.ndarray, np.ndarray]:
    E, N, S = len(windows), len(panel.symbols), len(panel.sectors)
    mom = np.full((E, N), np.nan)
    for e, w in enumerate(windows):
        t0 = w.base_idx
        if t0 - MOMENTUM_WINDOW < 0:
            continue
        c0, c1 = panel.close[t0], panel.close[t0 - MOMENTUM_WINDOW]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = c0 / c1 - 1.0
        clean = (panel.jump_cum[t0] - panel.jump_cum[t0 - MOMENTUM_WINDOW]) == 0
        ok = np.isfinite(r) & clean & (c1 > 0)
        mom[e, ok] = r[ok]
    msec = np.full((E, S), np.nan)
    for e in range(E):
        if not np.isfinite(mom[e]).any():
            continue
        univ = np.nanmean(mom[e])
        for s in range(S):
            vals = mom[e, panel.sector_idx == s]
            vals = vals[np.isfinite(vals)]
            if len(vals) >= MIN_SECTOR_MEMBERS:
                msec[e, s] = vals.mean() - univ
    return mom, msec


def prepare(panel: PricePanel, catalogue: Sequence[Any], horizons: Sequence[int] = HORIZONS) -> tuple[Prepared, dict[str, int]]:
    windows: list[EventWindow] = []
    types: list[str] = []
    dropped = {"not_realised": 0, "no_benchmark_history": 0}
    kinds = sorted({_type_value(_field(ev, "event_type")) for ev in catalogue})
    for kind in kinds:
        w, d = select_events(panel.dates, catalogue, kind, None, None, max(horizons))
        windows += w
        types += [kind] * len(w)
        for k, v in d.items():
            dropped[k] = dropped.get(k, 0) + v
    order = sorted(range(len(windows)), key=lambda i: (windows[i].base_idx, windows[i].event_id))
    windows = [windows[i] for i in order]
    types = [types[i] for i in order]
    ret = compute_event_returns(panel, windows, horizons)
    mom, msec = momentum_matrices(panel, windows)
    prep = Prepared(
        windows, types, np.array([w.base_idx for w in windows], dtype=int), tuple(horizons),
        ret.stock_rel, ret.sector_rel, ret.bench, mom, msec, panel.sector_idx, len(panel.sectors),
        [w.direction for w in windows],
    )
    return prep, dropped


# ---------------------------------------------------------------------------
# LOEO evaluation
# ---------------------------------------------------------------------------
def predict(prep: Prepared, train: Sequence[int], hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Engine estimate from training events: (stock estimates, sector estimates)."""
    ss = column_stats(prep.stock_rel[list(train), hi, :])
    sc = column_stats(prep.sector_rel[list(train), hi, :])
    sh = shrink_estimates(ss.median, ss.n, prep.sector_idx, sc.median, sc.n, K_PRIOR)
    return sh["estimate"], sh["sector_estimate"]


@dataclass
class EventEval:
    e: int
    hi: int
    tier: str
    pred_stock: np.ndarray        # masked
    real_stock: np.ndarray
    mom_stock: np.ndarray
    pred_sec: np.ndarray | None
    real_sec: np.ndarray | None
    mom_sec: np.ndarray | None


def evaluate_setup(
    prep: Prepared, use_direction: bool = False, scheme: str = "forward"
) -> tuple[dict[tuple[int, int], EventEval], dict[str, Any]]:
    """Build the per-(event, horizon) evaluation sets. Returns (evals, diagnostics).

    ``scheme`` is "forward" (headline: train only on earlier events) or "loeo"
    (exploratory: every other event outside the purge, including later ones).
    ``use_direction`` switches on the exploratory same-direction training tier."""
    E = len(prep.windows)
    evals: dict[tuple[int, int], EventEval] = {}
    skipped = {"market_fallback": 0, "too_few_stocks": 0}
    tiers: dict[str, int] = {"same_type": 0, "all_types": 0, "market": 0}
    if use_direction:
        tiers["same_type_direction"] = 0
    for hi, h in enumerate(prep.horizons):
        if h not in VAL_HORIZONS:
            continue
        n_valid = np.isfinite(prep.stock_rel[:, hi, :]).sum(axis=1)
        ok = [bool(np.isfinite(prep.bench[e, hi]) and n_valid[e] >= MIN_STOCKS) for e in range(E)]
        for e in range(E):
            if not ok[e]:
                skipped["too_few_stocks"] += 1
                continue
            train, tier = training_set(
                e, prep.t0, prep.types, ok,
                directions=prep.directions if use_direction else None, scheme=scheme,
            )
            tiers[tier] += 1
            if tier == "market":
                skipped["market_fallback"] += 1
                continue
            p_stock, p_sec = predict(prep, train, hi)
            real = prep.stock_rel[e, hi]
            mask = np.isfinite(real) & np.isfinite(prep.mom_stock[e]) & np.isfinite(p_stock)
            if mask.sum() < MIN_STOCKS:
                skipped["too_few_stocks"] += 1
                continue
            rs = prep.sector_rel[e, hi]
            smask = np.isfinite(rs) & np.isfinite(prep.mom_sector[e]) & np.isfinite(p_sec)
            has_sec = smask.sum() >= MIN_SECTORS
            evals[(e, hi)] = EventEval(
                e, hi, tier, p_stock[mask], real[mask], prep.mom_stock[e][mask],
                p_sec[smask] if has_sec else None, rs[smask] if has_sec else None,
                prep.mom_sector[e][smask] if has_sec else None,
            )
    return evals, {"skipped": skipped, "tiers": tiers}


def event_metrics(ev: EventEval) -> dict[str, dict[str, float]]:
    """metric -> {'model': v, 'baseline': v} for one event."""
    out: dict[str, dict[str, float]] = {
        "stock_spearman": {
            "model": spearman(ev.pred_stock, ev.real_stock),
            "baseline": spearman(ev.mom_stock, ev.real_stock),
        },
        "quintile_spread": {
            "model": quintile_spread(ev.pred_stock, ev.real_stock),
            "baseline": quintile_spread(ev.mom_stock, ev.real_stock),
        },
    }
    if ev.pred_sec is not None:
        out["sector_spearman"] = {
            "model": spearman(ev.pred_sec, ev.real_sec),
            "baseline": spearman(ev.mom_sec, ev.real_sec),
        }
        out["sector_hit_rate"] = {
            "model": sign_hit_rate(ev.pred_sec, ev.real_sec),
            "baseline": sign_hit_rate(ev.mom_sec, ev.real_sec),
        }
    return out


def shuffle_nulls(evals: dict[tuple[int, int], EventEval], n_perm: int = N_PERM, seed: int = SEED + 1) -> dict[tuple[int, int], dict[str, np.ndarray]]:
    """Per (event, horizon): metric -> (n_perm,) values with the model's predictions permuted."""
    rng = np.random.default_rng(seed)
    out: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for key in sorted(evals):
        ev = evals[key]
        m = len(ev.pred_stock)
        r_real = _rank(ev.real_stock)
        r_pred = _rank(ev.pred_stock)
        sp = np.empty(n_perm)
        qs = np.empty(n_perm)
        for p in range(n_perm):
            perm = rng.permutation(m)
            sp[p] = _pearson(r_pred[perm], r_real)
            qs[p] = quintile_spread(ev.pred_stock[perm], ev.real_stock)
        res = {"stock_spearman": sp, "quintile_spread": qs}
        if ev.pred_sec is not None:
            k = len(ev.pred_sec)
            r_sreal = _rank(ev.real_sec)
            r_spred = _rank(ev.pred_sec)
            ssp = np.empty(n_perm)
            shr = np.empty(n_perm)
            for p in range(n_perm):
                perm = rng.permutation(k)
                ssp[p] = _pearson(r_spred[perm], r_sreal)
                shr[p] = sign_hit_rate(ev.pred_sec[perm], ev.real_sec)
            res["sector_spearman"] = ssp
            res["sector_hit_rate"] = shr
        out[key] = res
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _clean(x: float | None) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 5)


def legacy_headline_passed(headline: dict[str, Any]) -> bool:
    """The ORIGINAL pre-registered rule: model CI excludes zero AND mean beats momentum.

    Kept only to report what the first rule would have said (`legacy_rule_passed`).
    It does not decide the verdict."""
    return bool(
        headline and headline.get("model_ci")
        and headline["model_ci"][0] is not None and headline["model_ci"][0] > 0
        and headline["model_mean"] > headline["stock_momentum_mean"]
    )


def headline_passed(headline: dict[str, Any]) -> bool:
    """Decision rule (tightened): the original two conditions AND the paired
    model-minus-momentum interval excludes zero (lower bound > 0).

    A model mean above momentum whose paired interval includes zero is not evidence
    that the model beats momentum. Stricter than the original rule, never looser."""
    ci = headline.get("model_minus_momentum_ci") if headline else None
    return bool(
        legacy_headline_passed(headline)
        and ci and ci[0] is not None and ci[0] > 0
    )


def score_rows(
    prep: Prepared, evals: dict[tuple[int, int], EventEval], n_perm: int, n_boot: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Metric / baseline / shuffle rows (with bootstrap CIs) and the headline cell."""
    nulls = shuffle_nulls(evals, n_perm)
    per_event = {key: event_metrics(ev) for key, ev in evals.items()}
    scopes = ["ALL"] + sorted(set(prep.types))
    rows: list[dict[str, Any]] = []
    headline: dict[str, Any] = {}
    for hi, h in enumerate(prep.horizons):
        if h not in VAL_HORIZONS:
            continue
        for scope in scopes:
            keys = [
                k for k in sorted(evals)
                if k[1] == hi and (scope == "ALL" or prep.types[k[0]] == scope)
            ]
            for metric in ALL_METRICS:
                ks = [k for k in keys if metric in per_event[k]]
                if not ks:
                    continue
                model = np.array([per_event[k][metric]["model"] for k in ks])
                base = np.array([per_event[k][metric]["baseline"] for k in ks])
                null_means = np.nanmean(np.stack([nulls[k][metric] for k in ks]), axis=0)
                base_name = "stock_momentum" if metric in STOCK_METRICS else "sector_momentum"
                mm, bm = float(np.nanmean(model)), float(np.nanmean(base))
                ci_m = bootstrap_ci(model, n_boot)
                ci_b = bootstrap_ci(base, n_boot)
                ci_d = paired_bootstrap_ci(model, base, n_boot)
                lo, hi_ = np.percentile(null_means, [2.5, 97.5])
                p_val = float((np.sum(null_means >= mm) + 1) / (len(null_means) + 1))
                common = {"scope": scope, "horizon": h, "metric": metric, "n_events": len(ks)}
                rows.append({**common, "series": "model", "value": _clean(mm),
                             "ci_low": _clean(ci_m[0]) if ci_m else None,
                             "ci_high": _clean(ci_m[1]) if ci_m else None,
                             "p_vs_shuffle": _clean(p_val)})
                rows.append({**common, "series": base_name, "value": _clean(bm),
                             "ci_low": _clean(ci_b[0]) if ci_b else None,
                             "ci_high": _clean(ci_b[1]) if ci_b else None,
                             "model_minus_baseline": _clean(mm - bm),
                             "model_minus_baseline_ci_low": _clean(ci_d[0]) if ci_d else None,
                             "model_minus_baseline_ci_high": _clean(ci_d[1]) if ci_d else None})
                rows.append({**common, "series": "shuffle", "value": _clean(float(np.mean(null_means))),
                             "ci_low": _clean(float(lo)), "ci_high": _clean(float(hi_))})
                if (scope, h, metric) == (HEADLINE["scope"], HEADLINE["horizon"], HEADLINE["metric"]):
                    headline = {
                        **HEADLINE, "n_events": len(ks), "model_mean": _clean(mm),
                        "model_ci": [_clean(ci_m[0]), _clean(ci_m[1])] if ci_m else None,
                        "stock_momentum_mean": _clean(bm),
                        "model_minus_momentum_ci": [_clean(ci_d[0]), _clean(ci_d[1])] if ci_d else None,
                        "shuffle_p": _clean(p_val),
                    }

    return rows, headline


def _caveat(headline: dict[str, Any]) -> str | None:
    """Additive plain-language flag for the verdict; never feeds the decision rule."""
    ci = headline.get("model_minus_momentum_ci") if headline else None
    if ci and ci[0] is not None and ci[0] <= 0 <= ci[1]:
        return ("The model mean is only marginally different from stock momentum: the paired "
                "interval of the difference includes zero, so the two are not statistically "
                "distinguishable on these events.")
    return None


RULE_TEXT = (
    "useful only if ALL hold on the forward-chained headline: the model CI excludes zero, "
    "the model mean beats the stock 12-month momentum mean on the same events, AND the "
    "paired model-minus-momentum CI excludes zero (lower bound above 0)"
)

LEGACY_NOTE = (
    "The original rule had no paired-interval condition. It was tightened AFTER the first "
    "result was seen (a pass by the letter with the model only 0.002 above momentum and a "
    "paired interval of about -0.023 to +0.027). The new rule is stricter, never looser: "
    "anything that passes it also passes the original. legacy_rule_passed shows what the "
    "original rule says on the same headline numbers; it does not decide the verdict."
)

AMENDMENTS = [
    "2026-11-12, after seeing the first result: pass rule tightened to also require the "
    "paired model-minus-momentum interval to exclude zero (stricter).",
    "2026-11-12, after seeing the first result: headline changed from leave-one-event-out "
    "(which trained on events later than the held-out one) to forward-chained training "
    "(earlier events only, same 21-session purge); leave-one-event-out kept as "
    "exploratory_loeo.",
]


def _block_events(prep: Prepared, evals: dict[tuple[int, int], EventEval]) -> list[dict[str, Any]]:
    h21 = prep.horizons.index(21)
    rows = []
    for e, w in enumerate(prep.windows):
        ev = evals.get((e, h21))
        rows.append({
            "event_id": w.event_id, "type": prep.types[e], "date": w.event_date.isoformat(),
            "evaluated_21": ev is not None,
            "n_stocks_21": int(len(ev.pred_stock)) if ev else int(np.isfinite(prep.stock_rel[e, h21]).sum()),
            "tier_21": ev.tier if ev else None,
        })
    return rows


def build_report(
    panel: PricePanel, catalogue: Sequence[Any], generated_on: date | None = None,
    n_perm: int = N_PERM, n_boot: int = N_BOOT,
) -> dict[str, Any]:
    prep, dropped = prepare(panel, catalogue)
    # HEADLINE: forward-chained (train only on earlier events, 21-session purge).
    evals, diag = evaluate_setup(prep, scheme="forward")
    rows, headline = score_rows(prep, evals, n_perm, n_boot)
    passed = headline_passed(headline)
    legacy_passed = legacy_headline_passed(headline)
    # EXPLORATORY, forward-chained like the headline, but also matching direction where the
    # held-out event has one. Does not touch the headline or verdict.
    evals_x, diag_x = evaluate_setup(prep, use_direction=True, scheme="forward")
    rows_x, headline_x = score_rows(prep, evals_x, n_perm, n_boot)
    # EXPLORATORY LOEO: the original scheme; trains on later events too (look-ahead).
    evals_l, diag_l = evaluate_setup(prep, scheme="loeo")
    rows_l, headline_l = score_rows(prep, evals_l, n_perm, n_boot)
    h21 = prep.horizons.index(21)
    event_rows = _block_events(prep, evals)
    n_cat = len(catalogue)
    n_eval = len({k[0] for k in evals})
    stocks_per_event = [len(ev.pred_stock) for k, ev in evals.items() if k[1] == h21]
    verdict = {
        "label": "useful" if passed else "no evidence of skill",
        "headline_passed": passed,
        "headline": headline,
        "rule": RULE_TEXT,
        "caveat": _caveat(headline),
        "scheme": "forward_chained",
        "legacy_rule_passed": legacy_passed,
        "legacy_rule_note": LEGACY_NOTE,
        "loeo_legacy_rule_passed": legacy_headline_passed(headline_l),
    }
    notes = [
        "HEADLINE is forward-chained: each held-out event is predicted using only events "
        "earlier than it by more than 21 sessions (no look-ahead, no window overlap). The "
        "earliest events have too little history and are not evaluated, so fewer events are "
        "scored than under leave-one-event-out. The live agent likewise uses only events "
        "realised by as_of.",
        "Leave-one-event-out (the original scheme, which trains on later events too) is kept "
        "as the additive `exploratory_loeo` block. It is exploratory, not the headline.",
        "Rules were tightened after seeing the first result (see `protocol_amendments`): the "
        "pass rule now also needs the paired model-minus-momentum interval to exclude zero; "
        "this is stricter, never looser. `legacy_rule_passed` shows the original rule's "
        "answer on the same headline numbers.",
        f"Catalogue events: {n_cat}. Measurable against the Nifty: {len(prep.windows)} "
        f"(price history of the Nifty starts {panel.dates[0]}; "
        f"{dropped.get('no_benchmark_history', 0)} predate it, "
        f"{dropped.get('not_realised', 0)} not realised). Evaluated at 21 sessions "
        f"(forward-chained): {sum(1 for r in event_rows if r['evaluated_21'])}.",
        "Per-event Spearman and quintile spread are averaged with equal event weight; "
        "events in the same market episode are not independent, so the bootstrap interval "
        "over events is, if anything, optimistic.",
        "Only stocks that still trade are in the price files (survivorship); price returns "
        "exclude dividends; windows with a single-day move above 40% are dropped as probable "
        "unadjusted corporate actions. Sector labels come from the latest snapshot, not the "
        "event date.",
        "Rows with fewer than 3 events carry no interval. Per-type rows are small samples.",
        "Shuffle: 1,000 permutations of the model's predictions per event; ci is the "
        "2.5-97.5 range of the permuted mean, p_vs_shuffle is the share of permuted means "
        "at least as large as the model.",
        f"Skipped (market fallback / too few stocks): {diag['skipped']}. "
        f"Training tiers used (events x horizons): {diag['tiers']}.",
        f"Constants: seed {SEED}, purge {PURGE}, min_train {MIN_TRAIN}, min_stocks {MIN_STOCKS}, "
        f"pseudo-count {K_PRIOR:g}, bootstrap {n_boot}, permutations {n_perm}.",
        "Headline and verdict match events by TYPE ONLY. The type-only fallback bucket for "
        "OTHER events is unchanged here, although the live agent no longer uses the mixed "
        "OTHER bucket as analogues. The `exploratory` key holds a secondary, clearly "
        "non-binding run that also matches by direction.",
    ]
    exploratory = {
        "label": "EXPLORATORY: type plus direction where available; not the headline, "
                 "does not change the verdict",
        "description": "Same forward-chained protocol, purge, metrics and baselines. For a "
                       "held-out event with a direction (UP/DOWN/HOLD), training uses "
                       "same-type same-direction earlier events when at least 3 remain after "
                       "the purge, otherwise the type-only rule above. Events without a "
                       "direction are handled exactly as in the headline run.",
        "n_events": len({k[0] for k in evals_x}),
        "n_events_with_direction": sum(1 for d in prep.directions if d not in (None, "NONE")),
        "tiers": diag_x["tiers"],
        "skipped": diag_x["skipped"],
        "headline": headline_x,
        "would_pass_headline_rule": headline_passed(headline_x),
        "rows": rows_x,
    }
    exploratory_loeo = {
        "label": "EXPLORATORY: leave-one-event-out (trains on later events too); "
                 "not the headline, does not change the verdict",
        "description": "The original scheme: each held-out event is predicted from every "
                       "other event more than 21 sessions away, including events AFTER it. "
                       "This lets the model see the future of the held-out event and is "
                       "kept only for comparison with the forward-chained headline.",
        "n_events": len({k[0] for k in evals_l}),
        "tiers": diag_l["tiers"],
        "skipped": diag_l["skipped"],
        "headline": headline_l,
        "legacy_rule_passed": legacy_headline_passed(headline_l),
        "would_pass_headline_rule": headline_passed(headline_l),
        "rows": rows_l,
        "events": _block_events(prep, evals_l),
    }
    return {
        "generated_on": (generated_on or date.today()).isoformat(),
        "n_events": n_eval,
        "n_events_catalogue": n_cat,
        "n_events_measurable": len(prep.windows),
        "n_stocks": int(np.median(stocks_per_event)) if stocks_per_event else 0,
        "n_stocks_universe": len(panel.symbols),
        "horizons": list(VAL_HORIZONS),
        "scheme": "forward_chained",
        "rows": rows,
        "verdict": verdict,
        "events": event_rows,
        "notes": notes,
        "protocol_amendments": AMENDMENTS,
        "exploratory": exploratory,
        "exploratory_loeo": exploratory_loeo,
    }
