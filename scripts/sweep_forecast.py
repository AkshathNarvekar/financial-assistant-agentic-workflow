"""Phase 4 parameter sweep. Rules: docs/sweep_plan.md (fixed before running). Log: data/events/sweep_phase4.json.

    python scripts/sweep_forecast.py                   # stages A, B (index) and C (stocks and sectors), then the test period
    python scripts/sweep_forecast.py --stage index     # only A and B
    python scripts/sweep_forecast.py --stage members   # only C (needs the price panel)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.events import build  # noqa: E402
from mirofish.forecast import calibration as cal, simulate as sm, validation as val  # noqa: E402
from mirofish.forecast.engine import ForecastEngine  # noqa: E402

OUT = ROOT / "data" / "events" / "sweep_phase4.json"
HZ = (1, 5, 21, 63)
BASE = sm.SimParams(n_paths=400)
TIE = 0.005                                  # margins below 0.5% of pinball loss are ties
TUNE_END, TEST_START = pd.Timestamp("2022-12-31"), pd.Timestamp("2023-01-01")
BANDS = {"coverage_50": (0.43, 0.57), "coverage_90": (0.83, 0.97)}


def covered(st: dict) -> bool:
    return all(lo <= st[k] <= hi for k, (lo, hi) in BANDS.items())


def score(stats: dict[int, dict], ref: dict[int, dict]) -> float:
    return float(sum(stats[h]["pinball"] / ref[h]["pinball"] for h in HZ) / len(HZ))


def describe(changes: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in changes.items()) or "default"


def eval_index(nifty: pd.Series, dates, params: sm.SimParams) -> dict[int, dict]:
    res = cal.calibrate_index(nifty, dates, horizons=HZ, params=params)
    return {h: res["horizons"][h]["fan"] for h in HZ}


def pick(candidates: list[dict], default_changes: dict, tie: float = TIE) -> dict:
    """Best valid candidate by tuning score; a margin under the tie band keeps the simpler setting (default, then fewer changes)."""
    valid = [c for c in candidates if c["valid"]]
    if not valid:
        return next(c for c in candidates if c["changes"] == default_changes)
    best = min(valid, key=lambda c: c["score"])
    simple = [c for c in valid if c["score"] <= best["score"] + tie]
    return min(simple, key=lambda c: (n_changed(c["changes"]), c["score"]))


def n_changed(changes: dict) -> int:
    d = sm.SimParams()
    return sum(1 for k, v in changes.items() if v != getattr(d, k))


def sweep_index(nifty: pd.Series, log: dict) -> dict:
    tune = nifty.index[(nifty.index >= pd.Timestamp("2019-01-01")) & (nifty.index <= TUNE_END)][::10]
    test = nifty.index[nifty.index >= TEST_START][::5]
    ref_tune = eval_index(nifty, tune, BASE)
    ref_test = eval_index(nifty, test, BASE)
    log["index"] = {"tune_dates": len(tune), "test_dates": len(test), "stage_A": [], "stage_B": []}

    def run(stage: str, grid: list[dict], fixed: dict) -> dict:
        cands = []
        for ch in grid:
            t = time.time()
            st = eval_index(nifty, tune, replace(BASE, **fixed, **ch))
            rec = {"changes": {**fixed, **ch}, "score": round(score(st, ref_tune), 4), "valid": all(covered(st[h]) for h in HZ),
                   "coverage_50": {h: st[h]["coverage_50"] for h in HZ}, "coverage_90": {h: st[h]["coverage_90"] for h in HZ}}
            cands.append(rec)
            log["index"][stage].append(rec)
            print(f"  {stage} {describe(rec['changes']):70} score {rec['score']:.4f} {'ok' if rec['valid'] else 'COVERAGE FAIL'} ({time.time() - t:.0f}s)", flush=True)
            OUT.write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
        return pick(cands, {**fixed})

    d = sm.SimParams()
    grid_a = [{"drift_shrink": a, "phi": b, "lr_window": c} for a, b, c in itertools.product((0.0, 0.5, 1.0), (0.94, 0.97, 0.985), (500, 1000, 2000))]
    a_pick = run("stage_A", grid_a, {})
    fixed_a = {k: a_pick["changes"][k] for k in a_pick["changes"]}
    grid_b = [{"ewma_lambda": a, "index_block": b} for a, b in itertools.product((0.90, 0.94, 0.97), (1, 5, 10))]
    b_pick = run("stage_B", grid_b, fixed_a)
    chosen = {**{"drift_shrink": d.drift_shrink, "phi": d.phi, "lr_window": d.lr_window, "ewma_lambda": d.ewma_lambda, "index_block": d.index_block}, **b_pick["changes"]}
    final = eval_index(nifty, test, replace(BASE, **chosen))
    test_score = score(final, ref_test)
    meets = all((not covered(ref_test[h])) or covered(final[h]) for h in HZ)
    adopt = bool(test_score <= 1.0 and meets and chosen != {k: getattr(d, k) for k in chosen})
    log["index"]["selected"] = {"params": chosen, "tune_score": b_pick["score"], "test_score_vs_default": round(test_score, 4), "test_coverage_kept": bool(meets),
                                "adopt": adopt, "default_test": {h: ref_test[h] for h in HZ}, "selected_test": {h: final[h] for h in HZ}}
    print(f"\nINDEX selected {describe(chosen)}: tuning score {b_pick['score']:.4f}; test score vs default {test_score:.4f}; coverage kept {meets}; adopt {adopt}", flush=True)
    return log["index"]["selected"]


def eval_members(panel, nifty, dates, symbols, sectors, params):
    out = val.calibrate_members(panel, nifty, dates, symbols, sectors, horizons=HZ, params=params)
    return out["by_horizon"]


def member_score(by_h: dict, ref: dict, kind: str) -> float:
    return float(sum(by_h[str(h)][kind]["pinball"] / ref[str(h)][kind]["pinball"] for h in HZ) / len(HZ))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["index", "members", "all"], default="all")
    args = ap.parse_args()
    t0 = time.time()
    log = json.loads(OUT.read_text()) if OUT.exists() else {}
    nifty = build.nifty_close()
    if args.stage in ("index", "all"):
        sweep_index(nifty, log)
        OUT.write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
        print(f"({time.time() - t0:.0f}s)")
    if args.stage in ("members", "all"):
        sel = log.get("index", {}).get("selected", {})
        index_params = sel["params"] if sel.get("adopt") else {}
        run_members(index_params, log)
        OUT.write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
        print(f"({time.time() - t0:.0f}s)")
    return 0


def run_members(index_params: dict, log: dict) -> None:
    from validate_forecast import pick_symbols  # the same sample as the Phase 3 validation

    eng = ForecastEngine.from_disk()
    panel, nifty = eng.panel, eng.nifty
    symbols = pick_symbols(panel, 66)
    sectors = list(panel.sectors)
    idx = pd.DatetimeIndex(pd.to_datetime(panel.dates))
    tune = idx[(idx >= pd.Timestamp("2020-01-01")) & (idx <= TUNE_END)][::21]
    test = idx[idx >= TEST_START][::21]
    base = replace(BASE, **index_params)
    ref_tune = eval_members(panel, nifty, tune, symbols, sectors, base)
    ref_test = eval_members(panel, nifty, test, symbols, sectors, base)
    log["members"] = {"index_params_used": index_params, "tune_dates": len(tune), "test_dates": len(test), "candidates": []}

    def run(grid: list[dict], fixed: dict) -> dict:
        cands = []
        for ch in grid:
            t = time.time()
            by_h = eval_members(panel, nifty, tune, symbols, sectors, replace(base, **fixed, **ch))
            s_stock, s_sector = member_score(by_h, ref_tune, "stock"), member_score(by_h, ref_tune, "sector")
            stock_ok = all(covered(by_h[str(h)]["stock"]) for h in HZ)
            sector_ok = sum(covered(by_h[str(h)]["sector"]) for h in HZ)
            rec = {"changes": {**fixed, **ch}, "score_stock": round(s_stock, 4), "score_sector": round(s_sector, 4), "valid": stock_ok,
                   "sector_horizons_covered": int(sector_ok), "score": round((s_stock + s_sector) / 2, 4),
                   "sector_cov50": {h: by_h[str(h)]["sector"]["coverage_50"] for h in HZ}, "sector_cov90": {h: by_h[str(h)]["sector"]["coverage_90"] for h in HZ}}
            cands.append(rec)
            log["members"]["candidates"].append(rec)
            print(f"  C {describe(rec['changes']):45} stocks {s_stock:.4f}{'' if stock_ok else ' (coverage fail)'}  sectors {s_sector:.4f} covered at {sector_ok}/4 horizons ({time.time() - t:.0f}s)", flush=True)
            OUT.write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
        # prefer more sector horizons covered, then the score; a tie on score keeps the simpler setting
        valid = [c for c in cands if c["valid"]] or cands
        top = max(c["sector_horizons_covered"] for c in valid)
        best = min((c for c in valid if c["sector_horizons_covered"] == top), key=lambda c: c["score"])
        simple = [c for c in valid if c["sector_horizons_covered"] == top and c["score"] <= best["score"] + TIE]
        return min(simple, key=lambda c: (n_changed(c["changes"]), c["score"]))

    first = run([{"resid_block": b} for b in (1, 5, 10, 21)], {})
    second = run([{"beta_shrink": w} for w in (0.5, 0.85)], dict(first["changes"]))
    # The second round replaces the first only if it covers more sector horizons or beats it by more than the tie band (rule in docs/sweep_plan.md).
    better = second["sector_horizons_covered"] > first["sector_horizons_covered"] or (
        second["sector_horizons_covered"] == first["sector_horizons_covered"] and second["score"] < first["score"] - TIE)
    chosen = (second if better else first)["changes"]
    final = eval_members(panel, nifty, test, symbols, sectors, replace(base, **chosen))
    res = {"params": chosen, "test": {}}
    for kind in ("stock", "sector"):
        res["test"][kind] = {"score_vs_default": round(member_score(final, ref_test, kind), 4),
                             "coverage_kept": bool(all((not covered(ref_test[str(h)][kind])) or covered(final[str(h)][kind]) for h in HZ)),
                             "covered_horizons_default": int(sum(covered(ref_test[str(h)][kind]) for h in HZ)),
                             "covered_horizons_selected": int(sum(covered(final[str(h)][kind]) for h in HZ)),
                             "by_h_default": {h: ref_test[str(h)][kind] for h in HZ}, "by_h_selected": {h: final[str(h)][kind] for h in HZ}}
    st, sc = res["test"]["stock"], res["test"]["sector"]
    res["adopt"] = bool(chosen and st["score_vs_default"] <= 1.0 and st["coverage_kept"] and sc["covered_horizons_selected"] >= sc["covered_horizons_default"] and sc["score_vs_default"] <= 1.0 + TIE)
    log["members"]["selected"] = res
    print(f"\nMEMBERS selected {describe(chosen)}; test: stocks {st['score_vs_default']:.4f} (coverage kept {st['coverage_kept']}), sectors {sc['score_vs_default']:.4f} "
          f"covered at {sc['covered_horizons_selected']}/4 horizons (default {sc['covered_horizons_default']}/4); adopt {res['adopt']}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    raise SystemExit(main())
