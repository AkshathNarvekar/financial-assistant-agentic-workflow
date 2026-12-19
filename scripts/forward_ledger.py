"""Forward ledger of the forecast fans (rules: docs/forward_ledger.md).

    python scripts/forward_ledger.py stamp            # freeze today's pack (index, sectors, Nifty 50 stocks); refuses a past date
    python scripts/forward_ledger.py stamp --all      # every subject in the pack
    python scripts/forward_ledger.py report           # score matured horizons, write data/ledger/forecast_summary.json
    python scripts/forward_ledger.py verify           # check the hash chain

Daily routine after the close: refresh prices, rebuild the pack, `stamp`, `report`, commit data/ledger/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.forecast import ledger as lg, overnight, pack as fp, panel as fpanel  # noqa: E402
from mirofish.forecast.engine import ForecastEngine  # noqa: E402

PACK = ROOT / "data" / "forecast"
LEDGER = lg.ledger_path(ROOT)
SUMMARY = ROOT / "data" / "ledger" / "forecast_summary.json"
SCORES = ROOT / "data" / "ledger" / "forecast_scores.csv"


def _prices(engine: ForecastEngine):
    def get(key: str):
        kind, _, name = key.partition(":")
        try:
            if kind == "index":
                return engine.nifty
            if kind == "sector":
                return fpanel.sector_close(engine.panel, name)
            return fpanel.stock_close(engine.panel, name)
        except Exception:  # noqa: BLE001 - a subject with no usable series is skipped, not fatal
            return None
    return get


def cmd_stamp(args) -> int:
    pack = fp.load_pack(PACK)
    if pack is None:
        print("no pack found; build it first (scripts/build_forecast_pack.py)")
        return 1
    engine = ForecastEngine.from_disk()
    as_of = pd.Timestamp(pack["meta"]["as_of"]).normalize()
    latest = engine.last_session.normalize()
    if as_of != latest:
        print(f"pack is as of {as_of.date()} but the latest price session is {latest.date()}: rebuild the pack first (the ledger is forward only)")
        return 1
    subj = pack["subjects"]
    keys = None if args.all else subj[(subj["kind"] != "stock") | subj["nifty50"].astype(bool)]["key"].tolist()
    g = overnight.load_global()
    vix = overnight.series_of(g, "^INDIAVIX") if g is not None else None
    params_hash = hashlib.sha256(json.dumps(pack["meta"].get("params", {}), sort_keys=True, default=str).encode()).hexdigest()[:12]
    model = {"pack_built_at": pack["meta"].get("built_at"), "params_hash": params_hash}
    entries = lg.make_entries(pack, _prices(engine), vix, as_of, keys, model)
    res = lg.append(LEDGER, entries, latest)
    print(f"stamped {res['added']} subjects as of {as_of.date()} ({res['skipped_existing']} already present). head {res['head'][:16]}")
    return 0


def cmd_report(_args) -> int:
    entries = lg.read(LEDGER)
    if not entries:
        print("ledger is empty")
        return 1
    engine = ForecastEngine.from_disk()
    scores = lg.score(entries, _prices(engine))
    summary = lg.summarise(entries, scores, engine.last_session)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    scores.to_csv(SCORES, index=False)
    print(f"{summary['entries']} entries over {len(summary['stamps'])} stamp(s); {summary['resolved']} horizons resolved; chain {'intact' if summary['verified'] else 'BROKEN'}")
    for k, c in summary["cells"].items():
        print(f"  {k}: n={c['n']}" + (f" cov50={c['coverage_50']} cov90={c['coverage_90']}" if c.get("ready") else " (below the reporting floor)"))
    return 0


def cmd_verify(_args) -> int:
    ok, msg = lg.verify(lg.read(LEDGER))
    print(msg)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stamp")
    s.add_argument("--all", action="store_true")
    s.set_defaults(fn=cmd_stamp)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
