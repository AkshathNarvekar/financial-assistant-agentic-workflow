"""Rebuild docs/backtest_scorecard.json from the local Nifty history archive.

Offline and deterministic: no LLM, no network, fixed bootstrap seed. Does not fit
or save a calibrator and does not write into data/.

    python scripts/backtest_scorecard.py [--start 2018-01-01] [--end 2099-12-31]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "docs" / "backtest_scorecard.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2099-12-31")
    ap.add_argument("--horizon", type=int, default=21)
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    from mirofish.backtest.scorecard import build_scorecard
    from mirofish.core.config import get_config
    from mirofish.providers.local_history import LocalHistoryProvider

    cfg = get_config()  # reads LOCAL_HISTORY_PATH from .env
    provider = LocalHistoryProvider(cfg)
    if not provider.available:
        print(f"local history archive unavailable: {provider.unavailable_reason()}",
              file=sys.stderr)
        return 1
    series = provider.fetch_ohlcv(cfg.benchmark)
    if series is None:
        print(f"benchmark {cfg.benchmark} not found in the archive", file=sys.stderr)
        return 1

    card = build_scorecard(
        series,
        date.fromisoformat(args.start),
        date.fromisoformat(args.end),
        horizon_days=args.horizon,
        step_days=args.step,
        benchmark=cfg.benchmark,
    )
    out = Path(args.out)
    out.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    for r in card["rows"]:
        print(f"  {r['name']:<22} acc {r['accuracy']:.3f}  brier {r['brier']:.3f}")
    print(f"  n_calls {card['n_calls']}  n_effective {card['n_effective']}  "
          f"period {card['period']['start']} .. {card['period']['end']}")
    print(f"  vs momentum  {card['vs_momentum']}")
    print(f"  vs always-up {card['vs_always_up']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
