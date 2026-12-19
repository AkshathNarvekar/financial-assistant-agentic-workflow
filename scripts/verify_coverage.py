"""Verify the Nifty 50 coverage list against the local data. Read-only, no network.

For every Nifty 50 symbol in config/coverage.yaml this reports
  * whether it is in the Market Cycle snapshot (sector, traded value),
  * whether it has price history in the archive (LOCAL_HISTORY_PATH via the config
    loader) and in the panel cache (../data/panel_cache/prices),
and prints counts plus the sector table.

Run:  python scripts/verify_coverage.py
Independent of mirofish.impact.loader: it only lists files and reads date columns.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

COVERAGE = ROOT / "config" / "coverage.yaml"


def archive_dir() -> Path | None:
    try:
        from mirofish.core.config import get_config

        return get_config().path("providers.local_history.path", "./data/raw/history")
    except Exception as exc:  # noqa: BLE001
        print(f"note: config loader unavailable ({exc}); trying LOCAL_HISTORY_PATH")
        env = os.environ.get("LOCAL_HISTORY_PATH")
        return Path(env) if env else None


def panel_dir() -> Path:
    env = os.environ.get("MIROFISH_PANEL_CACHE")
    return Path(env) if env else (ROOT / ".." / "data" / "panel_cache" / "prices").resolve()


def universe_csv() -> Path:
    env = os.environ.get("MARKET_CYCLE_DATA_DIR")
    base = Path(env) if env else (ROOT / ".." / "data" / "universe_cycle")
    return (base / "latest.csv").resolve()


def span(path: Path) -> tuple[str, str, int] | None:
    """(first date, last date, rows) of a price file, or None."""
    try:
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        cols = {str(c).lower(): c for c in df.columns}
        d = pd.to_datetime(df[cols["date"]], errors="coerce").dropna()
        if d.empty:
            return None
        return d.min().strftime("%Y-%m-%d"), d.max().strftime("%Y-%m-%d"), len(d)
    except Exception:  # noqa: BLE001
        return None


def find_span(directory: Path | None, symbol: str) -> tuple[str, str, int] | None:
    if directory is None or not directory.is_dir():
        return None
    for ext in (".csv", ".parquet"):
        p = directory / f"{symbol}{ext}"
        if p.is_file():
            return span(p)
    return None


def history(directory: Path | None, entry: dict) -> tuple[tuple | None, str]:
    """Own symbol first, then declared price aliases (renamed tickers)."""
    s = find_span(directory, entry["symbol"])
    if s:
        return s, ""
    for alias in entry.get("price_aliases", []) or []:
        s = find_span(directory, alias)
        if s:
            return s, alias
    return None, ""


def main() -> int:
    cfg = yaml.safe_load(COVERAGE.read_text(encoding="utf-8"))
    nifty = cfg["nifty50"]["constituents"]
    a_dir, p_dir, u_file = archive_dir(), panel_dir(), universe_csv()

    universe: dict[str, dict] = {}
    if u_file.is_file():
        with u_file.open(encoding="utf-8", newline="") as fh:
            universe = {r["ticker"].strip(): r for r in csv.DictReader(fh)}

    print(f"Nifty 50 list : {cfg['nifty50']['label']} (as of {cfg['nifty50']['as_of']})")
    print(f"snapshot      : {u_file}  ({len(universe)} rows)" if universe
          else f"snapshot      : MISSING {u_file}")
    print(f"archive       : {a_dir}  {'ok' if a_dir and a_dir.is_dir() else 'MISSING'}")
    print(f"panel cache   : {p_dir}  {'ok' if p_dir.is_dir() else 'MISSING'}")
    print()

    hdr = f"{'symbol':<14}{'sector':<24}{'val cr/d':>9}  {'archive':<31}{'panel':<24}"
    print(hdr)
    print("-" * len(hdr))
    n_u = n_a = n_p = n_any = 0
    no_sector, no_price = [], []
    for e in nifty:
        sym = e["symbol"]
        u = universe.get(sym)
        a, a_alias = history(a_dir, e)
        p, p_alias = history(p_dir, e)
        n_u += bool(u)
        n_a += bool(a)
        n_p += bool(p)
        n_any += bool(a or p)
        if not u:
            no_sector.append(sym)
        if not (a or p):
            no_price.append(sym)

        def cell(s, alias):
            if not s:
                return "-"
            return f"{s[0][:7]}..{s[1][:7]}" + (f" ({alias})" if alias else "")

        sector = (u or {}).get("sector", "-")
        tv = (u or {}).get("avg_traded_value_cr", "")
        try:
            tv = f"{float(tv):,.0f}"
        except ValueError:
            tv = "-"
        print(f"{sym:<14}{sector:<24}{tv:>9}  {cell(a, a_alias):<31}{cell(p, p_alias):<24}")

    n = len(nifty)
    print()
    print(f"symbols            : {n}  (unique {len({e['symbol'] for e in nifty})})")
    print(f"in snapshot        : {n_u}/{n}")
    print(f"archive history    : {n_a}/{n}")
    print(f"panel history      : {n_p}/{n}")
    print(f"any price history  : {n_any}/{n}")
    print(f"no sector          : {no_sector or 'none'}")
    print(f"no price history   : {no_price or 'none'}")

    if universe:
        print()
        print("Sector counts in snapshot vs coverage.yaml")
        live: dict[str, int] = {}
        for r in universe.values():
            live[r["sector"]] = live.get(r["sector"], 0) + 1
        for item in cfg["sectors"]["items"]:
            now = live.get(item["name"], 0)
            flag = "" if now == item["count"] else f"  (yaml says {item['count']})"
            print(f"  {item['name']:<24}{now:>5}{flag}")
        extra = sorted(set(live) - {i["name"] for i in cfg["sectors"]["items"]})
        if extra:
            print(f"  sectors not in yaml: {extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
