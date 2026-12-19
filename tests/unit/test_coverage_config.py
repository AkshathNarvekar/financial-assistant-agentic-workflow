"""config/coverage.yaml: schema checks (offline). Data-dependent checks skip when the
Market Cycle snapshot is absent."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
COVERAGE = ROOT / "config" / "coverage.yaml"
SNAPSHOT = (ROOT / ".." / "data" / "universe_cycle" / "latest.csv").resolve()

KNOWN_SECTORS = {
    "Basic Materials",
    "Communication Services",
    "Consumer Cyclical",
    "Consumer Defensive",
    "Energy",
    "Financial Services",
    "Healthcare",
    "Industrials",
    "Real Estate",
    "Technology",
    "Utilities",
}


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load(COVERAGE.read_text(encoding="utf-8"))


def test_nifty50_has_exactly_50_unique_symbols(cfg):
    cons = cfg["nifty50"]["constituents"]
    symbols = [c["symbol"] for c in cons]
    assert len(symbols) == 50
    assert len(set(symbols)) == 50
    for c in cons:
        assert re.fullmatch(r"[A-Z0-9&\-]+\.NS", c["symbol"]), c["symbol"]
        assert isinstance(c.get("name"), str) and c["name"].strip(), c["symbol"]


def test_nifty50_source_metadata_present(cfg):
    n = cfg["nifty50"]
    assert n["source_url"].startswith("http")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", n["as_of"])
    assert n["point_in_time"] is False
    assert "not point-in-time" in n["label"]
    assert n["sources"] and all(s.get("url", "").startswith("http") for s in n["sources"])
    assert n["verification"].strip()


def test_price_aliases_are_lists(cfg):
    for c in cfg["nifty50"]["constituents"]:
        if "price_aliases" in c:
            assert isinstance(c["price_aliases"], list) and c["price_aliases"]
            assert all(a.endswith(".NS") for a in c["price_aliases"])


def test_sectors_are_the_known_eleven(cfg):
    items = cfg["sectors"]["items"]
    names = [i["name"] for i in items]
    assert len(names) == 11 and set(names) == KNOWN_SECTORS
    assert all(isinstance(i["count"], int) and i["count"] > 0 for i in items)
    assert sum(i["count"] for i in items) == cfg["sectors"]["total_classified"]


def test_universe_block_is_honest(cfg):
    u = cfg["universe"]
    assert u["classified_in_latest_csv"] == cfg["sectors"]["total_classified"]
    assert u["price_sources"]["archive"]["approx_stocks"] < u["classified_in_latest_csv"]
    assert u["price_sources"]["panel_cache"]["approx_stocks"] < u["classified_in_latest_csv"]
    assert u["notes"]


@pytest.mark.skipif(not SNAPSHOT.is_file(), reason="Market Cycle snapshot absent")
def test_sector_names_and_nifty_symbols_match_snapshot(cfg):
    with SNAPSHOT.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["sector"] for r in rows} <= KNOWN_SECTORS
    tickers = {r["ticker"].strip() for r in rows}
    missing = [c["symbol"] for c in cfg["nifty50"]["constituents"] if c["symbol"] not in tickers]
    assert not missing, f"Nifty symbols missing from latest.csv: {missing}"
