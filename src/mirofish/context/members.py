"""Nifty 50 membership, read from config/coverage.yaml (current constituents, not point-in-time)."""

from __future__ import annotations

from pathlib import Path

import yaml

from mirofish.contracts.scope import normalise_symbol

ROOT = Path(__file__).resolve().parents[3]          # the mirofish folder
DEFAULT_COVERAGE_FILE = ROOT / "config" / "coverage.yaml"


def nifty50_members(path: Path | str | None = None) -> list[tuple[str, tuple[str, ...]]]:
    """[(symbol, aliases)] for the Nifty 50, symbols upper-case without '.NS'.

    ``aliases`` are older price-file names for the same company (renames, demergers).
    Returns [] when the file is missing or unreadable; the caller reports that.
    """
    p = Path(path) if path else DEFAULT_COVERAGE_FILE
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        rows = (doc.get("nifty50") or {}).get("constituents") or []
        out: list[tuple[str, tuple[str, ...]]] = []
        for r in rows:
            sym = normalise_symbol(r["symbol"])
            aliases = tuple(normalise_symbol(a) for a in (r.get("price_aliases") or []))
            out.append((sym, aliases))
        return out
    except Exception:  # noqa: BLE001 - a bad file means "no membership", never a crash
        return []
