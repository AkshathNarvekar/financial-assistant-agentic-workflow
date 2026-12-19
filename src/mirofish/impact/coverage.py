"""Coverage resolution: which priced symbols a scope (universe, Nifty 50, sector, stock)
stands for, and how many of the requested ones actually have prices.

Coverage is a VIEW over the once-computed universe study (see ``impact.views``): this
module only decides which rows of the study a scope selects and reports, honestly, how
much of what was asked for is covered, e.g. "Nifty 50: 47 of 50 have prices".

The Nifty 50 list comes from ``config/coverage.yaml`` (current constituents, applied to
past dates: not point-in-time). A renamed ticker (``price_aliases``) resolves to the
symbol the panel holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from mirofish.contracts.scope import Scope, ScopeKind, normalise_symbol
from mirofish.impact.loader import PricePanel, norm_symbol

NIFTY_NOTE = (
    "The Nifty 50 list is today's constituents applied to past dates (not point-in-time)."
)


@dataclass(frozen=True)
class Member:
    symbol: str                      # without .NS
    name: str = ""
    aliases: tuple[str, ...] = ()


@dataclass
class Resolved:
    symbols: list[str]                       # priced symbols in the panel, panel order
    sector_names: list[str]                  # sectors the scope touches (panel labels)
    label: str                               # plain English
    nifty_members_missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    requested: int = 0                       # how many the scope asked for
    with_prices: int = 0                     # how many of those are in the panel
    coverage_text: str = ""                  # e.g. "Nifty 50: 47 of 50 have prices"

    def coverage(self, with_evidence: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "requested": self.requested,
            "with_prices": self.with_prices,
            "with_evidence": with_evidence,
            "text": self.coverage_text,
            "nifty_members_missing": list(self.nifty_members_missing),
        }
        return out


# ---------------------------------------------------------------------------
# Nifty 50 list
# ---------------------------------------------------------------------------
_MEMBERS_CACHE: dict[tuple, list[Member]] = {}


def nifty50_members(config: Any = None, path: Path | str | None = None) -> list[Member]:
    """Constituents from config/coverage.yaml; [] when the file is absent."""
    if path is None:
        root = getattr(config, "root", None)
        root = Path(root) if root else Path(__file__).resolve().parents[3]
        path = root / "config" / "coverage.yaml"
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return []
    key = (str(p), st.st_mtime_ns)
    if key in _MEMBERS_CACHE:
        return _MEMBERS_CACHE[key]
    try:
        import yaml

        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return []
    out: list[Member] = []
    for c in (raw.get("nifty50") or {}).get("constituents") or []:
        sym = norm_symbol(str(c.get("symbol", "")))
        if not sym:
            continue
        out.append(Member(
            sym, str(c.get("name", "")),
            tuple(norm_symbol(str(a)) for a in (c.get("price_aliases") or [])),
        ))
    _MEMBERS_CACHE.clear()
    _MEMBERS_CACHE[key] = out
    return out


def _alias_maps(members: Sequence[Member]) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    old_to_new: dict[str, str] = {}
    new_to_old: dict[str, tuple[str, ...]] = {}
    for m in members:
        new_to_old[m.symbol] = m.aliases
        for a in m.aliases:
            old_to_new[a] = m.symbol
    return old_to_new, new_to_old


def panel_symbol(
    symbol: str, panel: PricePanel, members: Sequence[Member] = ()
) -> str | None:
    """The panel's symbol for ``symbol`` (with or without .NS; a renamed ticker maps to
    the symbol the panel holds), or None."""
    cols = panel.column_map()
    sym = normalise_symbol(symbol)
    if sym in cols:
        return sym
    old_to_new, new_to_old = _alias_maps(members)
    cand = old_to_new.get(sym)
    if cand and cand in cols:
        return cand
    for a in new_to_old.get(sym, ()):
        if a in cols:
            return a
    return None


# ---------------------------------------------------------------------------
# resolve / search
# ---------------------------------------------------------------------------
def resolve(
    scope: Scope,
    panel: PricePanel,
    config: Any = None,
    members: Sequence[Member] | None = None,
) -> Resolved:
    """Symbols (priced, in the panel) behind a scope, plus honest coverage numbers.

    ``members`` overrides the Nifty 50 list read from config/coverage.yaml."""
    kind = scope.kind
    cols = panel.column_map()
    sector_of = {s: panel.meta[s].sector for s in panel.symbols if s in panel.meta}
    notes: list[str] = []

    if kind is ScopeKind.UNIVERSE:
        syms = list(panel.symbols)
        by_sec = panel.sources.get("classified_by_sector") or {}
        classified = sum(by_sec.values()) or int(panel.sources.get("universe_rows") or 0)
        requested = max(classified, len(syms))
        text = (f"Whole market: {len(syms)} of {requested} classified stocks have prices"
                if classified else f"Whole market: {len(syms)} stocks have prices")
        if classified and len(syms) < classified:
            notes.append(
                f"{classified - len(syms)} classified stocks have no price history and "
                f"cannot enter the study."
            )
        secs = sorted({sector_of[s] for s in syms if sector_of.get(s, "Unclassified") != "Unclassified"})
        return Resolved(syms, secs, scope.label(), [], notes, requested, len(syms), text)

    if kind is ScopeKind.SECTOR:
        name = str(scope.sector)
        syms = [s for s in panel.symbols if sector_of.get(s) == name]
        by_sec = panel.sources.get("classified_by_sector") or {}
        requested = max(int(by_sec.get(name, 0)), len(syms))
        if not syms:
            notes.append(f"no priced stocks are labelled {name!r}")
        text = f"{name}: {len(syms)} of {requested} classified stocks have prices"
        return Resolved(syms, [name] if syms else [], scope.label(), [], notes,
                        requested, len(syms), text)

    if kind is ScopeKind.NIFTY50:
        mem = list(members) if members is not None else nifty50_members(config)
        if not mem:
            notes.append("Nifty 50 list (config/coverage.yaml) not found")
        got: list[str] = []
        missing: list[str] = []
        for m in mem:
            ps = panel_symbol(m.symbol, panel, mem)
            if ps is None:
                missing.append(m.symbol)
            elif ps not in got:
                got.append(ps)
        got.sort(key=lambda s: cols[s])
        stale = set(panel.stale_symbols())
        n_stale = sum(1 for s in got if s in stale)
        if missing:
            notes.append("no price history for: " + ", ".join(missing))
        if n_stale:
            notes.append(f"{n_stale} member(s) have a last bar more than 10 sessions old")
        notes.append(NIFTY_NOTE)
        secs = sorted({sector_of[s] for s in got if sector_of.get(s, "Unclassified") != "Unclassified"})
        text = f"Nifty 50: {len(got)} of {len(mem)} have prices"
        return Resolved(got, secs, scope.label(), missing, notes, len(mem), len(got), text)

    # STOCK
    mem = list(members) if members is not None else nifty50_members(config)
    ps = panel_symbol(str(scope.symbol), panel, mem)
    if ps is None:
        notes.append(f"no price history for {scope.symbol}")
        return Resolved([], [], scope.label(), [], notes, 1, 0,
                        f"{scope.symbol}: no price history")
    if ps != scope.symbol:
        notes.append(f"{scope.symbol} is held in the price files as {ps}")
    sec = sector_of.get(ps, "Unclassified")
    return Resolved([ps], [sec] if sec != "Unclassified" else [], scope.label(), [],
                    notes, 1, 1, f"{ps}: has prices")


def search(
    query: str, panel: PricePanel, limit: int = 10, config: Any = None
) -> list[dict[str, str]]:
    """Find stocks by symbol or company name (case-insensitive; ``.NS`` ignored).
    Symbol-prefix matches come first, then symbol-substring, then name matches."""
    q = str(query or "").strip().lower()
    if not q:
        return []
    qs = q[:-3] if q.endswith(".ns") else q
    tokens = [t for t in qs.replace(".", " ").replace("&", " ").split() if t]
    mem = nifty50_members(config)
    names = {m.symbol: m.name for m in mem}
    old_to_new, _ = _alias_maps(mem)
    scored: list[tuple[int, str, dict[str, str]]] = []
    seen: set[str] = set()
    for sym in panel.symbols:
        m = panel.meta.get(sym)
        name = (m.name if m and m.name else names.get(sym, ""))
        low_sym, low_name = sym.lower(), name.lower()
        if low_sym == qs:
            rank = 0
        elif low_sym.startswith(qs):
            rank = 1
        elif qs in low_sym:
            rank = 2
        elif tokens and all(t in low_name for t in tokens):
            rank = 3
        else:
            continue
        seen.add(sym)
        scored.append((rank, sym, {
            "symbol": sym, "name": name,
            "sector": (m.sector if m else "Unclassified"),
        }))
    # an old ticker that the panel now holds under its new symbol
    for old, new in old_to_new.items():
        if old.lower().startswith(qs) and new in panel.column_map() and new not in seen:
            m = panel.meta.get(new)
            scored.append((1, new, {
                "symbol": new, "name": (m.name if m and m.name else names.get(new, "")),
                "sector": (m.sector if m else "Unclassified"),
            }))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [r for _, _, r in scored[:limit]]
