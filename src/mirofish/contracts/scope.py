"""Coverage selector shared by the context envelopes and the scenario view.

Coverage is a VIEW over a once-computed universe study: choosing a scope never
triggers a new study, it only selects which rows of the study are shown and
which context slices are sliced down to it. See docs/contracts_v2.md.
"""

from __future__ import annotations

from pydantic import field_validator, model_validator

from mirofish.contracts.base import LabelledEnum, StrictModel


class ScopeKind(LabelledEnum):
    UNIVERSE = "UNIVERSE"   # every stock in the study universe
    NIFTY50 = "NIFTY50"     # the Nifty 50 constituents (and the index itself)
    SECTOR = "SECTOR"       # one sector, e.g. "Financial Services"
    STOCK = "STOCK"         # one stock, e.g. "HDFCBANK"


def normalise_symbol(raw: str) -> str:
    """Upper-case, trimmed, without the '.NS' exchange suffix."""
    sym = str(raw).strip().upper()
    if sym.endswith(".NS"):
        sym = sym[:-3]
    return sym


class Scope(StrictModel):
    """What the user is looking at. SECTOR needs ``sector``; STOCK needs ``symbol``;
    UNIVERSE and NIFTY50 forbid both."""

    kind: ScopeKind
    sector: str | None = None
    symbol: str | None = None

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, v: str | None) -> str | None:
        return None if v is None else normalise_symbol(v)

    @model_validator(mode="after")
    def _check_fields(self) -> "Scope":
        if self.kind is ScopeKind.SECTOR:
            if not self.sector:
                raise ValueError("scope SECTOR needs a non-empty sector")
            if self.symbol is not None:
                raise ValueError("scope SECTOR must not carry a symbol")
        elif self.kind is ScopeKind.STOCK:
            if not self.symbol:
                raise ValueError("scope STOCK needs a non-empty symbol")
            if self.sector is not None:
                raise ValueError("scope STOCK must not carry a sector")
        else:
            if self.sector is not None or self.symbol is not None:
                raise ValueError(f"scope {self.kind.value} must not carry a sector or symbol")
        return self

    # -- helpers -------------------------------------------------------------
    def key(self) -> str:
        """Stable string: 'universe', 'nifty50', 'sector:<name>', 'stock:<SYMBOL>'."""
        if self.kind is ScopeKind.SECTOR:
            return f"sector:{self.sector}"
        if self.kind is ScopeKind.STOCK:
            return f"stock:{self.symbol}"
        return self.kind.value.lower()

    def label(self) -> str:
        """Plain-English name for the UI."""
        if self.kind is ScopeKind.UNIVERSE:
            return "The whole market"
        if self.kind is ScopeKind.NIFTY50:
            return "Nifty 50"
        if self.kind is ScopeKind.SECTOR:
            return f"{self.sector} sector"
        return f"{self.symbol} (one stock)"

    @classmethod
    def from_key(cls, key: str) -> "Scope":
        """Inverse of :meth:`key`. Raises ValueError on an unknown or malformed key."""
        k = str(key).strip()
        if k == "universe":
            return cls(kind=ScopeKind.UNIVERSE)
        if k == "nifty50":
            return cls(kind=ScopeKind.NIFTY50)
        head, sep, tail = k.partition(":")
        if sep and head == "sector":
            return cls(kind=ScopeKind.SECTOR, sector=tail)
        if sep and head == "stock":
            return cls(kind=ScopeKind.STOCK, symbol=tail)
        raise ValueError(f"unknown scope key {key!r}")
