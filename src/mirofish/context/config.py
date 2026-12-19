"""Context configuration (config/context.yaml). Defaults apply when the file is missing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from mirofish.contracts.base import StrictModel
from mirofish.contracts.context_in import ContextSlice

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_FILE = ROOT / "config" / "context.yaml"
DEFAULT_FIXTURES_DIR = ROOT / "tests" / "fixtures" / "context"

KNOWN_ADAPTERS = ("http", "builtin", "fixture")


class HttpConfig(StrictModel):
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8765"
    timeout_s: float = Field(default=3.0, gt=0)


class SliceHttpConfig(StrictModel):
    enabled: bool | None = None
    base_url: str | None = None
    timeout_s: float | None = Field(default=None, gt=0)


class SliceConfig(StrictModel):
    chain: list[str]
    max_age_days: int = Field(ge=0)
    #: 'drop' (default): a real envelope that is too old is rejected and the chain moves on.
    #: 'warn': it is kept, with a warning on the envelope.
    stale_policy: str = "drop"
    http: SliceHttpConfig = Field(default_factory=SliceHttpConfig)


class BuiltinConfig(StrictModel):
    cycle_data_dir: str | None = None
    panel_cache_dir: str | None = None
    archive_dir: str | None = None
    coverage_file: str | None = None
    breadth_min_stocks: int = Field(default=5, ge=1)


class ContextConfig(StrictModel):
    schema_version: str = "1.0"
    fixtures_dir: str | None = None
    http: HttpConfig = Field(default_factory=HttpConfig)
    builtin: BuiltinConfig = Field(default_factory=BuiltinConfig)
    slices: dict[str, SliceConfig]

    def slice_config(self, s: ContextSlice) -> SliceConfig:
        return self.slices[s.value]

    def fixtures_path(self) -> Path:
        return Path(self.fixtures_dir) if self.fixtures_dir else DEFAULT_FIXTURES_DIR


DEFAULTS: dict[str, Any] = {
    "schema_version": "1.0",
    "fixtures_dir": None,
    "http": {"enabled": False, "base_url": "http://127.0.0.1:8765", "timeout_s": 3.0},
    "builtin": {},
    "slices": {
        "macro": {"chain": ["http", "builtin", "fixture"], "max_age_days": 45},
        "breadth": {"chain": ["http", "builtin", "fixture"], "max_age_days": 3},
        "cycle": {"chain": ["http", "builtin", "fixture"], "max_age_days": 5},
        "price_band": {"chain": ["http", "fixture"], "max_age_days": 3},
        "forensics": {"chain": ["http", "fixture"], "max_age_days": 30},
    },
}


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_context_config(path: Path | str | None = None) -> ContextConfig:
    """Read the YAML (defaults fill what it leaves out). A missing default file is fine;
    a missing explicit path, or a malformed file, raises ValueError."""
    raw: dict[str, Any] = {}
    p = Path(path) if path else DEFAULT_CONFIG_FILE
    if p.is_file():
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"context config {p} is not valid YAML: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"context config {p} must be a mapping")
    elif path:
        raise ValueError(f"context config not found: {p}")
    cfg = ContextConfig.model_validate(_merge(DEFAULTS, raw))
    known = {s.value for s in ContextSlice}
    for name, sc in cfg.slices.items():
        if name not in known:
            raise ValueError(f"context config: unknown slice {name!r}")
        bad = [a for a in sc.chain if a not in KNOWN_ADAPTERS]
        if bad:
            raise ValueError(f"context config: slice {name!r} has unknown adapters {bad}")
        if sc.stale_policy not in ("drop", "warn"):
            raise ValueError(f"context config: slice {name!r} stale_policy must be 'drop' or 'warn'")
    return cfg
