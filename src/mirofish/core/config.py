"""Configuration loading: YAML files + .env overrides, resolved once per process."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from mirofish.core.exceptions import ConfigError

log = logging.getLogger(__name__)


def _project_root() -> Path:
    """Walk up from this file until we find the directory containing config/."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "settings.yaml").exists():
            return parent
    # Fall back to CWD (installed-package case)
    cwd = Path.cwd()
    if (cwd / "config" / "settings.yaml").exists():
        return cwd
    return here.parents[3]


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return data


def _load_dotenv(root: Path) -> None:
    """Load .env without hard-depending on python-dotenv."""
    env_path = root / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    """Merged view over settings.yaml, agents.yaml, universe.yaml, dag.yaml, .env."""

    def __init__(self, root: Path | None = None):
        self.root = root or _project_root()
        _load_dotenv(self.root)

        cfg_dir = self.root / "config"
        self.settings = _load_yaml(cfg_dir / "settings.yaml")
        self.agents = _load_yaml(cfg_dir / "agents.yaml")
        self.universe = _load_yaml(cfg_dir / "universe.yaml")
        self.dag = _load_yaml(cfg_dir / "dag.yaml")

        self._apply_env_overrides()

    # -- env overrides -------------------------------------------------------
    def _apply_env_overrides(self) -> None:
        run = self.settings.setdefault("run", {})
        if os.getenv("MIROFISH_OFFLINE") is not None:
            run["offline"] = _as_bool(os.getenv("MIROFISH_OFFLINE"))

        llm = self.settings.setdefault("llm", {})
        if os.getenv("GEMINI_MODEL"):
            llm["model"] = os.environ["GEMINI_MODEL"]
        if os.getenv("GEMINI_EXPERT_MODEL"):
            llm["expert_model"] = os.environ["GEMINI_EXPERT_MODEL"]
        if os.getenv("MIROFISH_MAX_RUN_COST_USD"):
            try:
                llm["max_run_cost_usd"] = float(os.environ["MIROFISH_MAX_RUN_COST_USD"])
            except ValueError:
                log.warning("MIROFISH_MAX_RUN_COST_USD is not a number; ignoring")

        feeds = os.getenv("NEWS_RSS_FEEDS")
        if feeds:
            self.settings.setdefault("providers", {}).setdefault("news", {})[
                "rss_feeds"
            ] = [f.strip() for f in feeds.split(",") if f.strip()]

        artifacts = os.getenv("MIROFISH_RUNS_DIR")
        if artifacts:
            self.settings.setdefault("run", {})["artifact_dir"] = artifacts

        local = os.getenv("LOCAL_HISTORY_PATH")
        if local:
            self.settings.setdefault("providers", {}).setdefault("local_history", {})[
                "path"
            ] = local

    # -- accessors -----------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        """`cfg.get("llm.model")` style lookup into settings.yaml."""
        node: Any = self.settings
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str, default: str) -> Path:
        raw = self.get(dotted, default)
        p = Path(raw)
        return p if p.is_absolute() else (self.root / p).resolve()

    @property
    def offline(self) -> bool:
        return bool(self.get("run.offline", False))

    @offline.setter
    def offline(self, value: bool) -> None:
        self.settings.setdefault("run", {})["offline"] = bool(value)

    def secret(self, name: str) -> str | None:
        val = os.getenv(name)
        return val if val else None

    def agent_config(self, agent_name: str) -> dict[str, Any]:
        """Per-agent config with `defaults` merged underneath."""
        defaults = dict(self.agents.get("defaults", {}))
        specific = dict(self.agents.get("agents", {}).get(agent_name, {}))
        params = {**defaults.pop("params", {}), **specific.pop("params", {})}
        merged = {**defaults, **specific}
        merged["params"] = params
        return merged

    def dag_spec(self) -> dict[str, dict[str, Any]]:
        spec = self.dag.get("agents", {})
        if not spec:
            raise ConfigError("config/dag.yaml declares no agents")
        return spec

    @property
    def sectors(self) -> dict[str, dict[str, Any]]:
        return self.universe.get("sectors", {})

    @property
    def all_symbols(self) -> list[str]:
        out: list[str] = []
        for meta in self.sectors.values():
            out.extend(meta.get("constituents", []))
        return sorted(set(out))

    def sector_of(self, symbol: str) -> str | None:
        for name, meta in self.sectors.items():
            if symbol in meta.get("constituents", []):
                return name
        return None

    @property
    def benchmark(self) -> str:
        return self.universe.get("benchmark", "^NSEI")

    @property
    def disclaimer(self) -> str:
        return str(self.get("compliance.disclaimer", "")).strip()


@lru_cache(maxsize=1)
def get_config() -> Config:
    return Config()


def reset_config_cache() -> None:
    get_config.cache_clear()
