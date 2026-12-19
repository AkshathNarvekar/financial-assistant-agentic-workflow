"""Run telemetry aggregation and logging setup."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path
from typing import Any

import yaml

from mirofish.contracts.base import Telemetry


def setup_logging(config: Any = None, level: str | None = None) -> None:
    """Configure logging from config/logging.yaml, degrading gracefully."""
    from mirofish.core.config import get_config

    cfg = config or get_config()
    path = cfg.root / "config" / "logging.yaml"

    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        log_file = spec.get("handlers", {}).get("file", {}).get("filename")
        if log_file:
            Path(cfg.root / log_file).parent.mkdir(parents=True, exist_ok=True)
        try:
            import rich.logging  # noqa: F401
        except ImportError:
            spec["handlers"]["console"]["class"] = "logging.StreamHandler"
            spec["handlers"]["console"].pop("rich_tracebacks", None)
            spec["handlers"]["console"].pop("show_path", None)
        logging.config.dictConfig(spec)
    except Exception:  # noqa: BLE001 - logging must never break the run
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-7s | %(name)-30s | %(message)s",
            datefmt="%H:%M:%S",
        )

    if level:
        logging.getLogger("mirofish").setLevel(level.upper())


def summarise(telemetry: list[Telemetry]) -> dict[str, Any]:
    """Roll telemetry up into the numbers that go on the report."""
    if not telemetry:
        return {
            "agents_run": 0, "ok": 0, "degraded": 0, "failed": 0,
            "total_duration_ms": 0.0, "llm_calls": 0,
            "input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0,
            "by_layer": {}, "slowest": [],
        }

    by_layer: dict[int, dict[str, Any]] = {}
    for t in telemetry:
        entry = by_layer.setdefault(
            t.layer, {"agents": 0, "duration_ms": 0.0, "cost_usd": 0.0, "llm_calls": 0}
        )
        entry["agents"] += 1
        entry["duration_ms"] += t.duration_ms
        entry["cost_usd"] += t.estimated_cost_usd
        entry["llm_calls"] += t.llm_calls

    slowest = sorted(telemetry, key=lambda t: t.duration_ms, reverse=True)[:5]

    return {
        "agents_run": len(telemetry),
        "ok": sum(1 for t in telemetry if t.status == "ok"),
        "degraded": sum(1 for t in telemetry if t.status == "degraded"),
        "failed": sum(1 for t in telemetry if t.status == "failed"),
        "total_duration_ms": round(sum(t.duration_ms for t in telemetry), 1),
        "wall_clock_note": "sum of agent durations; waves run concurrently",
        "llm_calls": sum(t.llm_calls for t in telemetry),
        "input_tokens": sum(t.input_tokens for t in telemetry),
        "output_tokens": sum(t.output_tokens for t in telemetry),
        "estimated_cost_usd": round(sum(t.estimated_cost_usd for t in telemetry), 4),
        "by_layer": {
            k: {
                "agents": v["agents"],
                "duration_ms": round(v["duration_ms"], 1),
                "cost_usd": round(v["cost_usd"], 4),
                "llm_calls": v["llm_calls"],
            }
            for k, v in sorted(by_layer.items())
        },
        "slowest": [
            {"agent": t.agent_name, "duration_ms": round(t.duration_ms, 1)}
            for t in slowest
        ],
    }
