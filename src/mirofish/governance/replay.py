"""Compare runs by their agent output hashes (see core/manifest.py).

Two runs of the same inputs in offline mode (no LLM, deterministic providers)
should give identical output hashes once ``produced_at`` is ignored. Run ids and
timestamps are deliberately not part of the comparison.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from mirofish.core.manifest import load_manifest, output_hashes, verify_manifest

__all__ = ["hashes_of", "compare_hashes", "same_outputs", "replay_manifest"]


def hashes_of(source: Any) -> dict[str, str]:
    """Agent output hashes from a RunContext, a manifest dict or a manifest file path."""
    if isinstance(source, (str, Path)):
        source = load_manifest(Path(source))
    if isinstance(source, dict):
        return dict(source.get("agent_output_sha256", {}))
    return output_hashes(source)


def compare_hashes(a: Any, b: Any) -> dict[str, Any]:
    """Per-agent comparison: which agents match, differ, or exist on one side only."""
    ha, hb = hashes_of(a), hashes_of(b)
    common = sorted(set(ha) & set(hb))
    return {
        "equal": ha == hb,
        "matching": [n for n in common if ha[n] == hb[n]],
        "different": [n for n in common if ha[n] != hb[n]],
        "only_in_first": sorted(set(ha) - set(hb)),
        "only_in_second": sorted(set(hb) - set(ha)),
    }


def same_outputs(a: Any, b: Any) -> bool:
    return compare_hashes(a, b)["equal"]


def replay_manifest(manifest: dict[str, Any] | Path | str, config: Any = None) -> dict[str, Any]:
    """Re-run the pipeline with the manifest's as_of, offline flag and event, and compare.

    Returns ``{"manifest_intact": bool, "comparison": {...}}``. Only meaningful for
    offline manifests (LLM output is not reproducible), and only if the inputs the
    manifest fingerprints (config and price files) are unchanged.
    """
    from mirofish.core.orchestrator import Orchestrator

    if isinstance(manifest, (str, Path)):
        manifest = load_manifest(Path(manifest))
    ctx = Orchestrator(config).run_sync(
        as_of=date.fromisoformat(manifest["as_of"]),
        offline=bool(manifest.get("offline", True)),
        event=manifest.get("event"),
    )
    return {
        "manifest_intact": verify_manifest(manifest),
        "comparison": compare_hashes(manifest, ctx),
    }
