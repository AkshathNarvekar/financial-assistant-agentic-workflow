"""Run manifest: what a run was made from, so it can be audited and replayed.

Every persisted run writes ``<run_id>.manifest.json`` next to its JSON artifact and
the artifact summary carries ``manifest: {file, manifest_hash}``.

The manifest records inputs and fingerprints, never secrets and never raw price
data: config file hashes, a cheap digest of the local price sources (sorted file
list with sizes and modification times, no file is read), code version (git commit
and dirty flag), library versions, random seeds, and a sha256 of each agent's
canonical output JSON (``produced_at`` excluded) so two runs can be compared.

``manifest_hash`` is the sha256 of the canonical manifest body (everything except
``manifest_hash`` itself). It proves the file was not edited after writing; it does
not prove the run was correct. See docs/governance.md.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MANIFEST_VERSION = 1
MANIFEST_SUFFIX = ".manifest.json"

#: Config and result files whose content hash goes into every manifest.
CONFIG_FILES = (
    "config/events.yaml",
    "config/dag.yaml",
    "config/agents.yaml",
    "config/settings.yaml",
    "docs/impact_validation.json",
    "docs/backtest_scorecard.json",
)

KEY_LIBRARIES = ("pydantic", "pandas", "numpy", "pyyaml", "jinja2", "pyarrow", "duckdb", "httpx")

#: Keys dropped (at any depth) before hashing an agent output.
VOLATILE_KEYS = frozenset({"produced_at"})


# ---------------------------------------------------------------------------
# Canonical JSON and hashes
# ---------------------------------------------------------------------------
def canonical_json(obj: Any) -> str:
    """Stable text form: sorted keys, no whitespace, non-ASCII kept, unknown types via str."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with Path(path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def strip_volatile(obj: Any, keys: frozenset[str] = VOLATILE_KEYS) -> Any:
    if isinstance(obj, dict):
        return {k: strip_volatile(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [strip_volatile(v, keys) for v in obj]
    return obj


RUN_ID_PLACEHOLDER = "<run_id>"


def output_hash(output: Any, run_id: str | None = None) -> str:
    """sha256 of an agent output's canonical JSON.

    ``produced_at`` is excluded, and when ``run_id`` is given every occurrence of it
    inside the output (for example in a file name such as ``features_<date>_<run_id>.parquet``)
    is replaced by a placeholder, so two runs of the same inputs compare equal.
    """
    data = output.model_dump(mode="json") if hasattr(output, "model_dump") else output
    text = canonical_json(strip_volatile(data))
    if run_id:
        text = text.replace(run_id, RUN_ID_PLACEHOLDER)
    return sha256_text(text)


def output_hashes(ctx: Any) -> dict[str, str]:
    """agent name -> output hash (run id and ``produced_at`` neutralised), sorted by name."""
    return {name: output_hash(out, ctx.run_id) for name, out in sorted(ctx.outputs.items())}


# ---------------------------------------------------------------------------
# Environment fingerprints
# ---------------------------------------------------------------------------
def git_info(root: Path) -> dict[str, Any]:
    """Commit and dirty flag of the project folder; tolerant of git being absent."""
    info: dict[str, Any] = {"commit": None, "dirty": None, "branch": None}

    def _git(*args: str) -> str | None:
        try:
            r = subprocess.run(
                ["git", *args], cwd=str(root), capture_output=True, text=True, timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    if commit:
        info["commit"] = commit
        status = _git("status", "--porcelain", "--", ".")
        info["dirty"] = None if status is None else bool(status)
        info["branch"] = _git("rev-parse", "--abbrev-ref", "HEAD")
    return info


def _dir_digest(directory: Path | None) -> dict[str, Any]:
    """Digest of a folder from names, sizes and mtimes only. No file is opened."""
    out: dict[str, Any] = {"path": str(directory) if directory else None, "exists": False,
                           "n_files": 0, "total_bytes": 0, "digest": None}
    if directory is None:
        return out
    try:
        if not directory.is_dir():
            return out
        entries: list[tuple[str, int, int]] = []
        for dirpath, _dirs, files in os.walk(directory):
            for name in files:
                full = Path(dirpath) / name
                try:
                    st = full.stat()
                except OSError:
                    continue
                rel = full.relative_to(directory).as_posix()
                entries.append((rel, int(st.st_size), int(st.st_mtime)))
        entries.sort()
        out["exists"] = True
        out["n_files"] = len(entries)
        out["total_bytes"] = sum(e[1] for e in entries)
        out["digest"] = sha256_text("\n".join(f"{n}|{s}|{m}" for n, s, m in entries))
    except OSError as exc:
        out["error"] = str(exc)
    return out


def price_source_digest(config: Any = None) -> dict[str, Any]:
    """Fingerprint of the two local price sources (archive and panel cache)."""
    archive: Path | None = None
    panel: Path | None = None
    try:
        from mirofish.impact.loader import archive_dir, panel_cache_dir

        archive = archive_dir(config)
        panel = panel_cache_dir(config)
    except Exception:  # noqa: BLE001 - fall back to the same defaults without importing impact
        try:
            if config is not None:
                archive = config.path("providers.local_history.path", "./data/raw/history")
        except Exception:  # noqa: BLE001
            archive = None
        env = os.environ.get("MIROFISH_PANEL_CACHE")
        if env:
            panel = Path(env)
        elif config is not None:
            panel = (Path(config.root) / ".." / "data" / "panel_cache" / "prices").resolve()
    return {
        "local_history": _dir_digest(archive),
        "panel_cache": _dir_digest(panel),
        "method": "sha256 over sorted 'relative path|size|mtime(s)' lines; file contents are not read",
    }


def library_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for lib in KEY_LIBRARIES:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def random_seeds() -> dict[str, Any]:
    seeds: dict[str, Any] = {
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "synthetic_provider": "per-series seed derived from symbol and date (deterministic)",
        "backtest_bootstrap_default": 0,
    }
    try:
        from mirofish.impact import validation

        seeds["impact_validation"] = validation.SEED
    except Exception:  # noqa: BLE001
        seeds["impact_validation"] = None
    return seeds


def config_hashes(root: Path) -> dict[str, str | None]:
    return {rel: sha256_file(root / rel) for rel in CONFIG_FILES}


# ---------------------------------------------------------------------------
# Build and write
# ---------------------------------------------------------------------------
def _scope_key(ctx: Any) -> str | None:
    key = getattr(ctx, "scope_key", None)
    if key is None:
        scope = getattr(ctx, "scope", None)
        key = getattr(scope, "key", scope) if scope is not None else None
    return None if key is None else str(key)


def _event_block(ctx: Any) -> dict[str, Any] | None:
    ev = getattr(ctx, "event", None)
    if ev is None:
        return None
    return ev.model_dump(mode="json") if hasattr(ev, "model_dump") else dict(ev)


def seal(body: dict[str, Any]) -> dict[str, Any]:
    """Return ``body`` plus its ``manifest_hash`` (hash of the body without that key)."""
    clean = {k: v for k, v in body.items() if k != "manifest_hash"}
    return {**clean, "manifest_hash": sha256_text(canonical_json(clean))}


def verify_manifest(manifest: dict[str, Any]) -> bool:
    """True if ``manifest_hash`` matches the body (the file was not edited)."""
    claimed = manifest.get("manifest_hash")
    body = {k: v for k, v in manifest.items() if k != "manifest_hash"}
    return bool(claimed) and claimed == sha256_text(canonical_json(body))


def build_manifest(ctx: Any, config: Any = None) -> dict[str, Any]:
    config = config if config is not None else getattr(ctx, "config", None)
    root = Path(config.root) if config is not None and hasattr(config, "root") else Path.cwd()
    body: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "run_id": ctx.run_id,
        "as_of": ctx.as_of.isoformat(),
        "offline": bool(ctx.offline),
        "scope_key": _scope_key(ctx),
        "event": _event_block(ctx),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "code": git_info(root),
        "config_sha256": config_hashes(root),
        "price_sources": price_source_digest(config),
        "environment": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "libraries": library_versions(),
        },
        "random_seeds": random_seeds(),
        "agent_output_sha256": output_hashes(ctx),
        "agents_failed": sorted(ctx.failed),
        "agents_skipped": sorted(ctx.skipped),
        "notes": [
            "agent_output_sha256 is the sha256 of each agent output's canonical JSON with "
            "produced_at removed and the run id replaced by a placeholder; LLM-backed runs "
            "are not expected to reproduce it.",
            "price_sources is a name/size/mtime digest, not a content hash.",
        ],
    }
    return seal(body)


def manifest_path_for(artifact_path: Path) -> Path:
    return artifact_path.with_name(f"{artifact_path.stem}{MANIFEST_SUFFIX}")


def write_manifest(ctx: Any, artifact_path: Path, config: Any = None) -> tuple[Path, dict[str, Any]]:
    """Write ``<run_id>.manifest.json`` beside ``artifact_path``.

    Returns (path, summary entry) where the entry is ``{"file", "manifest_hash"}``.
    """
    manifest = build_manifest(ctx, config)
    path = manifest_path_for(Path(artifact_path))
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path, {"file": path.name, "manifest_hash": manifest["manifest_hash"]}


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
