"""Filesystem cache with per-category TTLs.

Keeps repeated runs cheap and, more importantly, makes a demo reproducible:
warm the cache before the presentation and the pipeline is immune to the venue
wifi and to NSE having a bad afternoon.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class FileCache:
    def __init__(self, root: Path, ttls: dict[str, int] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttls = ttls or {}
        self.hits = 0
        self.misses = 0

    def _path(self, category: str, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
        folder = self.root / category
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{digest}.json"

    def ttl_for(self, category: str) -> int:
        return int(self.ttls.get(category, 3600))

    def get(self, category: str, key: str) -> Any | None:
        path = self._path(category, key)
        if not path.exists():
            self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            self.misses += 1
            return None

        age = time.time() - payload.get("_cached_at", 0)
        if age > self.ttl_for(category):
            self.misses += 1
            return None

        self.hits += 1
        return payload.get("data")

    def set(self, category: str, key: str, data: Any) -> None:
        path = self._path(category, key)
        try:
            path.write_text(
                json.dumps({"_cached_at": time.time(), "_key": key, "data": data}, default=str),
                encoding="utf-8",
            )
        except OSError as exc:
            log.debug("cache write failed for %s/%s: %s", category, key, exc)

    def clear(self, category: str | None = None) -> int:
        target = self.root / category if category else self.root
        if not target.exists():
            return 0
        removed = 0
        for p in target.rglob("*.json"):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }


_cache: FileCache | None = None


def get_cache(config: Any = None) -> FileCache:
    global _cache
    if _cache is None:
        from mirofish.core.config import get_config

        cfg = config or get_config()
        _cache = FileCache(
            root=cfg.path("storage.cache_dir", "./data/cache"),
            ttls=cfg.get("storage.cache_ttl_seconds", {}) or {},
        )
    return _cache
