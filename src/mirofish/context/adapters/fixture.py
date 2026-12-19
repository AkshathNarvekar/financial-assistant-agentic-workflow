"""Fixture adapter: SAMPLE envelopes loaded from a directory of JSON files.

Looks for ``<slice>.json`` (one Envelope) in the directory, else for the slice inside
``context_bundle_sample.json``. The result is always labelled as sample data: status
SAMPLE, quality SYNTHETIC, source kind fixture, and a summary that starts with
"Sample data, not connected". A fixture has no real date, so ``as_of`` is set to the
run date (with a warning) and the sample can never be mistaken for look-ahead data.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from mirofish.contracts.base import DataQuality, utcnow
from mirofish.contracts.context_in import ConnectionStatus, ContextSlice, Envelope, SourceKind
from mirofish.contracts.scope import Scope
from mirofish.context._common import not_connected, one_line, rewrite

SAMPLE_PREFIX = "Sample data, not connected"
BUNDLE_FILE = "context_bundle_sample.json"


class FixtureAdapter:
    def __init__(self, slice_: ContextSlice | str, fixtures_dir: Path | str | None = None) -> None:
        from mirofish.context.config import DEFAULT_FIXTURES_DIR

        self.slice = ContextSlice(slice_)
        self.dir = Path(fixtures_dir) if fixtures_dir else DEFAULT_FIXTURES_DIR

    # -- loading ---------------------------------------------------------------
    def _raw(self) -> dict[str, Any] | None:
        one = self.dir / f"{self.slice.value}.json"
        if one.is_file():
            return json.loads(one.read_text(encoding="utf-8"))
        bundle = self.dir / BUNDLE_FILE
        if bundle.is_file():
            doc = json.loads(bundle.read_text(encoding="utf-8"))
            inner = doc.get(self.slice.value)
            if isinstance(inner, dict):
                return inner
        return None

    def get(self, scope: Scope, as_of: date) -> Envelope:
        try:
            raw = self._raw()
            if raw is None:
                return not_connected(self.slice, f"no sample file for '{self.slice.value}' in {self.dir}")
            raw = dict(raw)
            raw.pop("_fixture", None)
            env = Envelope.model_validate(raw)
            if env.slice is not self.slice:
                return not_connected(self.slice, f"sample file holds slice '{env.slice.value}', not '{self.slice.value}'")
            if env.status is ConnectionStatus.NOT_CONNECTED:
                return not_connected(self.slice, "sample file is itself marked not connected")
            src = env.source
            assert src is not None  # SAMPLE/CONNECTED always carry a source
            note = f"{SAMPLE_PREFIX}; dated to the run date for layout only. Not a real reading."
            return rewrite(
                env,
                status=ConnectionStatus.SAMPLE.value,
                quality=DataQuality.SYNTHETIC.value,
                source={"kind": SourceKind.FIXTURE.value, "name": src.name, "version": src.version},
                as_of=as_of.isoformat(),
                max_age_days=None,
                fetched_at=utcnow().isoformat(),
                summary=one_line(f"{SAMPLE_PREFIX} ({scope.label()}). {env.summary}"),
                warnings=[note] + [w for w in env.warnings if w != note],
                limitations=list(env.limitations) or ["Sample data. Descriptive context only."],
            )
        except Exception as exc:  # noqa: BLE001 - a damaged sample must not crash a run
            return not_connected(self.slice, f"sample for '{self.slice.value}' unreadable ({type(exc).__name__}: {exc})")
