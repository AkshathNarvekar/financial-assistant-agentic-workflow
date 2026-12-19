"""HTTP adapter: ask another agent's service for one slice.

Contract (full text in docs/context_api.md):

    POST {base_url}/context
    {"schema_version": "1.0", "slice": "cycle", "scope_key": "nifty50", "as_of": "2026-10-09"}
    -> 200 with an Envelope as JSON

Anything else is a failure, and a failure is never an exception: the adapter returns a
NOT_CONNECTED envelope whose ``warnings`` say why, and the builder moves to the next
adapter in the chain. Rejected: transport errors and timeouts, non-200 replies, replies
that are not JSON or not a valid Envelope, a different ``schema_version``, an envelope
for another slice, and any point-in-time problem (no as_of, as_of after the run date,
older than its own max_age_days, CONNECTED claims on synthetic data).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import httpx
from pydantic import ValidationError

from mirofish.context._common import not_connected, rewrite
from mirofish.contracts.context_in import (
    SCHEMA_VERSION,
    ConnectionStatus,
    ContextSlice,
    Envelope,
    SourceKind,
)
from mirofish.contracts.scope import Scope


class HttpAdapter:
    def __init__(
        self,
        slice_: ContextSlice | str,
        base_url: str,
        timeout_s: float = 3.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.slice = ContextSlice(slice_)
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._client = client          # injectable (tests use an in-process transport)

    def _fail(self, reason: str) -> Envelope:
        return not_connected(self.slice, f"{self.base_url}: {reason}")

    def get(self, scope: Scope, as_of: date) -> Envelope:
        body = {
            "schema_version": SCHEMA_VERSION, "slice": self.slice.value,
            "scope_key": scope.key(), "as_of": as_of.isoformat(),
        }
        url = f"{self.base_url}/context"
        try:
            if self._client is not None:
                resp = self._client.post(url, json=body, timeout=self.timeout_s)
            else:
                with httpx.Client(timeout=self.timeout_s) as client:
                    resp = client.post(url, json=body)
        except httpx.TimeoutException:
            return self._fail(f"timed out after {self.timeout_s:g}s")
        except Exception as exc:  # noqa: BLE001 - connection refused, DNS, TLS, transport bugs
            return self._fail(f"request failed ({type(exc).__name__})")
        if resp.status_code != 200:
            return self._fail(f"HTTP {resp.status_code}")
        try:
            doc: Any = resp.json()
        except ValueError:
            return self._fail("reply is not JSON")
        if not isinstance(doc, dict):
            return self._fail("reply is not a JSON object")
        got = doc.get("schema_version")
        if got != SCHEMA_VERSION:
            return self._fail(f"schema_version mismatch: server sent {got!r}, expected {SCHEMA_VERSION!r}")
        try:
            env = Envelope.model_validate(doc)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first.get("loc", ()))
            return self._fail(f"reply is not a valid Envelope ({where}: {first.get('msg')})")
        if env.slice is not self.slice:
            return self._fail(f"reply is for slice '{env.slice.value}', not '{self.slice.value}'")
        if env.status is ConnectionStatus.NOT_CONNECTED:
            why = "; ".join(env.warnings) or env.summary or "service reports the slice as not connected"
            return self._fail(f"service says not connected ({why})")

        problems = env.check_point_in_time(as_of)
        if env.status is ConnectionStatus.SAMPLE:       # sample data is synthetic by design
            problems = [p for p in problems if "synthetic data" not in p]
        if problems:
            return self._fail("rejected, " + "; ".join(problems))

        src = env.source
        if src is not None and src.kind is not SourceKind.FIXTURE:
            env = rewrite(env, source={"kind": SourceKind.HTTP.value, "name": src.name, "version": src.version})
        return env
