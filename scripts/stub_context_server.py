"""Stub context server: serves SAMPLE envelopes over the HTTP contract in docs/context_api.md.

Used by tests and demos to prove the http path of the context chain without another
team's agent. It answers with the fixtures in tests/fixtures/context (status SAMPLE,
quality SYNTHETIC), never with invented "live" data.

    POST /context   {"schema_version":"1.0","slice":"cycle","scope_key":"nifty50","as_of":"2026-10-09"}
    GET  /health

Run:   python scripts/stub_context_server.py --port 8765
Then set http.enabled: true in config/context.yaml (or a copy passed as config_path).
Needs the api extra (fastapi, uvicorn).
"""

import argparse
from collections.abc import Callable
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from mirofish.context.adapters.fixture import FixtureAdapter
from mirofish.contracts.context_in import SCHEMA_VERSION, ContextSlice, Envelope
from mirofish.contracts.scope import Scope

Provider = Callable[[ContextSlice, Scope, date], Envelope]


class ContextRequest(BaseModel):
    schema_version: str = SCHEMA_VERSION
    slice: str
    scope_key: str
    as_of: date


def create_app(fixtures_dir: Path | str | None = None, provider: Provider | None = None) -> FastAPI:
    """``provider(slice, scope, as_of) -> Envelope`` replaces the fixtures (tests use this
    to play a service that returns real-looking or deliberately broken envelopes)."""
    app = FastAPI(title="MiroFish stub context server")

    def serve(sl: ContextSlice, scope: Scope, as_of: date) -> Envelope:
        if provider is not None:
            return provider(sl, scope, as_of)
        return FixtureAdapter(sl, fixtures_dir).get(scope, as_of)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "schema_version": SCHEMA_VERSION, "slices": [s.value for s in ContextSlice]}

    @app.post("/context")
    def context(req: ContextRequest) -> dict:
        if req.schema_version != SCHEMA_VERSION:
            raise HTTPException(400, f"unsupported schema_version {req.schema_version!r}; this server speaks {SCHEMA_VERSION!r}")
        try:
            sl = ContextSlice(req.slice)
        except ValueError:
            raise HTTPException(422, f"unknown slice {req.slice!r}") from None
        try:
            scope = Scope.from_key(req.scope_key)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return serve(sl, scope, req.as_of).model_dump(mode="json")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
