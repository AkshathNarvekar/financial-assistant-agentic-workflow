"""HTTP adapter and the stub context server, in process (no port, no thread)."""

from __future__ import annotations

import importlib.util
import json
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest

pytest.importorskip("fastapi")

from mirofish.context.adapters import HttpAdapter  # noqa: E402
from mirofish.context.testing import SyncASGITransport  # noqa: E402
from mirofish.contracts import (  # noqa: E402
    ConnectionStatus, ContextSlice, DataQuality, Envelope, Scope, Source,
)

from test_context_support import FIXTURES, RUN, SCOPES  # noqa: E402

STUB = Path(__file__).resolve().parents[2] / "scripts" / "stub_context_server.py"
BASE = "http://stub.test"


def load_stub():
    spec = importlib.util.spec_from_file_location("stub_context_server", STUB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def client_for(app) -> httpx.Client:
    return httpx.Client(transport=SyncASGITransport(app))


def real_env(slice_="cycle", as_of=RUN, **kw) -> Envelope:
    base = dict(
        slice=slice_, status="CONNECTED", source=Source(kind="http", name="their_agent", version="2.1"),
        quality="LIVE", as_of=as_of, summary="Their agent says something plain.", max_age_days=5,
    )
    base.update(kw)
    return Envelope(**base)


def app_returning(payload, status=200):
    """A tiny app that answers POST /context with a fixed body, whatever the request."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    app = FastAPI()

    @app.post("/context")
    def ctx():
        return JSONResponse(payload, status_code=status)

    return app


def get_via(app, slice_="cycle", scope=SCOPES[1], as_of=RUN):
    return HttpAdapter(slice_, BASE, client=client_for(app)).get(scope, as_of)


# ------------------------------------------------------------------ the stub server
def test_stub_health_and_context_roundtrip():
    stub = load_stub()
    app = stub.create_app(FIXTURES)
    c = client_for(app)
    h = c.get(f"{BASE}/health").json()
    assert h["status"] == "ok" and h["schema_version"] == "1.0" and "cycle" in h["slices"]
    for scope in SCOPES:
        for s in ContextSlice:
            env = HttpAdapter(s, BASE, client=c).get(scope, RUN)
            assert env.status is ConnectionStatus.SAMPLE and env.quality is DataQuality.SYNTHETIC
            assert env.slice is s and env.summary.startswith("Sample data, not connected")


def test_stub_error_replies():
    stub = load_stub()
    c = client_for(stub.create_app(FIXTURES))
    ok = {"schema_version": "1.0", "slice": "cycle", "scope_key": "universe", "as_of": "2026-10-20"}
    assert c.post(f"{BASE}/context", json=ok).status_code == 200
    assert c.post(f"{BASE}/context", json={**ok, "slice": "weather"}).status_code == 422
    assert c.post(f"{BASE}/context", json={**ok, "scope_key": "planet:mars"}).status_code == 422
    assert c.post(f"{BASE}/context", json={**ok, "schema_version": "9.9"}).status_code == 400
    assert c.post(f"{BASE}/context", json={**ok, "as_of": "yesterday"}).status_code == 422


def test_stub_request_body_matches_the_documented_contract():
    seen = {}

    def provider(sl, scope, as_of):
        seen.update(slice=sl.value, scope_key=scope.key(), as_of=as_of.isoformat())
        return real_env(sl.value, as_of)

    stub = load_stub()
    env = get_via(stub.create_app(provider=provider), "breadth", Scope(kind="SECTOR", sector="Energy"))
    assert seen == {"slice": "breadth", "scope_key": "sector:Energy", "as_of": "2026-10-20"}
    assert env.status is ConnectionStatus.CONNECTED


# ------------------------------------------------------------------ accepted replies
def test_real_reply_is_connected_and_source_kind_is_http():
    stub = load_stub()
    env = get_via(stub.create_app(provider=lambda sl, sc, d: real_env(sl.value, d, source=Source(kind="builtin", name="x", version="1"))))
    assert env.status is ConnectionStatus.CONNECTED
    assert env.source.kind.value == "http" and env.source.name == "x"


# ------------------------------------------------------------------ rejected replies
def reject(app, why, **kw):
    env = get_via(app, **kw)
    assert env.status is ConnectionStatus.NOT_CONNECTED and env.quality is DataQuality.MISSING
    assert env.warnings and why in env.warnings[0], env.warnings
    return env


def test_schema_version_mismatch_rejected():
    doc = real_env().model_dump(mode="json")
    doc["schema_version"] = "2.0"
    reject(app_returning(doc), "schema_version mismatch")
    del doc["schema_version"]
    reject(app_returning(doc), "schema_version mismatch")


def test_future_dated_envelope_rejected_as_look_ahead():
    doc = real_env(as_of=RUN + timedelta(days=1)).model_dump(mode="json")
    reject(app_returning(doc), "look-ahead")


def test_envelope_older_than_its_own_limit_rejected():
    doc = real_env(as_of=RUN - timedelta(days=30), max_age_days=5).model_dump(mode="json")
    reject(app_returning(doc), "days old")


def test_connected_claim_on_synthetic_data_rejected():
    doc = real_env(quality="SYNTHETIC").model_dump(mode="json")
    reject(app_returning(doc), "synthetic")


def test_missing_as_of_rejected():
    doc = real_env().model_dump(mode="json")
    doc["as_of"] = None
    reject(app_returning(doc), "no as_of")


def test_wrong_slice_invalid_envelope_and_junk_rejected():
    reject(app_returning(real_env("macro").model_dump(mode="json")), "not 'cycle'")
    bad = real_env().model_dump(mode="json")
    bad["surprise"] = 1                                   # extra fields are forbidden
    reject(app_returning(bad), "not a valid Envelope")
    reject(app_returning(["a", "list"]), "not a JSON object")


def test_service_reporting_not_connected_falls_through():
    doc = {"schema_version": "1.0", "slice": "cycle", "status": "NOT_CONNECTED", "quality": "MISSING",
           "warnings": ["engine offline"]}
    reject(app_returning(doc), "engine offline")


def test_http_error_statuses_and_non_json():
    reject(app_returning({"detail": "boom"}, status=500), "HTTP 500")
    reject(app_returning({"detail": "nope"}, status=404), "HTTP 404")
    from fastapi import FastAPI
    from fastapi.responses import PlainTextResponse

    app = FastAPI()
    app.post("/context")(lambda: PlainTextResponse("<html>oops</html>"))
    reject(app, "not JSON")


def test_transport_failure_and_timeout_never_raise():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    for handler, why in ((refuse, "ConnectError"), (slow, "timed out")):
        c = httpx.Client(transport=httpx.MockTransport(handler))
        env = HttpAdapter("cycle", BASE, timeout_s=0.5, client=c).get(SCOPES[0], RUN)
        assert env.status is ConnectionStatus.NOT_CONNECTED and why in env.warnings[0]
    # a real connection to a closed port, with no injected client
    env = HttpAdapter("cycle", "http://127.0.0.1:9", timeout_s=0.5).get(SCOPES[0], RUN)
    assert env.status is ConnectionStatus.NOT_CONNECTED


def test_request_json_has_schema_version():
    got = {}

    def handler(request):
        got.update(json.loads(request.content))
        return httpx.Response(200, json=real_env().model_dump(mode="json"))

    c = httpx.Client(transport=httpx.MockTransport(handler))
    HttpAdapter("cycle", BASE + "/", client=c).get(Scope(kind="STOCK", symbol="hdfcbank.ns"), date(2026, 10, 20))
    assert got == {"schema_version": "1.0", "slice": "cycle", "scope_key": "stock:HDFCBANK", "as_of": "2026-10-20"}
