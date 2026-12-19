"""Test helper: a synchronous httpx transport that calls an ASGI app in-process.

No port, no thread, no server. ``httpx.ASGITransport`` is async only, and the context
builder is synchronous, so this runs the app to completion for each request.

    client = httpx.Client(transport=SyncASGITransport(app), base_url="http://stub")
    HttpAdapter("cycle", "http://stub", client=client)
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx


class SyncASGITransport(httpx.BaseTransport):
    def __init__(self, app: Any) -> None:
        self.app = app

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path.split(b"?")[0],
            "query_string": request.url.query,
            "root_path": "",
            "headers": [(k.lower(), v) for k, v in request.headers.raw],
            "server": (request.url.host, request.url.port or 80),
            "client": ("127.0.0.1", 0),
        }

        async def call() -> tuple[int, list[tuple[bytes, bytes]], bytes]:
            sent = False
            status, headers, chunks = 500, [], []

            async def receive() -> dict[str, Any]:
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                nonlocal status, headers
                if message["type"] == "http.response.start":
                    status, headers = message["status"], list(message.get("headers", []))
                elif message["type"] == "http.response.body":
                    chunks.append(message.get("body", b""))

            await self.app(scope, receive, send)
            return status, headers, b"".join(chunks)

        status, headers, content = asyncio.run(call())
        return httpx.Response(status, headers=headers, content=content, request=request)
