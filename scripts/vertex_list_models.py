#!/usr/bin/env python3
"""Diagnostic: check Vertex AI API enablement and hit the real endpoint directly.

    .venv/bin/python scripts/vertex_list_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    from mirofish.core.config import get_config

    config = get_config()
    sa_path = config.secret("VERTEX_SERVICE_ACCOUNT_FILE") or config.get(
        "llm.vertex.service_account_file"
    )
    project = config.secret("VERTEX_PROJECT") or config.get("llm.vertex.project")
    location = config.secret("VERTEX_LOCATION") or config.get("llm.vertex.location")

    sa_file = Path(sa_path).expanduser()
    if not sa_file.is_absolute():
        sa_file = (config.root / sa_file).resolve()

    from google.oauth2 import service_account
    import google.auth.transport.requests
    import httpx

    credentials = service_account.Credentials.from_service_account_file(
        str(sa_file), scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    credentials.refresh(google.auth.transport.requests.Request())
    token = credentials.token
    headers = {"Authorization": f"Bearer {token}"}

    print("=== 1. Is the Vertex AI API enabled for this project? ===")
    su_url = (
        f"https://serviceusage.googleapis.com/v1/projects/{project}"
        f"/services/aiplatform.googleapis.com"
    )
    resp = httpx.get(su_url, headers=headers, timeout=30)
    print(f"status: {resp.status_code}")
    print(resp.text[:1500])
    print()

    print("=== 2. Does the project have billing enabled? ===")
    bill_url = f"https://cloudbilling.googleapis.com/v1/projects/{project}/billingInfo"
    resp = httpx.get(bill_url, headers=headers, timeout=30)
    print(f"status: {resp.status_code}")
    print(resp.text[:1500])
    print()

    print("=== 3. Direct generateContent call (real endpoint) ===")
    model = "gemini-1.5-flash-002"
    gc_url = (
        f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}"
        f"/locations/{location}/publishers/google/models/{model}:generateContent"
    )
    body = {"contents": [{"role": "user", "parts": [{"text": "say hi in one word"}]}]}
    resp = httpx.post(gc_url, headers=headers, json=body, timeout=30)
    print(f"POST {gc_url}")
    print(f"status: {resp.status_code}")
    print(resp.text[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
