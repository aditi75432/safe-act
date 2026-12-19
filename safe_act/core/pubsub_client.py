"""Lightweight Google Cloud Pub/Sub REST publisher using Cloud Run Metadata Server / ADC."""
from __future__ import annotations

import base64
import json
import os
from typing import Any

import httpx

_META_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"


def _access_token() -> str:
    try:
        r = httpx.get(_META_TOKEN_URL, headers={"Metadata-Flavor": "Google"}, timeout=4.0)
        if r.status_code == 200:
            tok = (r.json() or {}).get("access_token", "")
            if tok:
                return tok
    except Exception:
        pass
    try:
        import google.auth
        import google.auth.transport.requests

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/pubsub"])
        creds.refresh(google.auth.transport.requests.Request())
        return creds.token or ""
    except Exception:
        return ""


def publish_event_message(payload: dict[str, Any], attributes: dict[str, str] | None = None) -> dict[str, Any]:
    """Publish a JSON event to Google Cloud Pub/Sub topic `safe-act-live-events`."""
    project = os.getenv("GCP_PROJECT_ID", "").strip()
    topic = os.getenv("PUBSUB_TOPIC", "safe-act-live-events").strip()
    if os.getenv("SAFE_ACT_ENV", "local").strip().lower() != "gcp" or not project:
        return {"published": False, "mode": "local_noop", "topic": topic}

    token = _access_token()
    if not token:
        return {"published": False, "error": "missing_gcp_access_token", "topic": topic}

    data_b64 = base64.b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    msg: dict[str, Any] = {"data": data_b64}
    if attributes:
        msg["attributes"] = {str(k): str(v) for k, v in attributes.items()}

    url = f"https://pubsub.googleapis.com/v1/projects/{project}/topics/{topic}:publish"
    try:
        resp = httpx.post(
            url,
            json={"messages": [msg]},
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            timeout=10.0,
        )
        if resp.status_code == 200:
            ids = (resp.json() or {}).get("messageIds") or []
            return {"published": True, "message_id": ids[0] if ids else None, "topic": topic}
        return {"published": False, "status_code": resp.status_code, "detail": resp.text[:240], "topic": topic}
    except Exception as exc:
        return {"published": False, "error": f"{type(exc).__name__}: {exc}", "topic": topic}
