"""Zero-dependency Cloud Run OIDC ID-token fetcher via GCP Metadata Server."""
from __future__ import annotations

import httpx

_METADATA_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"


def cloud_run_id_headers(target_url: str) -> dict[str, str]:
    base = (target_url or "").rstrip("/")
    if not base.startswith("https://") or ".run.app" not in base:
        return {}
    try:
        resp = httpx.get(
            _METADATA_URL,
            params={"audience": base, "format": "full"},
            headers={"Metadata-Flavor": "Google"},
            timeout=5.0,
        )
        if resp.status_code == 200 and resp.text.strip():
            return {"Authorization": f"Bearer {resp.text.strip()}"}
    except Exception:
        pass
    try:
        import google.auth.transport.requests
        import google.oauth2.id_token

        req = google.auth.transport.requests.Request()
        tok = google.oauth2.id_token.fetch_id_token(req, base)
        return {"Authorization": f"Bearer {tok}"}
    except Exception:
        return {}
