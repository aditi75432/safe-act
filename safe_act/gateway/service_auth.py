"""Strict Zero-Trust Service-to-Service OIDC Identity Verification for Tier-2 Control Plane.

Enforces least-privilege caller separation between:
- `dashboard` (`safe-act-dashboard-sa`): public operator/judge proxy.
- `pubsub` (`safe-act-pubsub-sa`): authenticated Google Cloud Pub/Sub push invoker;
  restricted strictly to `/internal/events/process` and `/internal/events/sweep`.
- `agent` (`safe-act-agent-sa`): untrusted Tier-1 LLM container; restricted strictly to
  read-only split evidence tools (`/tools/*`), untrusted action proposals (`/proposals`),
  and Loop B non-LLM inspect/evaluate tools (`/learning/tools/*`).
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Iterable

from fastapi import HTTPException, Request


@lru_cache(maxsize=1)
def _google_transport_request():
    import google.auth.transport.requests
    return google.auth.transport.requests.Request()


def _expected_service_accounts() -> dict[str, str]:
    project = os.getenv("GCP_PROJECT_ID", "").strip()
    return {
        "dashboard": os.getenv(
            "DASHBOARD_SA_EMAIL",
            f"safe-act-dashboard-sa@{project}.iam.gserviceaccount.com" if project else "",
        ).strip().lower(),
        "agent": os.getenv(
            "AGENT_SA_EMAIL",
            f"safe-act-agent-sa@{project}.iam.gserviceaccount.com" if project else "",
        ).strip().lower(),
        "control": os.getenv(
            "CONTROL_SA_EMAIL",
            f"safe-act-control-sa@{project}.iam.gserviceaccount.com" if project else "",
        ).strip().lower(),
        "pubsub": os.getenv(
            "PUBSUB_SA_EMAIL",
            f"safe-act-pubsub-sa@{project}.iam.gserviceaccount.com" if project else "",
        ).strip().lower(),
    }


def resolve_caller_role(request: Request) -> str:
    """Resolve authenticated caller identity via Google OIDC ID token in GCP."""
    env = os.getenv("SAFE_ACT_ENV", "local").strip().lower()
    if env != "gcp":
        test_caller = (request.headers.get("x-safeact-test-caller") or "").strip().lower()
        return test_caller if test_caller in {"dashboard", "agent", "control", "pubsub"} else "dashboard"

    auth = (request.headers.get("authorization") or "").strip()
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Cloud Run OIDC Bearer token")
    token = auth.removeprefix("Bearer ").strip()

    try:
        import google.oauth2.id_token
        claims = google.oauth2.id_token.verify_oauth2_token(token, _google_transport_request())
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid Cloud Run OIDC token: {type(exc).__name__}")

    if claims.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
        raise HTTPException(status_code=401, detail="Invalid OIDC issuer")
    if not claims.get("email_verified"):
        raise HTTPException(status_code=401, detail="Unverified OIDC email claim")

    aud = str(claims.get("aud") or "")
    if not (aud.startswith("https://safe-act-control-") and aud.endswith(".run.app")):
        raise HTTPException(status_code=403, detail="OIDC audience does not match safe-act-control")

    email = str(claims.get("email") or "").strip().lower()
    sa_map = _expected_service_accounts()
    for role, expected_email in sa_map.items():
        if expected_email and email == expected_email:
            return role
    raise HTTPException(status_code=403, detail=f"Unauthorized service account caller: {email}")


def _make_caller_dep(allowed_roles: Iterable[str]):
    allowed = set(allowed_roles)

    def _dep(request: Request) -> str:
        role = resolve_caller_role(request)
        if role not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Caller identity '{role}' is not permitted on {request.url.path}",
            )
        return role

    return _dep


require_dashboard_caller = _make_caller_dep({"dashboard", "control"})
require_agent_or_dashboard_caller = _make_caller_dep({"agent", "dashboard", "control"})
require_pubsub_or_dashboard_caller = _make_caller_dep({"pubsub", "dashboard", "control"})
