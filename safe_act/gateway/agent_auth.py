"""Cryptographically signed short-lived Agent Role Tokens.

Uses a dedicated `SAFE_ACT_ROLE_SIGNING_KEY` mounted from GCP Secret Manager—
strictly separated from PayPal credentials and Ed25519 capability signing keys,
with zero hardcoded fallback literals.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import time
from typing import Any

import jwt

VALID_AGENT_ROLES = {"LedgerAnalyst", "DeviceContextAnalyst", "MonolithicFraudAgent"}
_EPHEMERAL_DEV_ROLE_KEY = secrets.token_hex(32)


def _role_signing_key() -> str:
    seed = os.getenv("SAFE_ACT_ROLE_SIGNING_KEY", "").strip()
    if not seed:
        if os.getenv("SAFE_ACT_ENV", "local").strip().lower() == "gcp":
            raise RuntimeError("SAFE_ACT_ROLE_SIGNING_KEY must be mounted from Secret Manager in GCP")
        seed = _EPHEMERAL_DEV_ROLE_KEY
    return hashlib.sha256(f"safeact-agent-role-v2:{seed}".encode("utf-8")).hexdigest()


def issue_agent_role_token(role: str, tx_id: str, ttl_s: int = 120) -> str:
    if role not in VALID_AGENT_ROLES:
        raise ValueError(f"Unknown agent role: {role}")
    now = int(time.time())
    payload = {
        "sub": role,
        "tx_id": str(tx_id),
        "aud": "safe-act-control-tools",
        "iat": now,
        "exp": now + ttl_s,
    }
    return jwt.encode(payload, _role_signing_key(), algorithm="HS256")


def verify_agent_role_token(
    token: str | None,
    expected_roles: set[str],
    expected_tx_id: str | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    if not token:
        return False, "missing_agent_role_token", {}
    try:
        claims = jwt.decode(
            token.strip(),
            _role_signing_key(),
            algorithms=["HS256"],
            audience="safe-act-control-tools",
        )
    except Exception as exc:
        return False, f"invalid_agent_role_token:{exc}", {}
    role = str(claims.get("sub", ""))
    if role not in expected_roles:
        return False, f"unauthorized_role:{role}", claims
    if expected_tx_id and str(claims.get("tx_id")) != str(expected_tx_id):
        return False, f"tx_scope_mismatch:{claims.get('tx_id')}!={expected_tx_id}", claims
    return True, "ok", claims
