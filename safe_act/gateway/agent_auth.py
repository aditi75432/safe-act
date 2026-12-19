"""Cryptographically signed short-lived Agent Role Tokens.

Replaces client-declared `X-Agent-Role` headers with HMAC-SHA256 signed JWTs
minted for a specific agent identity and transaction scope, verified at the
Tier-2 Control Plane before serving zone-isolated evidence.
"""
from __future__ import annotations

import hashlib
import os
import time
from typing import Any

import jwt

VALID_AGENT_ROLES = {"LedgerAnalyst", "DeviceContextAnalyst", "MonolithicFraudAgent"}


def _role_signing_key() -> str:
    seed = os.getenv("ECA_PRIV_KEY_PEM") or os.getenv("PAYPAL_CLIENT_SECRET") or "safe-act-role-signing-secret"
    return hashlib.sha256(f"safeact-agent-role-v1:{seed}".encode("utf-8")).hexdigest()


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


def verify_agent_role_token(token: str | None, expected_roles: set[str], expected_tx_id: str | None = None) -> tuple[bool, str, dict[str, Any]]:
    if not token:
        return False, "missing_agent_role_token", {}
    try:
        claims = jwt.decode(token.strip(), _role_signing_key(), algorithms=["HS256"], audience="safe-act-control-tools")
    except Exception as exc:
        return False, f"invalid_agent_role_token:{exc}", {}
    role = str(claims.get("sub", ""))
    if role not in expected_roles:
        return False, f"unauthorized_role:{role}", claims
    if expected_tx_id and str(claims.get("tx_id")) != str(expected_tx_id):
        return False, f"tx_scope_mismatch:{claims.get('tx_id')}!={expected_tx_id}", claims
    return True, "ok", claims
