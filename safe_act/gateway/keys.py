"""Ed25519 signing & verification key loader backed by Google Cloud Secret Manager.

Feature overview & use cases:
- Separates signing authority (PDP holds private key) from verification authority
  (Gateway holds public key only; Tier-1 Agent holds neither).
- Resolution order:
  1. Cloud Run Secret Manager env mount (`ECA_PRIV_KEY_PEM` / `ECA_PUB_KEY_PEM`).
  2. Live Google Cloud Secret Manager API (`eca-ed25519-priv` / `eca-ed25519-pub`)
     using Application Default Credentials (works both locally and on GCP).
"""
from __future__ import annotations

import os
from functools import lru_cache

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from google.cloud import secretmanager

from safe_act.config import get_logger, get_settings, log_event

logger = get_logger("safe_act.gateway.keys")


def _fetch_secret_bytes(secret_name: str, env_var: str) -> bytes:
    """Read PEM bytes from Cloud Run mounted env var or live Secret Manager API."""
    env_val = os.getenv(env_var, "").strip()
    if env_val:
        log_event(logger, "key_loaded_from_env_mount", secret_name=secret_name)
        return env_val.encode("utf-8")

    settings = get_settings()
    client = secretmanager.SecretManagerServiceClient()
    resource = f"projects/{settings.gcp_project_id}/secrets/{secret_name}/versions/latest"
    resp = client.access_secret_version(request={"name": resource})
    log_event(logger, "key_loaded_from_secret_manager", secret_name=secret_name, project=settings.gcp_project_id)
    return resp.payload.data


@lru_cache(maxsize=1)
def load_pdp_private_key() -> Ed25519PrivateKey:
    """Load the Ed25519 private signing key (PDP authority ONLY)."""
    pem = _fetch_secret_bytes("eca-ed25519-priv", "ECA_PRIV_KEY_PEM")
    key = serialization.load_pem_private_key(pem, password=None)
    assert isinstance(key, Ed25519PrivateKey), "Expected Ed25519PrivateKey"
    return key


@lru_cache(maxsize=1)
def load_gateway_public_key() -> Ed25519PublicKey:
    """Load the Ed25519 public verification key (Gateway authority)."""
    pem = _fetch_secret_bytes("eca-ed25519-pub", "ECA_PUB_KEY_PEM")
    key = serialization.load_pem_public_key(pem)
    assert isinstance(key, Ed25519PublicKey), "Expected Ed25519PublicKey"
    return key
