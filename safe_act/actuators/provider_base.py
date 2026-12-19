"""Provider-agnostic PaymentProvider interface with UNKNOWN timeout recovery & webhook dedup.

Decouples Safe-Act's Three-State Execution Protocol (Approval A, Merchant M, Provider P)
from any single payment processor so PayPal Sandbox, Stripe Test Mode, or fault-injected
test harnesses implement identical lifecycle semantics.
"""
from __future__ import annotations

import hashlib
import hmac
import time
from abc import ABC, abstractmethod
from typing import Any


class PaymentProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    def get_authorization(self, authorization_id: str) -> dict[str, Any]:
        """Return authoritative live provider state: CREATED | CAPTURED | VOIDED | EXPIRED | UNKNOWN."""

    @abstractmethod
    def capture(self, authorization_id: str, amount_usd: float, idempotency_key: str) -> dict[str, Any]:
        """Submit capture with stable provider idempotency key."""

    @abstractmethod
    def void(self, authorization_id: str, idempotency_key: str) -> dict[str, Any]:
        """Submit void/cancel with stable provider idempotency key."""

    def reconcile(self, authorization_id: str, intended_action: str) -> dict[str, Any]:
        """Query authoritative provider state after an UNKNOWN/timeout outcome before any retry."""
        live = self.get_authorization(authorization_id)
        status = str(live.get("status", "UNKNOWN")).upper()
        if intended_action == "capture_payment":
            if status == "CAPTURED":
                resolution = "ALREADY_SUCCEEDED_DO_NOT_RETRY"
            elif status == "CREATED":
                resolution = "NOT_EXECUTED_SAFE_TO_REVALIDATE_AND_RETRY"
            else:
                resolution = f"TERMINAL_PROVIDER_STATE_{status}"
        elif intended_action == "void_authorization":
            if status == "VOIDED":
                resolution = "ALREADY_SUCCEEDED_DO_NOT_RETRY"
            elif status == "CREATED":
                resolution = "NOT_EXECUTED_SAFE_TO_REVALIDATE_AND_RETRY"
            else:
                resolution = f"TERMINAL_PROVIDER_STATE_{status}"
        else:
            resolution = f"OBSERVED_{status}"
        return {
            "provider": self.provider_name,
            "authorization_id": authorization_id,
            "live_status": status,
            "intended_action": intended_action,
            "resolution": resolution,
            "reconciled_ts": time.time(),
        }

    @staticmethod
    def verify_hmac_webhook(payload_bytes: bytes, signature_hex: str, secret: str) -> bool:
        expected = hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, (signature_hex or "").strip())
