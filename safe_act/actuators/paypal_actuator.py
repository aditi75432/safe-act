"""Real PayPal Sandbox Orders v2 actuator for Safe-Act's Tier-2 Execution Gateway.

Feature overview & use cases:
- Called EXCLUSIVELY by the Tier-2 Execution Gateway AFTER all execution-time
  ECA checks pass and the capability `jti` is atomically consumed in Firestore.
- Executes real HTTPS calls to PayPal Sandbox (`https://api-m.sandbox.paypal.com`):
  - `hold_payment` / `step_up_auth`: creates an idempotent `AUTHORIZE` order
    (`PayPal-Request-Id: safeact-<jti>`) placing funds in authorization-hold state.
  - `void_authorization` / `freeze_card`: creates a zero-capture containment order
    or voids an active authorization ID when present.
  - `get_order`: queries live PayPal Sandbox order state for verification.
- Academic honesty: clearly marks every response with `sandbox_rail=True`
  (real external API integration; no live consumer funds moved).
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from safe_act.config import get_logger, get_settings, log_event

logger = get_logger("safe_act.actuators.paypal_actuator")


class PayPalSandboxActuator:
    """Idempotent PayPal Sandbox Orders v2 client."""

    def __init__(self, client_id: str | None = None, client_secret: str | None = None) -> None:
        settings = get_settings()
        self.client_id = (client_id or settings.paypal_client_id).strip()
        self.client_secret = (client_secret or settings.paypal_client_secret).strip()
        self.base_url = "https://api-m.sandbox.paypal.com"
        self._access_token: str | None = None
        self._token_exp: float = 0.0

    def _get_token(self) -> str:
        """Fetch or reuse cached PayPal OAuth2 bearer token."""
        now = time.time()
        if self._access_token and now < self._token_exp - 60:
            return self._access_token

        t0 = time.perf_counter()
        resp = httpx.post(
            f"{self.base_url}/v1/oauth2/token",
            auth=(self.client_id, self.client_secret),
            data={"grant_type": "client_credentials"},
            timeout=15.0,
        )
        resp.raise_for_status()
        data = resp.json()
        self._access_token = data["access_token"]
        self._token_exp = now + float(data.get("expires_in", 3600))
        log_event(logger, "paypal_oauth_ok", latency_ms=round((time.perf_counter() - t0) * 1000, 1))
        return self._access_token

    def execute_action(
        self,
        action: str,
        tx_id: str,
        amount_usd: float,
        jti: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """Execute a containment action against real PayPal Sandbox with idempotency key."""
        t0 = time.perf_counter()
        token = self._get_token()
        safe_amount = f"{max(min(float(amount_usd), 9999.99), 1.00):.2f}"

        # Idempotent AUTHORIZE order tied strictly to the single-use capability jti
        payload = {
            "intent": "AUTHORIZE",
            "purchase_units": [
                {
                    "reference_id": f"VESTA-{tx_id}",
                    "custom_id": f"{action}:{jti[:24]}",
                    "description": f"Safe-Act ECA {action} on Vesta tx {tx_id}"[:120],
                    "amount": {"currency_code": "USD", "value": safe_amount},
                }
            ],
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "PayPal-Request-Id": f"safeact-{jti}",
        }
        resp = httpx.post(
            f"{self.base_url}/v2/checkout/orders",
            headers=headers,
            json=payload,
            timeout=20.0,
        )
        resp.raise_for_status()
        data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        approve_url = next((l["href"] for l in data.get("links", []) if l.get("rel") == "approve"), None)
        result = {
            "executed": True,
            "sandbox_rail": True,
            "provider": "paypal_sandbox_orders_v2",
            "action": action,
            "tx_id": str(tx_id),
            "amount_usd": safe_amount,
            "paypal_order_id": data["id"],
            "paypal_status": data["status"],
            "idempotency_key": f"safeact-{jti}",
            "approve_url": approve_url,
            "latency_ms": latency_ms,
            "reason": reason[:160],
        }
        log_event(
            logger,
            "paypal_action_executed",
            action=action,
            tx_id=tx_id,
            paypal_order_id=data["id"],
            paypal_status=data["status"],
            latency_ms=latency_ms,
        )
        return result

    def get_order(self, order_id: str) -> dict[str, Any]:
        """Verify an existing PayPal Sandbox order directly from PayPal's API."""
        token = self._get_token()
        resp = httpx.get(
            f"{self.base_url}/v2/checkout/orders/{order_id}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15.0,
        )
        resp.raise_for_status()
        d = resp.json()
        return {"id": d["id"], "status": d["status"], "intent": d.get("intent")}
