"""Real PayPal Sandbox Orders v2 + Payments v2 actuator for Safe-Act.

Feature overview & use cases:
- Supports the complete two-step merchant payment lifecycle on real PayPal
  Sandbox REST APIs (clearly marked `sandbox_rail=True`, no live consumer funds):
  1. `create_authorize_order`: creates an `intent=AUTHORIZE` order and returns
     PayPal's hosted `approve_url` so a real buyer approves checkout on PayPal.
  2. `authorize_order`: calls `POST /v2/checkout/orders/{order_id}/authorize`
     after buyer approval to obtain a genuine `paypal_authorization_id`.
  3. `get_authorization`: queries `GET /v2/payments/authorizations/{auth_id}`
     so the Tier-2 Gateway verifies live provider state right at T3.
  4. `capture_authorization`: calls `POST /v2/payments/authorizations/{auth_id}/capture`
     with deterministic `PayPal-Request-Id: safeact-cap-{jti}` idempotency key.
  5. `void_authorization`: calls `POST /v2/payments/authorizations/{auth_id}/void`
     with `PayPal-Request-Id: safeact-void-{jti}` (valid on uncaptured holds).
  6. `verify_webhook_signature`: verifies incoming PayPal webhook signatures via
     `POST /v1/notifications/verify-webhook-signature`.
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from safe_act.config import get_logger, get_settings, log_event

logger = get_logger("safe_act.actuators.paypal_actuator")


class PayPalSandboxActuator:
    """Idempotent PayPal Sandbox Orders v2 & Payments v2 client."""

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

    def create_authorize_order(
        self,
        amount_usd: float,
        item_name: str,
        reference_id: str,
        return_url: str,
        cancel_url: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Create a genuine PayPal Checkout order with intent=AUTHORIZE."""
        t0 = time.perf_counter()
        token = self._get_token()
        safe_amt = f"{max(min(float(amount_usd), 9999.99), 1.00):.2f}"
        payload = {
            "intent": "AUTHORIZE",
            "purchase_units": [
                {
                    "reference_id": reference_id[:120],
                    "description": item_name[:120],
                    "amount": {"currency_code": "USD", "value": safe_amt},
                }
            ],
            "payment_source": {
                "paypal": {
                    "experience_context": {
                        "brand_name": "Safe-Act Merchant Store",
                        "landing_page": "LOGIN",
                        "user_action": "PAY_NOW",
                        "return_url": return_url,
                        "cancel_url": cancel_url,
                    }
                }
            },
        }
        resp = httpx.post(
            f"{self.base_url}/v2/checkout/orders",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "PayPal-Request-Id": idempotency_key,
            },
            json=payload,
            timeout=20.0,
        )
        resp.raise_for_status()
        data = resp.json()
        approve_url = next(
            (l["href"] for l in data.get("links", []) if l.get("rel") in ("payer-action", "approve")),
            None,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        log_event(logger, "paypal_order_created", paypal_order_id=data["id"], status=data["status"], latency_ms=latency_ms)
        return {
            "sandbox_rail": True,
            "paypal_order_id": data["id"],
            "paypal_status": data["status"],
            "approve_url": approve_url,
            "amount_usd": safe_amt,
            "latency_ms": latency_ms,
        }

    def authorize_order(self, paypal_order_id: str, idempotency_key: str) -> dict[str, Any]:
        """Authorize a buyer-approved PayPal order and return the genuine authorization ID."""
        t0 = time.perf_counter()
        token = self._get_token()
        resp = httpx.post(
            f"{self.base_url}/v2/checkout/orders/{paypal_order_id}/authorize",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "PayPal-Request-Id": idempotency_key,
            },
            json={},
            timeout=20.0,
        )
        resp.raise_for_status()
        data = resp.json()
        auth_obj = (
            data.get("purchase_units", [{}])[0]
            .get("payments", {})
            .get("authorizations", [{}])[0]
        )
        payer = data.get("payer", {})
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        res = {
            "sandbox_rail": True,
            "paypal_order_id": data.get("id", paypal_order_id),
            "order_status": data.get("status"),
            "paypal_authorization_id": auth_obj.get("id"),
            "authorization_status": auth_obj.get("status"),
            "expiration_time": auth_obj.get("expiration_time"),
            "amount": auth_obj.get("amount"),
            "payer_id": payer.get("payer_id"),
            "payer_email": payer.get("email_address"),
            "latency_ms": latency_ms,
        }
        log_event(
            logger,
            "paypal_order_authorized",
            paypal_order_id=paypal_order_id,
            paypal_authorization_id=res["paypal_authorization_id"],
            authorization_status=res["authorization_status"],
            latency_ms=latency_ms,
        )
        return res

    def get_authorization(self, authorization_id: str) -> dict[str, Any]:
        """Query live authoritative PayPal Payments v2 authorization status at T3."""
        t0 = time.perf_counter()
        token = self._get_token()
        resp = httpx.get(
            f"{self.base_url}/v2/payments/authorizations/{authorization_id}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15.0,
        )
        resp.raise_for_status()
        d = resp.json()
        return {
            "sandbox_rail": True,
            "paypal_authorization_id": d.get("id", authorization_id),
            "status": d.get("status"),  # CREATED | CAPTURED | DENIED | EXPIRED | PARTIALLY_CAPTURED | VOIDED | PENDING
            "amount": d.get("amount"),
            "expiration_time": d.get("expiration_time"),
            "update_time": d.get("update_time"),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def capture_authorization(
        self, authorization_id: str, amount_usd: float, jti: str, final_capture: bool = True
    ) -> dict[str, Any]:
        """Execute a real idempotent PayPal Payments v2 CAPTURE against an authorization."""
        t0 = time.perf_counter()
        token = self._get_token()
        safe_amt = f"{max(float(amount_usd), 0.01):.2f}"
        idem_key = f"safeact-cap-{jti}"
        resp = httpx.post(
            f"{self.base_url}/v2/payments/authorizations/{authorization_id}/capture",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "PayPal-Request-Id": idem_key,
            },
            json={
                "amount": {"currency_code": "USD", "value": safe_amt},
                "final_capture": final_capture,
                "note_to_payer": f"Safe-Act verified capture ({jti[:12]})",
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        d = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        res = {
            "executed": True,
            "sandbox_rail": True,
            "provider": "paypal_sandbox_payments_v2",
            "action": "capture_payment",
            "paypal_authorization_id": authorization_id,
            "paypal_capture_id": d.get("id"),
            "paypal_order_id": d.get("id"),
            "paypal_status": d.get("status"),
            "amount_usd": safe_amt,
            "idempotency_key": idem_key,
            "latency_ms": latency_ms,
        }
        log_event(
            logger,
            "paypal_capture_executed",
            authorization_id=authorization_id,
            capture_id=d.get("id"),
            status=d.get("status"),
            latency_ms=latency_ms,
        )
        return res

    def void_authorization(self, authorization_id: str, jti: str) -> dict[str, Any]:
        """Execute a real idempotent PayPal Payments v2 VOID on an uncaptured authorization."""
        t0 = time.perf_counter()
        token = self._get_token()
        idem_key = f"safeact-void-{jti}"
        resp = httpx.post(
            f"{self.base_url}/v2/payments/authorizations/{authorization_id}/void",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "PayPal-Request-Id": idem_key,
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        # PayPal returns 204 No Content or 200 JSON; re-query provider state to confirm VOIDED
        live = self.get_authorization(authorization_id)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        res = {
            "executed": True,
            "sandbox_rail": True,
            "provider": "paypal_sandbox_payments_v2",
            "action": "void_authorization",
            "paypal_authorization_id": authorization_id,
            "paypal_order_id": authorization_id,
            "paypal_status": live.get("status", "VOIDED"),
            "idempotency_key": idem_key,
            "latency_ms": latency_ms,
        }
        log_event(
            logger,
            "paypal_void_executed",
            authorization_id=authorization_id,
            status=res["paypal_status"],
            latency_ms=latency_ms,
        )
        return res

    def verify_webhook_signature(
        self, webhook_id: str, headers: dict[str, str], event_body: dict[str, Any]
    ) -> dict[str, Any]:
        """Verify PayPal webhook cryptographic signature via PayPal Notifications API."""
        token = self._get_token()
        payload = {
            "auth_algo": headers.get("paypal-auth-algo", ""),
            "cert_url": headers.get("paypal-cert-url", ""),
            "transmission_id": headers.get("paypal-transmission-id", ""),
            "transmission_sig": headers.get("paypal-transmission-sig", ""),
            "transmission_time": headers.get("paypal-transmission-time", ""),
            "webhook_id": webhook_id,
            "webhook_event": event_body,
        }
        resp = httpx.post(
            f"{self.base_url}/v1/notifications/verify-webhook-signature",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=payload,
            timeout=15.0,
        )
        resp.raise_for_status()
        return resp.json()

    def execute_action(
        self,
        action: str,
        tx_id: str,
        amount_usd: float,
        jti: str,
        reason: str = "",
        authorization_id: str | None = None,
    ) -> dict[str, Any]:
        """Unified executor: runs real CAPTURE/VOID when an authorization_id exists, or AUTHORIZE order."""
        if authorization_id:
            if action == "capture_payment":
                return self.capture_authorization(authorization_id, amount_usd, jti)
            if action in ("void_authorization", "hold_payment", "freeze_card"):
                return self.void_authorization(authorization_id, jti)

        # Fallback for Track B historical Vesta cases (no prior buyer-approved auth_id)
        t0 = time.perf_counter()
        token = self._get_token()
        safe_amount = f"{max(min(float(amount_usd), 9999.99), 1.00):.2f}"
        payload = {
            "intent": "AUTHORIZE",
            "purchase_units": [
                {
                    "reference_id": f"VESTA-{tx_id}",
                    "custom_id": f"{action}:{jti[:24]}",
                    "description": f"Safe-Act ECA {action} on tx {tx_id}"[:120],
                    "amount": {"currency_code": "USD", "value": safe_amount},
                }
            ],
        }
        resp = httpx.post(
            f"{self.base_url}/v2/checkout/orders",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "PayPal-Request-Id": f"safeact-{jti}",
            },
            json=payload,
            timeout=20.0,
        )
        resp.raise_for_status()
        data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        approve_url = next((l["href"] for l in data.get("links", []) if l.get("rel") == "approve"), None)
        return {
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
