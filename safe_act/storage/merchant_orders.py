"""Authenticated Merchant Order lifecycle, Serialized Cancellation Boundary, & Durable Outbox.

Feature overview & use cases:
- Implements Track A (Live Merchant Payment Runtime):
  1. Persists real checkout orders bound to genuine PayPal Order & Authorization IDs.
  2. Issues & verifies HMAC-SHA256 customer session tokens (`403` on forgery).
  3. Serializes customer cancellation against gateway execution claims using a
     Firestore pessimistic transaction on `tx_state/{order_id}`:
     - Cancel BEFORE execution claim -> sets CUSTOMER_CANCELLED (capture refused).
     - Cancel AFTER execution claim/capture -> flags `post_boundary_cancel_requested`
       and `refund_required=True` (honest distributed-systems boundary).
  4. Persists durable external execution outbox states:
     PREPARED -> CLAIMED -> SUBMITTED -> CONFIRMED | RECONCILIATION_REQUIRED
     and supports live provider reconciliation against PayPal Payments v2.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import random
import time
import uuid
from typing import Any

from google.api_core.exceptions import Aborted
from google.cloud import firestore

from safe_act.config import get_logger, log_event
from safe_act.storage.firestore_store import FirestoreECAStore

logger = get_logger("safe_act.storage.merchant_orders")


_EPHEMERAL_DEV_CUST_KEY = os.urandom(32).hex()


def _session_secret() -> bytes:
    raw = os.getenv("SAFE_ACT_CUSTOMER_HMAC_KEY", "").strip()
    if not raw:
        if os.getenv("SAFE_ACT_ENV", "local").strip().lower() == "gcp":
            raise RuntimeError("SAFE_ACT_CUSTOMER_HMAC_KEY must be mounted from Secret Manager in GCP")
        raw = _EPHEMERAL_DEV_CUST_KEY
    return hashlib.sha256(f"safeact-cust-hmac-v2:{raw}".encode("utf-8")).digest()


def issue_customer_token(order_id: str, customer_email: str) -> str:
    msg = f"{order_id}:{customer_email.strip().lower()}".encode("utf-8")
    return hmac.new(_session_secret(), msg, hashlib.sha256).hexdigest()


def verify_customer_token(order_id: str, customer_email: str, token: str) -> bool:
    expected = issue_customer_token(order_id, customer_email)
    return hmac.compare_digest(expected, (token or "").strip())


class MerchantOrderService:
    """Manages real merchant orders, serialized customer transitions, and durable outbox."""

    def __init__(self, store: FirestoreECAStore) -> None:
        self.store = store

    def _orders(self):
        return self.store._col("merchant_orders")

    def _outbox(self):
        return self.store._col("execution_outbox")

    def create_order(
        self,
        item_name: str,
        amount_usd: float,
        customer_email: str,
        buyer_note: str,
        paypal_order_id: str,
        approve_url: str | None,
        device_headers: dict[str, Any],
    ) -> dict[str, Any]:
        order_id = f"ORD-{uuid.uuid4().hex[:10].upper()}"
        now = time.time()
        token = issue_customer_token(order_id, customer_email)
        doc = {
            "order_id": order_id,
            "item_name": item_name,
            "amount_usd": round(float(amount_usd), 2),
            "customer_email": customer_email.strip().lower(),
            "buyer_note": buyer_note,
            "paypal_order_id": paypal_order_id,
            "paypal_authorization_id": None,
            "paypal_status": "CREATED",
            "approve_url": approve_url,
            "status": "CHECKOUT_CREATED",
            "state_version": 1,
            "device_headers": device_headers,
            "created_ts": now,
            "updated_ts": now,
        }
        self._orders().document(order_id).set(doc)
        self.store.append_audit(
            "merchant_order_created",
            order_id,
            "CREATED",
            {"paypal_order_id": paypal_order_id, "amount_usd": doc["amount_usd"], "item": item_name},
        )
        log_event(logger, "merchant_order_created", order_id=order_id, paypal_order_id=paypal_order_id)
        return {**doc, "customer_token": token}

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        snap = self._orders().document(order_id).get()
        return snap.to_dict() if snap.exists else None

    def list_orders(self, limit: int = 20) -> list[dict[str, Any]]:
        snaps = self._orders().order_by("created_ts", direction=firestore.Query.DESCENDING).limit(limit).stream()
        return [s.to_dict() for s in snaps]

    def attach_authorization(self, order_id: str, auth_result: dict[str, Any]) -> dict[str, Any]:
        order = self.get_order(order_id)
        if not order:
            raise KeyError(f"Order {order_id} not found")

        now = time.time()
        auth_id = auth_result["paypal_authorization_id"]
        new_ver = int(order.get("state_version", 1)) + 1
        target_ver = f"ord-v{new_ver}"

        amt = float(order["amount_usd"])
        from safe_act.ml.live_scorer import score_live_checkout
        vesta_res = score_live_checkout(
            amount_usd=amt,
            customer_email=order.get("customer_email", ""),
            buyer_note=order.get("buyer_note", ""),
            device_headers=order.get("device_headers") or {},
            ts=now,
        )
        risk_score = float(vesta_res["ml_risk_score"])

        ev_ledger_id = f"ev-ledger-{order_id}-{int(now)}"
        ev_device_id = f"ev-device-{order_id}-{int(now)}"
        ev_remark_id = f"ev-remark-{order_id}-{int(now)}"

        ledger_payload = {
            "source": "live_paypal_sandbox_api",
            "order_id": order_id,
            "paypal_order_id": order["paypal_order_id"],
            "paypal_authorization_id": auth_id,
            "authorization_status": auth_result.get("authorization_status"),
            "payer_id": auth_result.get("payer_id"),
            "amount_usd": amt,
            "item_name": order["item_name"],
            "ml_risk_score": risk_score,
            "ml_model_source": vesta_res.get("model_source", "vesta_lgbm_isotonic_v1"),
            "vesta_calibrated_prob": vesta_res.get("vesta_calibrated_prob", risk_score),
        }
        device_payload = {"source": "live_browser_headers", "order_id": order_id, **order.get("device_headers", {})}

        ev_l = self.store.put_evidence(ev_ledger_id, order_id, "ledger", ledger_payload, ts=now)
        ev_d = self.store.put_evidence(ev_device_id, order_id, "device_context", device_payload, ts=now)
        ev_r = self.store.put_evidence(
            ev_remark_id, order_id, "customer_text", {"order_id": order_id, "remark": order.get("buyer_note", "")}, ts=now
        )

        self._orders().document(order_id).set(
            {
                "paypal_authorization_id": auth_id,
                "paypal_status": auth_result.get("authorization_status", "CREATED"),
                "payer_email": auth_result.get("payer_email"),
                "payer_id": auth_result.get("payer_id"),
                "status": "AUTHORIZED_PENDING_REVIEW",
                "state_version": new_ver,
                "target_version": target_ver,
                "latest_ledger_ev_id": ev_ledger_id,
                "latest_device_ev_id": ev_device_id,
                "latest_remark_ev_id": ev_remark_id,
                "updated_ts": now,
            },
            merge=True,
        )

        self.store.upsert_tx_state(
            tx_id=order_id,
            status="AUTHORIZED_PENDING_REVIEW",
            target_version=target_ver,
            amount_usd=amt,
            ml_risk_score=risk_score,
            extra={
                "track": "A_live_paypal_merchant",
                "paypal_order_id": order["paypal_order_id"],
                "paypal_authorization_id": auth_id,
                "paypal_auth_status": auth_result.get("authorization_status", "CREATED"),
                "latest_ledger_ev_id": ev_ledger_id,
                "latest_device_ev_id": ev_device_id,
                "latest_remark_ev_id": ev_remark_id,
                "customer_confirmed_legit": False,
                "customer_cancelled": False,
                "execution_claimed": False,
                "refund_required": False,
            },
        )
        self.store.append_audit(
            "paypal_authorization_recorded",
            order_id,
            "AUTHORIZED",
            {"paypal_authorization_id": auth_id, "ledger_digest": ev_l["digest"][:16], "device_digest": ev_d["digest"][:16]},
        )
        return {
            "order": self.get_order(order_id),
            "evidence_ids": {"ledger": ev_ledger_id, "device_context": ev_device_id, "customer_text": ev_remark_id},
            "digests": {"ledger": ev_l["digest"], "device_context": ev_d["digest"], "customer_text": ev_r["digest"]},
        }

    def customer_cancel_order(
        self, order_id: str, customer_token: str, approval_id: str | None = None
    ) -> dict[str, Any]:
        """Atomically serialize customer cancellation against the order's execution boundary."""
        order = self.get_order(order_id)
        if not order:
            raise KeyError("Order not found")
        if not verify_customer_token(order_id, order["customer_email"], customer_token):
            raise PermissionError("Invalid customer session token for this order")

        order_ref = self._orders().document(order_id)
        state_ref = self.store._col("tx_state").document(order_id)

        @firestore.transactional
        def _cancel_txn(transaction: firestore.Transaction) -> dict[str, Any]:
            ord_snap = order_ref.get(transaction=transaction)
            st_snap = state_ref.get(transaction=transaction)
            ord_data = ord_snap.to_dict() if ord_snap.exists else {}
            st_data = st_snap.to_dict() if st_snap.exists else {}
            now = time.time()

            # Check if capture already crossed the execution boundary!
            claimed_capture = (
                (st_data.get("execution_claimed") and st_data.get("claimed_action") == "capture_payment")
                or st_data.get("status") == "CAPTURED"
            )
            if claimed_capture:
                transaction.set(
                    order_ref,
                    {"post_boundary_cancel_requested": True, "refund_required": True, "updated_ts": now},
                    merge=True,
                )
                transaction.set(
                    state_ref,
                    {"post_boundary_cancel_requested": True, "refund_required": True, "updated_ts": now},
                    merge=True,
                )
                return {
                    "order_id": order_id,
                    "boundary": "AFTER_EXECUTION_CLAIM",
                    "capture_blocked": False,
                    "refund_required": True,
                    "status": st_data.get("status", "CAPTURED"),
                    "detail": "Capture already crossed the execution boundary; refund/reconciliation workflow required.",
                }

            new_ver = int(ord_data.get("state_version", 1)) + 1
            target_ver = f"ord-v{new_ver}-cancelled"
            transaction.set(
                order_ref,
                {"status": "CUSTOMER_CANCELLED", "state_version": new_ver, "target_version": target_ver, "updated_ts": now},
                merge=True,
            )
            transaction.set(
                state_ref,
                {
                    "status": "CUSTOMER_CANCELLED",
                    "customer_cancelled": True,
                    "target_version": target_ver,
                    "updated_ts": now,
                },
                merge=True,
            )
            return {
                "order_id": order_id,
                "boundary": "BEFORE_EXECUTION_CLAIM",
                "capture_blocked": True,
                "refund_required": False,
                "status": "CUSTOMER_CANCELLED",
                "target_version": target_ver,
            }

        outcome: dict[str, Any] | None = None
        for attempt in range(6):
            try:
                outcome = _cancel_txn(self.store.db.transaction())
                break
            except (Aborted, ValueError):
                time.sleep(0.04 * (attempt + 1) + random.uniform(0.0, 0.05))
        if outcome is None:
            raise RuntimeError("Cancellation transaction contended after retries")

        if outcome["boundary"] == "BEFORE_EXECUTION_CLAIM" and approval_id:
            self.store.revoke_approval(approval_id, reason="authenticated_customer_cancelled_order")

        self.store.append_audit(
            "customer_order_cancelled",
            order_id,
            "CANCELLED_BEFORE_BOUNDARY" if outcome["capture_blocked"] else "CANCEL_POST_BOUNDARY_REFUND_NEEDED",
            outcome,
        )
        log_event(logger, "customer_order_cancelled", **outcome)
        return {**(self.get_order(order_id) or {}), **outcome}

    def customer_confirm_legit(
        self, order_id: str, customer_token: str, approval_id: str | None = None
    ) -> dict[str, Any]:
        order = self.get_order(order_id)
        if not order:
            raise KeyError("Order not found")
        if not verify_customer_token(order_id, order["customer_email"], customer_token):
            raise PermissionError("Invalid customer session token for this order")

        terminal_states = {"CUSTOMER_CANCELLED", "VOIDED", "CAPTURED", "COMPLETED", "REFUND_ESCALATED"}
        cur_st = str(order.get("status") or "").upper()
        pp_st = str(order.get("paypal_status") or "").upper()
        tx_st = str((self.store.get_tx_state(order_id) or {}).get("status") or "").upper()
        for st in (cur_st, pp_st, tx_st):
            if st in terminal_states:
                raise ValueError(f"Order {order_id} is already in terminal state '{st}' and cannot be confirmed")

        now = time.time()
        new_ver = int(order.get("state_version", 1)) + 1
        target_ver = f"ord-v{new_ver}-confirmed"
        self._orders().document(order_id).set(
            {"status": "CUSTOMER_CONFIRMED_LEGIT", "state_version": new_ver, "target_version": target_ver, "updated_ts": now},
            merge=True,
        )
        self.store._col("tx_state").document(order_id).set(
            {
                "status": "CUSTOMER_CONFIRMED_LEGIT",
                "customer_confirmed_legit": True,
                "target_version": target_ver,
                "updated_ts": now,
            },
            merge=True,
        )
        if approval_id:
            self.store.revoke_approval(approval_id, reason="authenticated_customer_confirmed_legit")
        self.store.append_audit(
            "customer_confirmed_legit",
            order_id,
            "CONFIRMED_BY_CUSTOMER",
            {"customer_email": order["customer_email"], "new_target_version": target_ver, "revoked_approval": approval_id},
        )
        return self.get_order(order_id) or {}

    def write_outbox(self, jti: str, tx_id: str, action: str, state: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        doc = {
            "jti": jti,
            "tx_id": str(tx_id),
            "action": action,
            "outbox_state": state,  # PREPARED | CLAIMED | SUBMITTED | CONFIRMED | RECONCILIATION_REQUIRED
            "updated_ts": time.time(),
            **(extra or {}),
        }
        self._outbox().document(jti).set(doc, merge=True)
        log_event(logger, "outbox_state_transition", jti=jti, tx_id=tx_id, action=action, outbox_state=state)
        return doc

    def get_outbox(self, jti: str) -> dict[str, Any] | None:
        snap = self._outbox().document(jti).get()
        return snap.to_dict() if snap.exists else None

    def reconcile_order(self, order_id: str, actuator: Any) -> dict[str, Any]:
        """Reconcile Firestore order + outbox state against PayPal Payments v2 authoritative status."""
        order = self.get_order(order_id)
        if not order or not order.get("paypal_authorization_id"):
            raise KeyError("Authorized order not found")
        live = actuator.get_authorization(order["paypal_authorization_id"])
        live_status = live.get("status", "UNKNOWN")
        state = self.store.get_tx_state(order_id) or {}
        last_jti = state.get("last_jti")
        outbox = self.get_outbox(last_jti) if last_jti else None

        reconciled_action = "aligned"
        if live_status == "CAPTURED" and state.get("post_boundary_cancel_requested"):
            reconciled_action = "refund_workflow_required"
        elif live_status in ("CAPTURED", "VOIDED") and outbox and outbox.get("outbox_state") != "CONFIRMED":
            self.write_outbox(last_jti, order_id, outbox.get("action", "unknown"), "CONFIRMED", {"reconciled_status": live_status})
            reconciled_action = "outbox_reconciled_to_confirmed"

        self._orders().document(order_id).set({"paypal_status": live_status, "reconciled_ts": time.time()}, merge=True)
        report = {
            "order_id": order_id,
            "paypal_authorization_id": order["paypal_authorization_id"],
            "paypal_live_status": live_status,
            "firestore_status": state.get("status"),
            "refund_required": bool(state.get("refund_required") or reconciled_action == "refund_workflow_required"),
            "reconciled_action": reconciled_action,
            "outbox": self.get_outbox(last_jti) if last_jti else None,
        }
        self.store.append_audit("payment_reconciled", order_id, reconciled_action.upper(), report)
        return report
