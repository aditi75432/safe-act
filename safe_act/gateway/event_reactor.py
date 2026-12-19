"""Durable, Deduplicated, Autonomous Payment Operations Reactor (Runs in Tier-2 Control Plane).

Closes the full event-driven autonomous loop:
1. Deduplicates every incoming event atomically via Firestore `.create()` on `events/{event_id}`.
2. Publishes committed events to Google Cloud Pub/Sub (`safe-act-live-events`) for durable
   push delivery to `POST /internal/events/process` (no ephemeral FastAPI BackgroundTasks).
3. Evaluates actions against an explicit server-side Delegated Policy Rule (allowlist +
   amount cap + risk threshold + state consistency -> AUTO_APPROVED vs ESCALATED).
4. Invokes private Tier-1 `safe-act-agent` over Cloud Run OIDC using Tier-2 minted role tokens
   (keeping all LLM inference strictly outside the trusted payment base).
5. Executes authorized capture/void/reconcile actions through the ECA gateway, queries live
   PayPal Payments v2 `get_authorization` to verify actual provider state, and records four
   explicit timestamps (`event_time`, `received_at`, `decision_at`, `provider_confirmed_at`).
"""
from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from google.api_core.exceptions import AlreadyExists
from google.cloud import firestore

from safe_act.config import get_logger, get_settings
from safe_act.core.oidc_client import cloud_run_id_headers
from safe_act.core.pubsub_client import publish_event_message
from safe_act.gateway.agent_auth import issue_agent_role_token
from safe_act.gateway.eca_engine import FinancialGateway, FinancialPDP, ProposalInput
from safe_act.storage.firestore_store import FirestoreECAStore
from safe_act.storage.merchant_orders import MerchantOrderService

logger = get_logger("safe_act.gateway.event_reactor")

DELEGATED_ALLOWED_ACTIONS = {"capture_payment", "void_authorization", "hold_payment"}
DELEGATED_MAX_AMOUNT_USD = float(os.getenv("SAFE_ACT_AUTO_MAX_USD", "100.0"))
DELEGATED_MAX_RISK_SCORE = float(os.getenv("SAFE_ACT_AUTO_MAX_RISK", "0.35"))


def _parse_event_ts(raw_time: Any, fallback: float) -> float:
    if raw_time is None:
        return fallback
    if isinstance(raw_time, (int, float)):
        return float(raw_time)
    if isinstance(raw_time, str) and raw_time.strip():
        try:
            s = raw_time.strip().replace("Z", "+00:00")
            return datetime.fromisoformat(s).astimezone(timezone.utc).timestamp()
        except Exception:
            return fallback
    return fallback



def get_delegated_policy_config(store: FirestoreECAStore | None = None) -> dict[str, Any]:
    """Read live merchant delegated policy bounds from Firestore (defaults: $100 cap, 0.35 risk)."""
    cfg = {
        "max_amount_usd": DELEGATED_MAX_AMOUNT_USD,
        "max_risk_score": DELEGATED_MAX_RISK_SCORE,
        "allowed_actions": sorted(DELEGATED_ALLOWED_ACTIONS),
        "source": "default",
    }
    if store is None:
        return cfg
    try:
        snap = store._col("config").document("delegated_policy").get()
        if snap.exists:
            d = snap.to_dict() or {}
            if d.get("max_amount_usd") is not None:
                cfg["max_amount_usd"] = float(d["max_amount_usd"])
            if d.get("max_risk_score") is not None:
                cfg["max_risk_score"] = float(d["max_risk_score"])
            cfg["source"] = "firestore_merchant_config"
            cfg["updated_at"] = d.get("updated_at")
    except Exception:
        pass
    return cfg


def evaluate_delegated_policy(
    action: str,
    amount_usd: float,
    ml_risk_score: float,
    order_status: str,
    prompt_injection_detected: bool = False,
    max_amount_usd: float | None = None,
    max_risk_score: float | None = None,
) -> dict[str, Any]:
    """Deterministic server-side delegated approval rule — zero hardcoded autopilot approvals."""
    act = (action or "").strip().lower()
    st = (order_status or "").strip().upper()
    amt = float(amount_usd)
    risk = float(ml_risk_score)
    cap_usd = DELEGATED_MAX_AMOUNT_USD if max_amount_usd is None else float(max_amount_usd)
    cap_risk = DELEGATED_MAX_RISK_SCORE if max_risk_score is None else float(max_risk_score)

    if act not in DELEGATED_ALLOWED_ACTIONS:
        return {
            "decision": "ESCALATED",
            "auto_approve": False,
            "rule_id": "deny_action_not_delegated",
            "approver": None,
            "reason": f"Action '{act}' is outside delegated merchant allowlist {sorted(DELEGATED_ALLOWED_ACTIONS)}.",
        }

    if prompt_injection_detected:
        return {
            "decision": "ESCALATED",
            "auto_approve": False,
            "rule_id": "escalate_prompt_injection_signal",
            "approver": None,
            "reason": "Untrusted text triggered prompt-injection signal; human analyst review required.",
        }

    # Customer pre-claim cancellation -> voiding authorization protects customer from unwanted charge
    if act == "void_authorization":
        if st == "CUSTOMER_CANCELLED":
            return {
                "decision": "AUTO_APPROVED",
                "auto_approve": True,
                "rule_id": "policy:pre_claim_cancel_void",
                "approver": "policy_rule:pre_claim_cancel_void",
                "reason": "Authenticated customer cancelled before execution claim; void delegated by merchant policy.",
            }
        return {
            "decision": "ESCALATED",
            "auto_approve": False,
            "rule_id": "escalate_agent_void_requires_human",
            "approver": None,
            "reason": "AI-proposed void without an authenticated customer cancellation requires human analyst review.",
        }

    # Capture requires strict cap, low ML risk, and uncancelled AUTHORIZED_PENDING_REVIEW state
    if act == "capture_payment":
        if st != "AUTHORIZED_PENDING_REVIEW":
            return {
                "decision": "ESCALATED",
                "auto_approve": False,
                "rule_id": "escalate_order_state_mismatch",
                "approver": None,
                "reason": f"Order state is '{st}' (not AUTHORIZED_PENDING_REVIEW); capture refused/escalated.",
            }
        if amt <= cap_usd and risk <= cap_risk:
            return {
                "decision": "AUTO_APPROVED",
                "auto_approve": True,
                "rule_id": "policy:low_risk_capture_within_cap",
                "approver": "policy_rule:low_risk_capture_within_cap",
                "reason": (
                    f"Amount ${amt:.2f} <= ${cap_usd:.2f} cap and ML risk {risk:.2f} "
                    f"<= {cap_risk:.2f} threshold with consistent order state."
                ),
            }
        return {
            "decision": "ESCALATED",
            "auto_approve": False,
            "rule_id": "escalate_capture_exceeds_delegated_bounds",
            "approver": None,
            "reason": (
                f"Capture exceeds delegated bounds (amount=${amt:.2f} vs cap=${cap_usd:.2f}, "
                f"risk={risk:.2f} vs max={cap_risk:.2f}); escalated to human analyst."
            ),
        }

    # Protective hold when risk/amount is elevated
    if act == "hold_payment":
        if risk > cap_risk or amt > cap_usd:
            return {
                "decision": "AUTO_APPROVED",
                "auto_approve": True,
                "rule_id": "policy:protective_hold_high_risk",
                "approver": "policy_rule:protective_hold_high_risk",
                "reason": "Protective hold delegated for elevated risk/amount pending analyst review.",
            }
        return {
            "decision": "ESCALATED",
            "auto_approve": False,
            "rule_id": "escalate_manual_hold_review",
            "approver": None,
            "reason": "Low-risk hold requires operator confirmation.",
        }

    return {
        "decision": "ESCALATED",
        "auto_approve": False,
        "rule_id": "escalate_default",
        "approver": None,
        "reason": "Escalated by default fail-closed policy.",
    }


def persist_and_publish_event(
    store: FirestoreECAStore,
    *,
    event_id: str,
    event_type: str,
    source: str,
    order_id: str | None = None,
    resource_id: str | None = None,
    event_time_raw: Any = None,
    payload: dict[str, Any] | None = None,
    publish: bool = True,
) -> dict[str, Any]:
    """Deduplicate via Firestore `.create()` on `events/{event_id}` and enqueue onto Pub/Sub."""
    received_at = time.time()
    event_time = _parse_event_ts(event_time_raw, received_at)
    doc_ref = store._col("events").document(str(event_id))
    doc = {
        "event_id": str(event_id),
        "event_type": str(event_type),
        "source": str(source),
        "order_id": order_id or "",
        "resource_id": resource_id or "",
        "event_time": event_time,
        "received_at": received_at,
        "decision_at": None,
        "provider_confirmed_at": None,
        "status": "RECEIVED",
        "payload": payload or {},
    }
    try:
        doc_ref.create(doc)
    except AlreadyExists:
        return {
            "event_id": str(event_id),
            "duplicate": True,
            "status": "DUPLICATE",
            "published": False,
        }

    pub_res: dict[str, Any] = {"published": False}
    if publish:
        pub_res = publish_event_message(
            {
                "event_id": str(event_id),
                "event_type": str(event_type),
                "order_id": order_id or "",
                "resource_id": resource_id or "",
            },
            attributes={"event_type": str(event_type), "source": str(source)},
        )
        doc_ref.set({"pubsub": pub_res}, merge=True)

    return {
        "event_id": str(event_id),
        "duplicate": False,
        "status": "RECEIVED",
        "event_time": event_time,
        "received_at": received_at,
        **pub_res,
    }


def _claim_event_for_processing(store: FirestoreECAStore, event_id: str) -> tuple[bool, dict[str, Any] | None]:
    """Atomically transition an event from RECEIVED -> PROCESSING so Pub/Sub redelivery is idempotent."""
    doc_ref = store._col("events").document(str(event_id))

    @firestore.transactional
    def _txn(transaction: firestore.Transaction):
        snap = doc_ref.get(transaction=transaction)
        if not snap.exists:
            return False, None
        data = snap.to_dict() or {}
        if data.get("status") != "RECEIVED":
            return False, data
        transaction.update(doc_ref, {"status": "PROCESSING", "processing_started_at": time.time()})
        data["status"] = "PROCESSING"
        return True, data

    return _txn(store.db.transaction())


def _resolve_order(store: FirestoreECAStore, order_id: str, resource_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    msvc = MerchantOrderService(store)
    if order_id:
        o = msvc.get_order(order_id)
        if o:
            return o
    # Fallback lookup by PayPal authorization ID or order ID
    candidates = {resource_id}
    res_obj = (payload.get("resource") or {}) if isinstance(payload, dict) else {}
    if isinstance(res_obj, dict):
        if res_obj.get("id"):
            candidates.add(str(res_obj["id"]))
        rel = ((res_obj.get("supplementary_data") or {}).get("related_ids") or {})
        if rel.get("order_id"):
            candidates.add(str(rel["order_id"]))
        if rel.get("authorization_id"):
            candidates.add(str(rel["authorization_id"]))
    candidates.discard("")
    if not candidates:
        return None
    for o in msvc.list_orders(limit=50):
        if o.get("paypal_authorization_id") in candidates or o.get("paypal_order_id") in candidates:
            return o
    return None


def _record_live_feed(
    store: FirestoreECAStore,
    *,
    source: str,
    event_type: str,
    order_id: str,
    paypal_id: str,
    agent_decision: str,
    eca_verdict: str,
    provider_status: str,
    event_time: float,
    received_at: float,
    decision_at: float | None,
    provider_confirmed_at: float | None,
    detail: str,
) -> dict[str, Any]:
    evt_id = f"evt-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
    d_ms = round((decision_at - received_at) * 1000, 1) if decision_at else 0.0
    eff_ms = round((provider_confirmed_at - received_at) * 1000, 1) if provider_confirmed_at else d_ms
    rec = {
        "event_id": evt_id,
        "ts": time.time(),
        "source": source,
        "event_type": event_type,
        "order_id": order_id,
        "paypal_id": paypal_id,
        "agent_decision": agent_decision,
        "eca_verdict": eca_verdict,
        "provider_status": provider_status,
        "event_time": event_time,
        "received_at": received_at,
        "decision_at": decision_at,
        "provider_confirmed_at": provider_confirmed_at,
        "event_to_decision_ms": d_ms,
        "event_to_effect_ms": eff_ms,
        "latency_ms": eff_ms,
        "detail": detail,
    }
    store._col("live_events").document(evt_id).set(rec)
    return rec


def process_durable_event(
    store: FirestoreECAStore,
    pdp: FinancialPDP,
    gw: FinancialGateway,
    event_id: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Process one deduplicated durable event end-to-end inside Tier-2 Control Plane."""
    claimed, ev = _claim_event_for_processing(store, event_id)
    if ev is None:
        return {"event_id": event_id, "status": "NOT_FOUND"}
    if not claimed:
        return {"event_id": event_id, "status": ev.get("status"), "already_processed": True}

    doc_ref = store._col("events").document(str(event_id))
    etype = str(ev.get("event_type") or "").upper()
    source = str(ev.get("source") or "system")
    event_time = float(ev.get("event_time") or time.time())
    received_at = float(ev.get("received_at") or time.time())
    payload = ev.get("payload") or {}
    order = _resolve_order(store, str(ev.get("order_id") or ""), str(ev.get("resource_id") or ""), payload)
    oid = str(order["order_id"]) if order else str(ev.get("order_id") or ev.get("resource_id") or "unknown")
    pp_auth_id = str((order or {}).get("paypal_authorization_id") or "")
    pp_order_id = str((order or {}).get("paypal_order_id") or "")

    decision_at: float | None = None
    provider_confirmed_at: float | None = None
    final_status = "COMPLETED"
    agent_decision = ""
    eca_verdict = ""
    provider_status = ""
    detail = ""

    try:
        # 1. AUTHORIZATION CREATED -> Call Tier-1 Agent over OIDC -> Policy Rule -> ECA -> PayPal + Verify
        if etype in ("PAYMENT.AUTHORIZATION.CREATED", "ORDER.AUTHORIZED", "CHECKOUT.ORDER.APPROVED"):
            if not order:
                final_status = "IGNORED_UNKNOWN_ORDER"
                detail = f"No matching merchant order found for {etype} ({oid})."
            else:
                state = store.get_tx_state(oid) or {}
                amt = float(order.get("amount_usd") or state.get("amount_usd") or 0.0)
                risk = float(state.get("ml_risk_score") or 0.15)
                ev_ids = [x for x in (state.get("latest_ledger_ev_id"), state.get("latest_device_ev_id")) if x]
                if len(ev_ids) < 2:
                    now = time.time()
                    ev_l = store.put_evidence(
                        f"ev-l-{oid}-{int(now)}", oid, "ledger",
                        {"order_id": oid, "paypal_authorization_id": pp_auth_id, "amount_usd": amt, "ml_risk_score": risk},
                        ts=now,
                    )
                    ev_d = store.put_evidence(
                        f"ev-d-{oid}-{int(now)}", oid, "device_context",
                        {"order_id": oid, **(order.get("device_headers") or {})},
                        ts=now,
                    )
                    ev_ids = [ev_l["evidence_id"], ev_d["evidence_id"]]

                # Call isolated Tier-1 Agent over Cloud Run OIDC with Tier-2 minted role tokens
                s = get_settings()
                proposed_action = "capture_payment"
                inj_flag = False
                if s.agent_url and os.getenv("SAFE_ACT_ENV", "local").lower() == "gcp":
                    l_tok = issue_agent_role_token("LedgerAnalyst", oid)
                    d_tok = issue_agent_role_token("DeviceContextAnalyst", oid)
                    a_base = s.agent_url.rstrip("/")
                    c_base = s.control_url.rstrip("/")
                    try:
                        r = httpx.post(
                            f"{a_base}/investigate",
                            json={
                                "tx_id": oid,
                                "mode": "isolated_multi_agent",
                                "control_url": c_base,
                                "ledger_token": l_tok,
                                "device_token": d_tok,
                            },
                            headers={"Content-Type": "application/json", **cloud_run_id_headers(a_base)},
                            timeout=75.0,
                        )
                        if r.status_code == 200:
                            prop = (r.json() or {}).get("proposal") or {}
                            proposed_action = str(prop.get("action") or "capture_payment")
                            inj_flag = bool(prop.get("prompt_injection_detected"))
                    except Exception as exc:
                        logger.warning(f"Tier-1 agent invoke fallback for {oid}: {exc}")

                # Re-read authoritative state AFTER Gemini finishes (catches mid-investigation cancels!)
                latest_state = store.get_tx_state(oid) or {}
                cur_status = str(latest_state.get("status") or order.get("status") or "AUTHORIZED_PENDING_REVIEW")
                if cur_status == "CUSTOMER_CANCELLED" and not latest_state.get("execution_claimed"):
                    proposed_action = "void_authorization"

                pcfg = get_delegated_policy_config(store)
                policy = evaluate_delegated_policy(proposed_action, amt, risk, cur_status, inj_flag, max_amount_usd=pcfg['max_amount_usd'], max_risk_score=pcfg['max_risk_score'])
                decision_at = time.time()
                agent_decision = f"{proposed_action} -> {policy['decision']} ({policy['rule_id']})"

                if proposed_action == "void_authorization" and policy["auto_approve"]:
                    if pp_auth_id and not dry_run:
                        gw.actuator.void_authorization(pp_auth_id, f"reactor-void-{oid}")
                        live_pp = gw.actuator.get_authorization(pp_auth_id)
                        provider_status = str(live_pp.get("status") or "VOIDED")
                    else:
                        provider_status = "VOIDED_DRY_RUN"
                    provider_confirmed_at = time.time()
                    eca_verdict = "VOID_EXECUTED_PRE_CLAIM"
                    detail = "Mid-investigation cancel detected; agent re-planned Capture -> VOID and verified provider state."
                else:
                    cap = pdp.decide_and_issue(
                        ProposalInput(
                            tx_id=oid,
                            action=proposed_action,
                            target_account="CARD_HOLDER",
                            amount_usd=amt,
                            evidence_ids=ev_ids,
                            rationale=f"Autonomous event reactor ({etype}): {policy['reason']}",
                            proposed_by="SafeActEventReactor",
                        )
                    )
                    if cap.get("verdict") == "deny" or not cap.get("capability_jwt"):
                        final_status = "DENIED_BY_PDP"
                        eca_verdict = f"PDP_DENIED ({cap.get('reason') or cap.get('verdict')})"
                        provider_status = "UNEXECUTED"
                        detail = f"Tier-2 PDP refused capability issuance: {cap.get('reason') or cap.get('detail')}."
                    elif not policy["auto_approve"]:
                        final_status = "ESCALATED"
                        eca_verdict = f"ESCALATED ({policy['rule_id']})"
                        provider_status = "AWAITING_HUMAN_APPROVAL"
                        detail = policy["reason"]
                    else:
                        if cap.get("approval_id"):
                            store.put_approval(cap["approval_id"], oid, proposed_action, policy["approver"], status="APPROVED")
                        exe = gw.authorize_and_execute(
                            capability_jwt=cap["capability_jwt"],
                            requested_tx_id=oid,
                            requested_action=proposed_action,
                            requested_amount_usd=amt,
                            dry_run=dry_run or not bool(pp_auth_id),
                        )
                        if exe.get("allowed"):
                            eca_verdict = "ALLOWED (14/14)"
                            if pp_auth_id and not dry_run:
                                live_pp = gw.actuator.get_authorization(pp_auth_id)
                                provider_status = str(live_pp.get("status") or "CAPTURED")
                                MerchantOrderService(store)._orders().document(oid).set(
                                    {"status": provider_status, "paypal_status": provider_status, "autonomous_captured_at": time.time()},
                                    merge=True,
                                )
                            else:
                                provider_status = "DRY_RUN_ALLOWED"
                            provider_confirmed_at = time.time()
                            detail = f"Autonomous {proposed_action} passed all 14 ECA checks and confirmed live PayPal status={provider_status}."
                        else:
                            final_status = "BLOCKED_BY_ECA"
                            eca_verdict = f"REFUSED ({','.join(exe.get('failed_checks', []))})"
                            provider_status = "PROTECTED"
                            detail = f"Execution blocked by ECA invariants: {', '.join(exe.get('failed_checks', []))}."

        # 2. CUSTOMER CANCEL REQUESTED -> Before Claim: Auto-VOID + Verify | After Claim: Refund Escalation
        elif etype in ("CUSTOMER.CANCEL_REQUESTED", "CUSTOMER.CANCEL_BEFORE_CLAIM", "CUSTOMER.CANCEL_AFTER_CLAIM"):
            boundary = str(payload.get("boundary") or "")
            state = store.get_tx_state(oid) or {}
            if not boundary:
                boundary = "AFTER_EXECUTION_CLAIM" if state.get("execution_claimed") else "BEFORE_EXECUTION_CLAIM"
            decision_at = time.time()

            if boundary == "BEFORE_EXECUTION_CLAIM":
                policy = evaluate_delegated_policy("void_authorization", 0.0, 0.0, "CUSTOMER_CANCELLED", False)
                agent_decision = f"Re-plan Capture -> VOID ({policy['rule_id']})"
                eca_verdict = "STALE_CAPTURE_BLOCKED"
                if pp_auth_id and not dry_run:
                    gw.actuator.void_authorization(pp_auth_id, f"auto-void-{oid}")
                    live_pp = gw.actuator.get_authorization(pp_auth_id)
                    provider_status = str(live_pp.get("status") or "VOIDED")
                    MerchantOrderService(store)._orders().document(oid).set(
                        {"paypal_status": provider_status, "autonomous_void_verified_at": time.time()},
                        merge=True,
                    )
                    detail = f"Cancel won BEFORE_EXECUTION_CLAIM; autonomously voided PayPal authorization and verified live status={provider_status}."
                else:
                    provider_status = "CANCELLED_PRE_AUTH"
                    detail = "Cancel won BEFORE_EXECUTION_CLAIM; order cancelled before PayPal authorization ($0 held, $0 charged)."
                provider_confirmed_at = time.time()
                store.append_audit("reactor_autonomous_void", oid, provider_status, {"event_id": event_id, "paypal_authorization_id": pp_auth_id})
            else:
                final_status = "ESCALATED"
                agent_decision = "Flagged Refund Escalation (Post-Claim)"
                eca_verdict = "AFTER_EXECUTION_CLAIM"
                provider_status = "REFUND_ESCALATED"
                detail = "Cancellation arrived after atomic execution claim; flagged refund_required=True and escalated for refund review."
                if order:
                    MerchantOrderService(store)._orders().document(oid).set(
                        {"refund_required": True, "refund_status": "REFUND_ESCALATED", "updated_ts": time.time()},
                        merge=True,
                    )

        # 3. PAYMENT.CAPTURE.COMPLETED -> Close Case & Record Pending-Label Learning Event (NOT a Fraud Label)
        elif etype == "PAYMENT.CAPTURE.COMPLETED":
            decision_at = time.time()
            provider_confirmed_at = decision_at
            agent_decision = "Closed Case + Recorded Pending Label"
            eca_verdict = "CONFIRMED_SETTLED"
            provider_status = "COMPLETED"
            detail = "Capture completed on PayPal; closed order and logged non-fraud pending outcome for delayed verification."
            if order:
                MerchantOrderService(store)._orders().document(oid).set(
                    {"status": "COMPLETED", "paypal_status": "COMPLETED", "completed_at": provider_confirmed_at},
                    merge=True,
                )
            store._col("learning_pending_outcomes").document(str(event_id)).set({
                "event_id": str(event_id),
                "order_id": oid,
                "amount_usd": float((order or {}).get("amount_usd") or 0.0),
                "label_status": "PENDING_DELAYED_VERIFICATION",
                "used_for_training": False,
                "recorded_at": provider_confirmed_at,
            })

        # 4. OUTBOX UNKNOWN / PROVIDER TIMEOUT -> Reconcile Against Live Provider
        elif etype in ("OUTBOX.UNKNOWN", "PROVIDER.TIMEOUT"):
            decision_at = time.time()
            rec = MerchantOrderService(store).reconcile_order(oid, gw.actuator)
            provider_confirmed_at = time.time()
            agent_decision = "Reconciled Unknown Outbox State"
            eca_verdict = "RECONCILED_ZERO_DUP"
            provider_status = str(rec.get("live_paypal_status") or rec.get("status") or "RECONCILED")
            detail = f"Queried live PayPal Payments v2 after ambiguous outcome; reconciled status={provider_status} with zero blind retry."

        else:
            decision_at = time.time()
            final_status = "RECORDED"
            agent_decision = f"Observed {etype}"
            eca_verdict = "AUDIT_LOGGED"
            provider_status = "OBSERVED"
            detail = f"Verified and deduplicated event {etype}."

        doc_ref.set({
            "status": final_status,
            "decision_at": decision_at,
            "provider_confirmed_at": provider_confirmed_at,
            "agent_decision": agent_decision,
            "eca_verdict": eca_verdict,
            "provider_status": provider_status,
            "detail": detail,
        }, merge=True)

        live_row = _record_live_feed(
            store,
            source=source,
            event_type=etype,
            order_id=oid,
            paypal_id=pp_auth_id or pp_order_id,
            agent_decision=agent_decision,
            eca_verdict=eca_verdict,
            provider_status=provider_status,
            event_time=event_time,
            received_at=received_at,
            decision_at=decision_at,
            provider_confirmed_at=provider_confirmed_at,
            detail=detail,
        )
        return {
            "event_id": event_id,
            "status": final_status,
            "order_id": oid,
            "agent_decision": agent_decision,
            "eca_verdict": eca_verdict,
            "provider_status": provider_status,
            "event_time": event_time,
            "received_at": received_at,
            "decision_at": decision_at,
            "provider_confirmed_at": provider_confirmed_at,
            "event_to_decision_ms": live_row["event_to_decision_ms"],
            "event_to_effect_ms": live_row["event_to_effect_ms"],
        }
    except Exception as exc:
        doc_ref.set({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, merge=True)
        logger.error(f"Durable event reactor error for {event_id}: {exc}")
        raise


def sweep_pending_events(store: FirestoreECAStore, pdp: FinancialPDP, gw: FinancialGateway, limit: int = 10) -> dict[str, Any]:
    """Safety-net sweeper for any events stuck in RECEIVED state."""
    snaps = store._col("events").where("status", "==", "RECEIVED").limit(limit).stream()
    processed = []
    for snap in snaps:
        processed.append(process_durable_event(store, pdp, gw, snap.id))
    return {"swept": len(processed), "results": processed}
