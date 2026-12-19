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

EVENT_LEASE_S = float(os.getenv("SAFE_ACT_EVENT_LEASE_S", "120"))
EVENT_MAX_ATTEMPTS = int(os.getenv("SAFE_ACT_EVENT_MAX_ATTEMPTS", "3"))
# Exactly ONE event type may start the investigate->capture path. Others are observed only,
# so one order never triggers 2-3 Gemini calls or a dry-run "effect".
ACTION_TRIGGER_EVENTS = {"PAYMENT.AUTHORIZATION.CREATED"}
OBSERVE_ONLY_EVENTS = {"CHECKOUT.ORDER.APPROVED", "ORDER.AUTHORIZED"}
EXECUTED_STATES = {"CAPTURED", "VOIDED", "HELD", "FROZEN"}
CANCELLED_STATES = {"CUSTOMER_CANCELLED", "VOIDED"}


def _claimable(data: dict[str, Any], now: float) -> bool:
    """Lease/retry rule: RECEIVED, stale PROCESSING (crashed worker) or retryable ERROR may be claimed."""
    st = data.get("status")
    attempts = int(data.get("attempts") or 0)
    if st == "RECEIVED":
        return True
    if st == "PROCESSING":
        return (now - float(data.get("processing_started_at") or 0.0)) > EVENT_LEASE_S and attempts < EVENT_MAX_ATTEMPTS
    if st == "ERROR":
        return attempts < EVENT_MAX_ATTEMPTS
    return False


def _effective_risk(state: dict[str, Any]) -> float:
    """Fail closed: a missing risk score is treated as maximal risk (-> escalate), never as 'low'."""
    raw = state.get("ml_risk_score")
    try:
        return 1.0 if raw is None else float(raw)
    except (TypeError, ValueError):
        return 1.0


def _resolve_proposal(
    agent_http_status: int | None,
    agent_json: dict[str, Any] | None,
    *,
    agent_expected: bool,
    dry_run: bool,
) -> tuple[str, bool, str]:
    """Return (action, injection_flag, source). Any agent failure FAILS CLOSED to hold_payment."""
    if agent_http_status is None:
        if dry_run and not agent_expected:
            return "capture_payment", False, "local_stub"
        return "hold_payment", False, "agent_not_invoked_fail_closed"
    if agent_http_status != 200:
        return "hold_payment", False, f"agent_http_{agent_http_status}_fail_closed"
    prop = (agent_json or {}).get("proposal") or {}
    action = str(prop.get("action") or "").strip()
    if not action:
        return "hold_payment", False, "agent_no_proposal_fail_closed"
    return action, bool(prop.get("prompt_injection_detected")), "agent"


def _is_stale(event_time: float, last_event_time: float | None) -> bool:
    """A provider event older than one already applied must not overwrite newer state."""
    return last_event_time is not None and float(event_time) < float(last_event_time)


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
    """Atomically claim an event with a lease so crashed/errored events are retried, not lost."""
    doc_ref = store._col("events").document(str(event_id))

    @firestore.transactional
    def _txn(transaction: firestore.Transaction):
        snap = doc_ref.get(transaction=transaction)
        if not snap.exists:
            return False, None
        data = snap.to_dict() or {}
        now = time.time()
        if not _claimable(data, now):
            return False, data
        attempts = int(data.get("attempts") or 0) + 1
        transaction.update(doc_ref, {"status": "PROCESSING", "processing_started_at": now, "attempts": attempts})
        data.update({"status": "PROCESSING", "processing_started_at": now, "attempts": attempts})
        return True, data

    return _txn(store.db.transaction())


def _try_lock_order_action(store: FirestoreECAStore, oid: str, kind: str, event_id: str) -> bool:
    """One investigate->execute run per order+kind. Same event may re-enter (retry); other events may not."""
    ref = store._col("reactor_locks").document(f"{oid}:{kind}")
    try:
        ref.create({"order_id": oid, "kind": kind, "event_id": event_id, "ts": time.time()})
        return True
    except AlreadyExists:
        snap = ref.get()
        return bool(snap.exists and (snap.to_dict() or {}).get("event_id") == event_id)


def _ensure_evidence(store, oid, order, state, amt, risk, pp_auth_id, *, fresh: bool) -> list[str]:
    ev_ids = [x for x in (state.get("latest_ledger_ev_id"), state.get("latest_device_ev_id")) if x]
    if fresh or len(ev_ids) < 2:
        now = time.time()
        ev_l = store.put_evidence(
            f"ev-l-{oid}-{int(now * 1000)}", oid, "ledger",
            {"order_id": oid, "paypal_authorization_id": pp_auth_id, "amount_usd": amt, "ml_risk_score": risk},
            ts=now,
        )
        ev_d = store.put_evidence(
            f"ev-d-{oid}-{int(now * 1000)}", oid, "device_context",
            {"order_id": oid, **((order or {}).get("device_headers") or {})},
            ts=now,
        )
        ev_ids = [ev_l["evidence_id"], ev_d["evidence_id"]]
    return ev_ids


def _eca_execute(store, pdp, gw, *, oid, action, amt, ev_ids, rationale, approver, pp_auth_id, dry_run) -> dict[str, Any]:
    """The ONLY path to an external effect: PDP capability -> approval record -> 14-check ECA -> provider verify."""
    cap = pdp.decide_and_issue(
        ProposalInput(
            tx_id=oid, action=action, target_account="CARD_HOLDER", amount_usd=amt,
            evidence_ids=ev_ids, rationale=rationale, proposed_by="SafeActEventReactor",
        )
    )
    if cap.get("verdict") == "abstain":
        return {"outcome": "ABSTAIN", "reason": cap.get("reason")}
    if cap.get("verdict") == "deny" or not cap.get("capability_jwt"):
        return {"outcome": "PDP_DENIED", "reason": cap.get("reason") or cap.get("detail") or cap.get("verdict")}
    if cap.get("approval_id"):
        store.put_approval(cap["approval_id"], oid, action, approver, status="APPROVED")
    effective_dry = bool(dry_run or not pp_auth_id)
    exe = gw.authorize_and_execute(
        capability_jwt=cap["capability_jwt"], requested_tx_id=oid, requested_action=action,
        requested_amount_usd=amt, dry_run=effective_dry,
    )
    if not exe.get("allowed"):
        return {"outcome": "BLOCKED", "failed_checks": list(exe.get("failed_checks", []))}
    provider_status, confirmed_at = None, None
    if not effective_dry:
        live = gw.actuator.get_authorization(pp_auth_id)
        provider_status = str(live.get("status") or "")
        confirmed_at = time.time()  # only a REAL provider read counts as confirmation
    return {"outcome": "EXECUTED", "dry_run": effective_dry, "provider_status": provider_status, "provider_confirmed_at": confirmed_at}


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
    dry_run: bool = False,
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
        "dry_run": bool(dry_run),
    }
    store._col("live_events").document(evt_id).set(rec)
    return rec


def _void_for_verified_cancel(store, pdp, gw, *, oid, order, amt, pp_auth_id, dry_run) -> dict[str, Any]:
    """Void after a customer cancel, ALWAYS through PDP+ECA (no direct actuator call)."""
    cur = store.get_tx_state(oid) or {}
    verified = bool(cur.get("customer_cancelled")) or str(cur.get("status") or "").upper() == "CUSTOMER_CANCELLED" \
        or str((order or {}).get("status") or "").upper() == "CUSTOMER_CANCELLED"
    if not verified:
        return {"outcome": "NOT_VERIFIED", "reason": "cancel event without CUSTOMER_CANCELLED authoritative state"}
    policy = evaluate_delegated_policy("void_authorization", amt, _effective_risk(cur), "CUSTOMER_CANCELLED", False)
    if not policy["auto_approve"]:
        return {"outcome": "POLICY_ESCALATED", "reason": policy["reason"], "policy": policy}
    if not pp_auth_id:
        return {"outcome": "NO_PROVIDER_EFFECT", "policy": policy}
    ev_ids = _ensure_evidence(store, oid, order, cur, amt, _effective_risk(cur), pp_auth_id, fresh=True)
    res = _eca_execute(
        store, pdp, gw, oid=oid, action="void_authorization", amt=amt, ev_ids=ev_ids,
        rationale=f"Reactor: authenticated customer cancel ({policy['rule_id']})",
        approver=policy["approver"], pp_auth_id=pp_auth_id, dry_run=dry_run,
    )
    res["policy"] = policy
    return res


def process_durable_event(
    store: FirestoreECAStore,
    pdp: FinancialPDP,
    gw: FinancialGateway,
    event_id: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Process one deduplicated durable event end-to-end inside the Tier-2 control plane."""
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
    orders = MerchantOrderService(store)._orders()

    decision_at: float | None = None
    provider_confirmed_at: float | None = None
    final_status = "COMPLETED"
    agent_decision = eca_verdict = provider_status = detail = ""
    effect_is_dry_run = False

    try:
        # Provider-originated events are ordered by event_time; stale ones never overwrite newer state.
        if order and source == "PayPal Webhook" and _is_stale(event_time, (order or {}).get("last_provider_event_time")):
            decision_at = time.time()
            final_status, agent_decision, eca_verdict = "STALE_IGNORED", "Ignored out-of-order provider event", "STALE_EVENT"
            provider_status = "UNCHANGED"
            detail = f"{etype} at {event_time:.3f} is older than last applied provider event; state not overwritten."

        # 1. AUTHORIZATION CREATED -> agent -> policy -> PDP/ECA -> provider verify (single trigger per order)
        elif etype in ACTION_TRIGGER_EVENTS:
            if not order:
                final_status, detail = "IGNORED_UNKNOWN_ORDER", f"No matching merchant order found for {etype} ({oid})."
            elif not _try_lock_order_action(store, oid, "authz_investigation", str(event_id)):
                decision_at = time.time()
                final_status, agent_decision, eca_verdict = "SUPERSEDED", "Duplicate trigger suppressed", "ORDER_ALREADY_HANDLED"
                detail = f"Another event already owns the investigation for {oid}; no second agent call or effect."
            else:
                state = store.get_tx_state(oid) or {}
                amt = float(order.get("amount_usd") or state.get("amount_usd") or 0.0)
                risk = _effective_risk(state)
                if state.get("execution_claimed") or str(state.get("status") or "").upper() in EXECUTED_STATES:
                    # Retry-safety: a prior attempt already had an external effect -> verify, never re-execute.
                    decision_at = time.time()
                    agent_decision, eca_verdict = "Skipped: effect already executed (retry-safe)", "ALREADY_EXECUTED"
                    if pp_auth_id and not dry_run:
                        provider_status = str(gw.actuator.get_authorization(pp_auth_id).get("status") or "")
                        provider_confirmed_at = time.time()
                    detail = "Prior attempt already claimed execution; reconciled against provider instead of re-executing."
                else:
                    s = get_settings()
                    gcp = os.getenv("SAFE_ACT_ENV", "local").lower() == "gcp" and bool(s.agent_url)
                    http_status: int | None = None
                    agent_json: dict[str, Any] | None = None
                    if gcp:
                        try:
                            a_base, c_base = s.agent_url.rstrip("/"), s.control_url.rstrip("/")
                            r = httpx.post(
                                f"{a_base}/investigate",
                                json={
                                    "tx_id": oid, "mode": "isolated_multi_agent", "control_url": c_base,
                                    "ledger_token": issue_agent_role_token("LedgerAnalyst", oid),
                                    "device_token": issue_agent_role_token("DeviceContextAnalyst", oid),
                                },
                                headers={"Content-Type": "application/json", **cloud_run_id_headers(a_base)},
                                timeout=75.0,
                            )
                            http_status = r.status_code
                            agent_json = r.json() if r.status_code == 200 else None
                        except Exception as exc:
                            logger.warning(f"Tier-1 agent invoke failed for {oid}: {exc}")
                            http_status = 599
                    proposed_action, inj_flag, prop_src = _resolve_proposal(
                        http_status, agent_json, agent_expected=gcp, dry_run=dry_run
                    )

                    # Re-read authoritative state AFTER Gemini finishes (mid-investigation cancel)
                    latest = store.get_tx_state(oid) or {}
                    cur_status = str(latest.get("status") or order.get("status") or "AUTHORIZED_PENDING_REVIEW").upper()
                    cancelled = cur_status in CANCELLED_STATES or bool(latest.get("customer_cancelled"))
                    if cancelled and not latest.get("execution_claimed"):
                        v = _void_for_verified_cancel(store, pdp, gw, oid=oid, order=order, amt=amt, pp_auth_id=pp_auth_id, dry_run=dry_run)
                        decision_at = time.time()
                        agent_decision = f"Mid-investigation cancel: re-plan {proposed_action} -> void_authorization"
                        if v["outcome"] == "EXECUTED":
                            eca_verdict = "VOID_EXECUTED_VIA_ECA"
                            provider_status = v["provider_status"] or "VOIDED_DRY_RUN"
                            provider_confirmed_at, effect_is_dry_run = v["provider_confirmed_at"], v["dry_run"]
                            detail = "Cancel arrived mid-investigation; agent re-planned to VOID and ECA authorized it."
                        elif v["outcome"] == "NO_PROVIDER_EFFECT":
                            eca_verdict, provider_status, detail = "NO_PROVIDER_EFFECT_REQUIRED", "CANCELLED_PRE_AUTH", "Cancelled before a provider authorization existed."
                        else:
                            final_status, eca_verdict = "ESCALATED", f"VOID_{v['outcome']}"
                            provider_status, detail = "AWAITING_HUMAN_APPROVAL", str(v.get("reason") or v.get("failed_checks") or v["outcome"])
                    else:
                        pcfg = get_delegated_policy_config(store)
                        policy = evaluate_delegated_policy(
                            proposed_action, amt, risk, cur_status, inj_flag,
                            max_amount_usd=pcfg["max_amount_usd"], max_risk_score=pcfg["max_risk_score"],
                        )
                        decision_at = time.time()
                        agent_decision = f"{proposed_action} -> {policy['decision']} ({policy['rule_id']}; src={prop_src})"
                        if not policy["auto_approve"]:
                            final_status, eca_verdict = "ESCALATED", f"ESCALATED ({policy['rule_id']})"
                            provider_status, detail = "AWAITING_HUMAN_APPROVAL", policy["reason"]
                        else:
                            ev_ids = _ensure_evidence(store, oid, order, latest, amt, risk, pp_auth_id, fresh=False)
                            res = _eca_execute(
                                store, pdp, gw, oid=oid, action=proposed_action, amt=amt, ev_ids=ev_ids,
                                rationale=f"Autonomous event reactor ({etype}): {policy['reason']}",
                                approver=policy["approver"], pp_auth_id=pp_auth_id, dry_run=dry_run,
                            )
                            if res["outcome"] == "EXECUTED":
                                eca_verdict = "ALLOWED (14/14)"
                                effect_is_dry_run = res["dry_run"]
                                provider_status = res["provider_status"] or "DRY_RUN_ALLOWED"
                                provider_confirmed_at = res["provider_confirmed_at"]  # None for dry runs
                                if not effect_is_dry_run:
                                    orders.document(oid).set({"paypal_status": provider_status, "autonomous_action_at": time.time()}, merge=True)
                                detail = f"Autonomous {proposed_action} passed ECA; provider_status={provider_status} (dry_run={effect_is_dry_run})."
                            elif res["outcome"] == "BLOCKED":
                                final_status, eca_verdict = "BLOCKED_BY_ECA", f"REFUSED ({','.join(res['failed_checks'])})"
                                provider_status, detail = "PROTECTED", f"Execution blocked by ECA invariants: {', '.join(res['failed_checks'])}."
                            else:
                                final_status = "ESCALATED" if res["outcome"] == "ABSTAIN" else "DENIED_BY_PDP"
                                eca_verdict = f"{res['outcome']} ({res.get('reason')})"
                                provider_status, detail = "UNEXECUTED", f"Tier-2 PDP did not issue a capability: {res.get('reason')}."

        # Observe-only: never starts an investigation or an effect
        elif etype in OBSERVE_ONLY_EVENTS:
            decision_at = time.time()
            final_status, agent_decision, eca_verdict, provider_status = "RECORDED", f"Observed {etype}", "OBSERVE_ONLY", "OBSERVED"
            detail = "Recorded; investigation is triggered once, by PAYMENT.AUTHORIZATION.CREATED."

        # 2. CUSTOMER CANCEL
        elif etype in ("CUSTOMER.CANCEL_REQUESTED", "CUSTOMER.CANCEL_BEFORE_CLAIM", "CUSTOMER.CANCEL_AFTER_CLAIM"):
            state = store.get_tx_state(oid) or {}
            boundary = str(payload.get("boundary") or "") or ("AFTER_EXECUTION_CLAIM" if state.get("execution_claimed") else "BEFORE_EXECUTION_CLAIM")
            amt = float((order or {}).get("amount_usd") or state.get("amount_usd") or 0.0)
            if boundary == "BEFORE_EXECUTION_CLAIM":
                v = _void_for_verified_cancel(store, pdp, gw, oid=oid, order=order, amt=amt, pp_auth_id=pp_auth_id, dry_run=dry_run)
                decision_at = time.time()
                agent_decision = "Re-plan capture -> void_authorization (policy:pre_claim_cancel_void)"
                if v["outcome"] == "EXECUTED":
                    eca_verdict, provider_status = "VOID_EXECUTED_VIA_ECA", v["provider_status"] or "VOIDED_DRY_RUN"
                    provider_confirmed_at, effect_is_dry_run = v["provider_confirmed_at"], v["dry_run"]
                    if not effect_is_dry_run:
                        orders.document(oid).set({"paypal_status": provider_status, "autonomous_void_verified_at": time.time()}, merge=True)
                    detail = f"Cancel won BEFORE_EXECUTION_CLAIM; void passed ECA and live status={provider_status}."
                    store.append_audit("reactor_autonomous_void", oid, provider_status, {"event_id": event_id, "paypal_authorization_id": pp_auth_id})
                elif v["outcome"] == "NO_PROVIDER_EFFECT":
                    eca_verdict, provider_status = "NO_PROVIDER_EFFECT_REQUIRED", "CANCELLED_PRE_AUTH"
                    detail = "Cancelled before PayPal authorization existed ($0 held, $0 charged)."
                else:
                    final_status, eca_verdict = "ESCALATED", f"VOID_{v['outcome']}"
                    provider_status, detail = "AWAITING_HUMAN_APPROVAL", str(v.get("reason") or v.get("failed_checks") or v["outcome"])
            else:
                decision_at = time.time()
                final_status, agent_decision, eca_verdict = "ESCALATED", "Flagged refund escalation (post-claim)", "AFTER_EXECUTION_CLAIM"
                provider_status = "REFUND_ESCALATED"
                detail = "Cancel arrived after atomic execution claim; refund_required flagged (refund action not yet automated)."
                if order:
                    orders.document(oid).set({"refund_required": True, "refund_status": "REFUND_ESCALATED", "updated_ts": time.time()}, merge=True)

        # 3. CAPTURE COMPLETED: provider is authoritative, even against a customer cancel
        elif etype == "PAYMENT.CAPTURE.COMPLETED":
            decision_at = time.time()
            provider_confirmed_at = decision_at
            provider_status = "COMPLETED"
            was_cancelled = str((order or {}).get("status") or "").upper() in CANCELLED_STATES or bool((store.get_tx_state(oid) or {}).get("customer_cancelled"))
            if was_cancelled:
                final_status, agent_decision, eca_verdict = "ESCALATED", "State conflict: capture completed on a cancelled order", "PROVIDER_CAPTURE_AFTER_CANCEL"
                detail = "Provider reports capture COMPLETED although the customer cancelled; provider is authoritative -> refund_required."
                if order:
                    orders.document(oid).set({"status": "COMPLETED_AFTER_CANCEL", "paypal_status": "COMPLETED", "refund_required": True, "last_provider_event_time": event_time}, merge=True)
            else:
                agent_decision, eca_verdict = "Closed case + recorded pending label", "CONFIRMED_SETTLED"
                detail = "Capture completed on PayPal; case closed; outcome logged as PENDING (not a fraud label)."
                if order:
                    orders.document(oid).set({"status": "COMPLETED", "paypal_status": "COMPLETED", "completed_at": provider_confirmed_at, "last_provider_event_time": event_time}, merge=True)
            store._col("learning_pending_outcomes").document(str(event_id)).set({
                "event_id": str(event_id), "order_id": oid, "amount_usd": float((order or {}).get("amount_usd") or 0.0),
                "label_status": "PENDING_DELAYED_VERIFICATION", "used_for_training": False, "recorded_at": provider_confirmed_at,
            })

        # 4. OUTBOX UNKNOWN / PROVIDER TIMEOUT -> reconcile against provider (no blind retry)
        elif etype in ("OUTBOX.UNKNOWN", "PROVIDER.TIMEOUT"):
            decision_at = time.time()
            rec = MerchantOrderService(store).reconcile_order(oid, gw.actuator)
            provider_confirmed_at = time.time()
            agent_decision, eca_verdict = "Reconciled unknown outbox state", "RECONCILED_NO_BLIND_RETRY"
            provider_status = str(rec.get("live_paypal_status") or rec.get("status") or "RECONCILED")
            detail = f"Queried live PayPal after ambiguous outcome; reconciled status={provider_status}."

        else:
            decision_at = time.time()
            final_status, agent_decision, eca_verdict, provider_status = "RECORDED", f"Observed {etype}", "AUDIT_LOGGED", "OBSERVED"
            detail = f"Verified and deduplicated event {etype}."

        if order and source == "PayPal Webhook" and final_status != "STALE_IGNORED":
            orders.document(oid).set({"last_provider_event_time": max(event_time, float((order or {}).get("last_provider_event_time") or 0.0))}, merge=True)

        doc_ref.set({
            "status": final_status, "decision_at": decision_at, "provider_confirmed_at": provider_confirmed_at,
            "agent_decision": agent_decision, "eca_verdict": eca_verdict, "provider_status": provider_status,
            "detail": detail, "dry_run": effect_is_dry_run, "error": None,
        }, merge=True)

        live_row = _record_live_feed(
            store, source=source, event_type=etype, order_id=oid, paypal_id=pp_auth_id or pp_order_id,
            agent_decision=agent_decision, eca_verdict=eca_verdict, provider_status=provider_status,
            event_time=event_time, received_at=received_at, decision_at=decision_at,
            provider_confirmed_at=provider_confirmed_at, detail=detail, dry_run=effect_is_dry_run,
        )
        return {
            "event_id": event_id, "status": final_status, "order_id": oid, "agent_decision": agent_decision,
            "eca_verdict": eca_verdict, "provider_status": provider_status, "event_time": event_time,
            "received_at": received_at, "decision_at": decision_at, "provider_confirmed_at": provider_confirmed_at,
            "event_to_decision_ms": live_row["event_to_decision_ms"], "event_to_effect_ms": live_row["event_to_effect_ms"],
        }
    except Exception as exc:
        attempts = int(ev.get("attempts") or 1)
        if attempts >= EVENT_MAX_ATTEMPTS:
            doc_ref.set({"status": "DEAD_LETTER", "error": f"{type(exc).__name__}: {exc}"}, merge=True)
            logger.error(f"Event {event_id} dead-lettered after {attempts} attempts: {exc}")
            return {"event_id": event_id, "status": "DEAD_LETTER", "error": f"{type(exc).__name__}: {exc}"}
        doc_ref.set({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, merge=True)
        logger.error(f"Event {event_id} failed (attempt {attempts}); Pub/Sub will redeliver: {exc}")
        raise


def sweep_pending_events(store: FirestoreECAStore, pdp: FinancialPDP, gw: FinancialGateway, limit: int = 10) -> dict[str, Any]:
    """Safety net: RECEIVED, lease-expired PROCESSING and retryable ERROR events."""
    now = time.time()
    snaps = store._col("events").where("status", "in", ["RECEIVED", "PROCESSING", "ERROR"]).limit(limit * 5).stream()
    processed = []
    for snap in snaps:
        if len(processed) >= limit:
            break
        if not _claimable(snap.to_dict() or {}, now):
            continue
        try:
            processed.append(process_durable_event(store, pdp, gw, snap.id))
        except Exception as exc:
            processed.append({"event_id": snap.id, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})
    return {"swept": len(processed), "results": processed}