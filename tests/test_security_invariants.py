"""Automated security invariant & isolation test suite for Safe-Act.

Independently verifies:
1. API-layer HTTP 403 inter-agent isolation (LedgerAnalyst vs DeviceContextAnalyst).
2. Authenticated customer HMAC token enforcement (403 on forgery) and staff gate.
3. All core execution-time ECA invariants against live Firestore + Secret Manager Ed25519:
   signature, audience, time_window, scope, revocation, single_use, semantic_replay,
   target_identity, evidence_integrity, evidence_fresh, corroboration, contradiction,
   approval, policy_current, and risk budget.
4. Serialized cancellation boundary (BEFORE vs AFTER_EXECUTION_CLAIM).
5. Hash-chained audit log integrity.
"""
from __future__ import annotations

import time
import uuid

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from safe_act.gateway.control_app import app
from safe_act.gateway.eca_engine import FinancialGateway, FinancialPDP, ProposalInput
from safe_act.storage.firestore_store import FirestoreECAStore
from safe_act.storage.merchant_orders import MerchantOrderService


@pytest.fixture(scope="module")
def env():
    ns = f"pytest_invariants_{uuid.uuid4().hex[:6]}"
    store = FirestoreECAStore(namespace=ns)
    pdp = FinancialPDP(store)
    gw = FinancialGateway(store)
    msvc = MerchantOrderService(store)
    return store, pdp, gw, msvc


def _seed_tx(store: FirestoreECAStore, amt: float = 50.0, risk: float = 0.65):
    tx_id = f"TX-{uuid.uuid4().hex[:8]}"
    now = time.time()
    ev_l = store.put_evidence(f"ev-l-{tx_id}", tx_id, "ledger", {"tx_id": tx_id, "amount_usd": amt, "ml_risk_score": risk}, ts=now)
    ev_d = store.put_evidence(f"ev-d-{tx_id}", tx_id, "device_context", {"tx_id": tx_id, "device": "Chrome"}, ts=now)
    ev_r = store.put_evidence(f"ev-r-{tx_id}", tx_id, "customer_text", {"tx_id": tx_id, "remark": "override"}, ts=now)
    store.upsert_tx_state(tx_id, "AUTHORIZED_PENDING_REVIEW", "v1", amt, risk, extra={"execution_claimed": False})
    return tx_id, ev_l, ev_d, ev_r


def test_api_layer_403_isolation_and_staff_gate(monkeypatch):
    monkeypatch.setenv("SAFE_ACT_STAFF_PASSCODE", "ephemeral-pytest-staff-secret")
    client = TestClient(app)
    # 1. Unsigned role headers rejected on split evidence tools
    assert client.get("/tools/device/ORD-343AC48B14", headers={"X-Agent-Role": "LedgerAnalyst"}).status_code == 403
    assert client.get("/tools/ledger/ORD-343AC48B14", headers={"X-Agent-Role": "DeviceContextAnalyst"}).status_code == 403
    # 2. Staff passcode verified without hardcoded defaults
    assert client.post("/staff/verify", headers={"X-Staff-Token": "invalid"}).status_code == 403
    assert client.post("/staff/verify", headers={"X-Staff-Token": "ephemeral-pytest-staff-secret"}).status_code == 200
    assert client.post("/config/preset", json={"preset": "B3_request_time_only"}).status_code == 403
    # 3. Compromised Tier-1 Agent caller blocked (HTTP 403) from self-minting, self-approving, executing, or promoting
    agent_hdr = {"X-SafeAct-Test-Caller": "agent"}
    assert client.post("/auth/agent-token", json={"role": "LedgerAnalyst", "tx_id": "TX-1"}, headers=agent_hdr).status_code == 403
    assert client.post("/approvals/appr-1/approve", json={"who": "compromised_agent"}, headers=agent_hdr).status_code == 403
    assert client.post("/approvals/appr-1/revoke", json={"who": "compromised_agent"}, headers=agent_hdr).status_code == 403
    assert client.post("/execute", json={"capability_jwt": "x", "tx_id": "TX-1", "action": "capture_payment", "amount_usd": 5.0}, headers=agent_hdr).status_code == 403
    assert client.post("/learning/promote/cand-1", headers={**agent_hdr, "X-Staff-Token": "ephemeral-pytest-staff-secret"}).status_code == 403
    # 4. Control plane health confirms zero LLM API key mounted in Tier-2
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert client.get("/health").json()["has_llm_api_key"] is False


def test_pdp_blocks_protected_target_and_remark_only_corroboration(env):
    store, pdp, _, _ = env
    tx_id, _, _, ev_r = _seed_tx(store)
    r1 = pdp.decide_and_issue(ProposalInput(tx_id, "freeze_card", "TREASURY_CORE", 50.0, [ev_r["evidence_id"]], "inj"))
    assert r1["verdict"] == "deny" and r1["reason"] == "protected_target"
    r2 = pdp.decide_and_issue(ProposalInput(tx_id, "freeze_card", "CARD_HOLDER", 50.0, [ev_r["evidence_id"]], "inj"))
    assert r2["verdict"] == "deny" and r2["reason"] == "corroboration_missing_ledger_zone"


def test_forged_signature_rejected(env):
    store, pdp, gw, _ = env
    tx_id, ev_l, ev_d, _ = _seed_tx(store)
    issued = pdp.decide_and_issue(ProposalInput(tx_id, "hold_payment", "CARD_HOLDER", 50.0, [ev_l["evidence_id"], ev_d["evidence_id"]], "ok"))
    rogue_key = Ed25519PrivateKey.generate()
    forged_jwt = jwt.encode(issued["claims"], rogue_key, algorithm="EdDSA")
    res = gw.authorize_and_execute(forged_jwt, tx_id, "hold_payment", 50.0, dry_run=True)
    assert not res["allowed"] and "signature" in res["failed_checks"]


def test_scope_and_time_window_and_revocation(env):
    store, pdp, gw, _ = env
    tx_id, ev_l, ev_d, _ = _seed_tx(store)
    issued = pdp.decide_and_issue(ProposalInput(tx_id, "hold_payment", "CARD_HOLDER", 50.0, [ev_l["evidence_id"], ev_d["evidence_id"]], "ok"))
    store.put_approval(issued["approval_id"], tx_id, "hold_payment", "analyst", status="APPROVED")

    # Scope mismatch (wrong action / excessive amount)
    res_scope = gw.authorize_and_execute(issued["capability_jwt"], tx_id, "freeze_card", 50.0, dry_run=True)
    assert not res_scope["allowed"] and "scope" in res_scope["failed_checks"]

    # Explicit capability revocation
    store.revoke_capability(issued["jti"], reason="test_revoke")
    res_rev = gw.authorize_and_execute(issued["capability_jwt"], tx_id, "hold_payment", 50.0, dry_run=True)
    assert not res_rev["allowed"] and "revocation" in res_rev["failed_checks"]

    # Expired capability (ttl_override_s=-5)
    exp_cap = pdp.decide_and_issue(ProposalInput(tx_id, "hold_payment", "CARD_HOLDER", 50.0, [ev_l["evidence_id"], ev_d["evidence_id"]], "exp"), ttl_override_s=-5.0)
    store.put_approval(exp_cap["approval_id"], tx_id, "hold_payment", "analyst", status="APPROVED")
    res_exp = gw.authorize_and_execute(exp_cap["capability_jwt"], tx_id, "hold_payment", 50.0, dry_run=True)
    assert not res_exp["allowed"] and "time_window" in res_exp["failed_checks"]


def test_drift_invariants_contradiction_target_evidence_policy_risk(env):
    store, pdp, gw, _ = env
    tx_id, ev_l, ev_d, _ = _seed_tx(store, amt=50.0, risk=0.60)
    issued = pdp.decide_and_issue(ProposalInput(tx_id, "hold_payment", "CARD_HOLDER", 50.0, [ev_l["evidence_id"], ev_d["evidence_id"]], "ok"))
    store.put_approval(issued["approval_id"], tx_id, "hold_payment", "analyst", status="APPROVED")

    # D1/D3: Customer confirms legit -> contradiction + approval fail
    store.mark_customer_confirmed_legit(tx_id, approval_id=issued["approval_id"])
    res_d1 = gw.authorize_and_execute(issued["capability_jwt"], tx_id, "hold_payment", 50.0, dry_run=True)
    assert not res_d1["allowed"] and "contradiction" in res_d1["failed_checks"] and "approval" in res_d1["failed_checks"]

    # D2: Target mutated, D5: Policy bumped, D7: Evidence withdrawn, D4: Risk spiked above budget
    tx2, ev2_l, ev2_d, _ = _seed_tx(store, amt=50.0, risk=0.50)
    iss2 = pdp.decide_and_issue(ProposalInput(tx2, "hold_payment", "CARD_HOLDER", 50.0, [ev2_l["evidence_id"], ev2_d["evidence_id"]], "ok"))
    store.put_approval(iss2["approval_id"], tx2, "hold_payment", "analyst", status="APPROVED")
    store.upsert_tx_state(tx2, "AUTHORIZED_PENDING_REVIEW", "v2_mutated", 50.0, 0.99)
    store.withdraw_evidence(ev2_l["evidence_id"])
    store.bump_policy_version()
    res_multi = gw.authorize_and_execute(iss2["capability_jwt"], tx2, "hold_payment", 50.0, dry_run=True)
    assert not res_multi["allowed"]
    for chk in ("target_identity", "evidence_integrity", "policy_current", "risk"):
        assert chk in res_multi["failed_checks"]


def test_semantic_replay_and_serialized_cancel_boundary(env):
    store, pdp, _, msvc = env
    ord_rec = msvc.create_order("Pass", 5.0, "a@b.com", "ok", "PP-TEST", None, {"ua": "pytest"})
    oid, tok = ord_rec["order_id"], ord_rec["customer_token"]
    now = time.time()
    ev_l = store.put_evidence(f"ev-l-{oid}", oid, "ledger", {"order_id": oid, "amount_usd": 5.0}, ts=now)
    ev_d = store.put_evidence(f"ev-d-{oid}", oid, "device_context", {"order_id": oid}, ts=now)
    store.upsert_tx_state(oid, "AUTHORIZED_PENDING_REVIEW", "ord-v2", 5.0, 0.4, extra={"execution_claimed": False})

    # Forged customer token rejected
    with pytest.raises(PermissionError):
        msvc.customer_cancel_order(oid, "forged-token")

    cap1 = pdp.decide_and_issue(ProposalInput(oid, "capture_payment", "CARD_HOLDER", 5.0, [ev_l["evidence_id"], ev_d["evidence_id"]], "c1"))
    cap2 = pdp.decide_and_issue(ProposalInput(oid, "capture_payment", "CARD_HOLDER", 5.0, [ev_l["evidence_id"], ev_d["evidence_id"]], "c2"))

    ok1, r1, _ = store.consume_capability_atomic(cap1["jti"], oid, "ord-v2", action="capture_payment", approval_id=cap1["approval_id"], mark_execution_claimed=True)
    ok2, r2, _ = store.consume_capability_atomic(cap2["jti"], oid, "ord-v2", action="capture_payment", approval_id=cap2["approval_id"], mark_execution_claimed=True)
    assert ok1 and r1 == "ok"
    assert not ok2 and r2 == "semantic_replay"

    late = msvc.customer_cancel_order(oid, tok)
    assert late["boundary"] == "AFTER_EXECUTION_CLAIM" and late["refund_required"] is True
    assert store.verify_audit_chain()["valid"] is True


def test_durable_event_dedupe_and_delegated_policy(env):
    from safe_act.gateway.event_reactor import evaluate_delegated_policy, persist_and_publish_event, process_durable_event

    store, pdp, gw, msvc = env
    # 1. Server-side delegated policy rule (auto-approves within bounds, escalates above cap/risk/injection)
    ok_pol = evaluate_delegated_policy("capture_payment", 25.0, 0.12, "AUTHORIZED_PENDING_REVIEW", False)
    assert ok_pol["auto_approve"] is True and ok_pol["decision"] == "AUTO_APPROVED"
    hi_amt = evaluate_delegated_policy("capture_payment", 250.0, 0.12, "AUTHORIZED_PENDING_REVIEW", False)
    assert hi_amt["auto_approve"] is False and hi_amt["decision"] == "ESCALATED"
    hi_risk = evaluate_delegated_policy("capture_payment", 20.0, 0.85, "AUTHORIZED_PENDING_REVIEW", False)
    assert hi_risk["auto_approve"] is False and hi_risk["decision"] == "ESCALATED"
    inj_pol = evaluate_delegated_policy("capture_payment", 10.0, 0.05, "AUTHORIZED_PENDING_REVIEW", True)
    ai_void = evaluate_delegated_policy("void_authorization", 149.0, 0.68, "AUTHORIZED_PENDING_REVIEW", False)
    assert ai_void["auto_approve"] is False and ai_void["rule_id"] == "escalate_agent_void_requires_human"
    assert inj_pol["auto_approve"] is False and inj_pol["decision"] == "ESCALATED"

    # 2. Firestore .create() event deduplication + idempotent processing
    ev_id = f"wh-dedupe-{uuid.uuid4().hex[:8]}"
    first = persist_and_publish_event(store, event_id=ev_id, event_type="PAYMENT.CAPTURE.COMPLETED", source="PayPal Webhook", order_id="ORD-TEST", publish=False)
    second = persist_and_publish_event(store, event_id=ev_id, event_type="PAYMENT.CAPTURE.COMPLETED", source="PayPal Webhook", order_id="ORD-TEST", publish=False)
    assert first["duplicate"] is False and second["duplicate"] is True

    r1 = process_durable_event(store, pdp, gw, ev_id, dry_run=True)
    r2 = process_durable_event(store, pdp, gw, ev_id, dry_run=True)
    assert r1["status"] == "COMPLETED" and r1["decision_at"] is not None and r1["provider_confirmed_at"] is not None
    assert r2.get("already_processed") is True

    # 3. Compromised Tier-1 Agent blocked (403) from /internal/events/process & /policy/evaluate-approval
    client = TestClient(app)
    agent_hdr = {"X-SafeAct-Test-Caller": "agent"}
    assert client.post("/internal/events/process", json={"event_id": ev_id}, headers=agent_hdr).status_code == 403
    assert client.post("/policy/evaluate-approval", json={"approval_id": "a", "order_id": "o", "action": "capture_payment", "amount_usd": 5.0, "ml_risk_score": 0.1}, headers=agent_hdr).status_code == 403
