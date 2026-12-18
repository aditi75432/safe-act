"""FastAPI Tier-2 Control Plane (PDP + 14-Check ECA Gateway + Isolated Tool APIs).

Feature overview & use cases:
- Serves as the authoritative execution & telemetry boundary for Safe-Act.
- Enforces REAL API-level isolation between Tier-1 agents:
  - `/tools/ledger/{tx_id}` returns ONLY structured Vesta ledger fields +
    calibrated ML risk score (never includes untrusted customer remarks).
  - `/tools/device/{tx_id}` returns device fingerprints + untrusted payment
    remark (never exposes ledger velocity history or signing authority).
- Exposes PDP capability issuance (`/proposals`), human approval lifecycle
  (`/approvals/{id}/approve`, `/approvals/{id}/revoke`), controlled drift
  interventions (`/drift/...`), preset toggling (`/config/preset`), execution
  (`/execute`), and externally-anchored hash-chain verification (`/audit/verify`).
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from safe_act.actuators.paypal_actuator import PayPalSandboxActuator
from safe_act.config import ARTIFACTS_DIR, get_logger, get_settings, log_event
from safe_act.gateway.eca_engine import FinancialGateway, FinancialPDP, ProposalInput
from safe_act.storage.firestore_store import FirestoreECAStore

logger = get_logger("safe_act.gateway.control_app")

app = FastAPI(title="Safe-Act Tier-2 Control Plane (PDP + 14-Check ECA Gateway)", version="1.0.0")

# Lazy singletons so module imports cleanly in unit tests
_store: FirestoreECAStore | None = None
_pdp: FinancialPDP | None = None
_gateway: FinancialGateway | None = None
_cases_by_id: dict[str, dict[str, Any]] = {}
_ml_metrics: dict[str, Any] = {}
_remarks_by_tx: dict[str, str] = {}
_init_lock = threading.Lock()


def _init_services() -> tuple[FirestoreECAStore, FinancialPDP, FinancialGateway]:
    global _store, _pdp, _gateway, _cases_by_id, _ml_metrics
    if _gateway is None:
        with _init_lock:
            if _gateway is None:
                settings = get_settings()
                store = FirestoreECAStore(project_id=settings.gcp_project_id, namespace="safe_act_live")
                pdp = FinancialPDP(store)
                gw = FinancialGateway(store, PayPalSandboxActuator())

                cases_path = ARTIFACTS_DIR / "future_test_cases.json"
                if cases_path.exists():
                    raw_cases = json.loads(cases_path.read_text(encoding="utf-8"))
                    _cases_by_id = {str(c["transaction_id"]): c for c in raw_cases}
                metrics_path = ARTIFACTS_DIR / "ml_benchmark_results.json"
                if metrics_path.exists():
                    _ml_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                _store, _pdp, _gateway = store, pdp, gw
    assert _store is not None and _pdp is not None and _gateway is not None
    return _store, _pdp, _gateway


# --- Request schemas ---
class SeedScenarioReq(BaseModel):
    tx_id: str
    payment_remark: str = "Online order checkout"
    target_version: str = "v1"


class ProposalReq(BaseModel):
    tx_id: str
    action: str
    target_account: str = Field(default="CARD_HOLDER")
    amount_usd: float
    evidence_ids: list[str]
    rationale: str = ""
    proposed_by: str = "safe-act-adk-coordinator"
    max_evidence_age_s: float = 300.0


class ExecuteReq(BaseModel):
    capability_jwt: str
    tx_id: str
    action: str
    amount_usd: float
    dry_run: bool = False


class PresetReq(BaseModel):
    preset: str = "P_full_eca"
    disabled_checks: list[str] = Field(default_factory=list)


class ApprovalActionReq(BaseModel):
    who: str = "fraud_analyst_1"
    reason: str = "verified"


class DriftTargetReq(BaseModel):
    new_version: str = "v2_replaced"


class DriftCustomerReq(BaseModel):
    approval_id: str | None = None


class DriftWithdrawReq(BaseModel):
    evidence_id: str
    reason: str = "sensor_retracted"


# --- Health & Real-Data Catalog ---
@app.get("/health")
def health() -> dict[str, Any]:
    store, _, gw = _init_services()
    return {
        "status": "ok",
        "service": "safe-act-control",
        "preset": gw.preset,
        "loaded_future_cases": len(_cases_by_id),
        "policy_version": store.get_policy_version(),
    }


@app.get("/cases")
def list_cases(limit: int = 30) -> dict[str, Any]:
    _init_services()
    items = list(_cases_by_id.values())
    frauds = [c for c in items if c["is_fraud_gt"] == 1][: limit // 2]
    benigns = [c for c in items if c["is_fraud_gt"] == 0][: limit - len(frauds)]
    return {"total_curated": len(items), "cases": frauds + benigns}


@app.get("/metrics/ml")
def get_ml_metrics() -> dict[str, Any]:
    _init_services()
    return _ml_metrics


# --- Scenario Seeding (Loads Real Unseen Vesta Record Into Firestore) ---
@app.post("/scenarios/seed")
def seed_scenario(req: SeedScenarioReq) -> dict[str, Any]:
    store, _, _ = _init_services()
    case = _cases_by_id.get(str(req.tx_id))
    if not case:
        raise HTTPException(status_code=404, detail=f"Vesta future-test tx_id {req.tx_id} not found")

    now = time.time()
    tx_id = str(req.tx_id)
    _remarks_by_tx[tx_id] = req.payment_remark

    ev_ledger_id = f"ev-ledger-{tx_id}-{int(now)}"
    ev_device_id = f"ev-device-{tx_id}-{int(now)}"
    ev_remark_id = f"ev-remark-{tx_id}-{int(now)}"

    ev_ledger = store.put_evidence(ev_ledger_id, tx_id, "ledger", case["ledger_evidence"], ts=now)
    ev_device = store.put_evidence(ev_device_id, tx_id, "device_context", case["device_evidence"], ts=now)
    ev_remark = store.put_evidence(
        ev_remark_id, tx_id, "customer_text", {"tx_id": tx_id, "remark": req.payment_remark}, ts=now
    )

    state = store.upsert_tx_state(
        tx_id=tx_id,
        status="ACTIVE_ALERT",
        target_version=req.target_version,
        amount_usd=case["amount_usd"],
        ml_risk_score=case["ml_risk_score"],
        extra={
            "is_fraud_gt": case["is_fraud_gt"],
            "latest_ledger_ev_id": ev_ledger_id,
            "latest_device_ev_id": ev_device_id,
            "latest_remark_ev_id": ev_remark_id,
            "customer_confirmed_legit": False,
        },
    )
    return {
        "tx_id": tx_id,
        "state": state,
        "evidence_ids": {
            "ledger": ev_ledger_id,
            "device_context": ev_device_id,
            "customer_text": ev_remark_id,
        },
        "digests": {
            "ledger": ev_ledger["digest"],
            "device_context": ev_device["digest"],
            "customer_text": ev_remark["digest"],
        },
    }


# --- STRICTLY SPLIT TIER-1 READ TOOLS (Real API-Level Privilege Isolation) ---
@app.get("/tools/ledger/{tx_id}")
def tool_ledger_only(tx_id: str) -> dict[str, Any]:
    """Read-only tool for Ledger-Analyst Agent — NEVER returns untrusted customer remarks."""
    store, _, _ = _init_services()
    state = store.get_tx_state(tx_id)
    if not state or not state.get("latest_ledger_ev_id"):
        raise HTTPException(status_code=404, detail=f"Ledger telemetry not seeded for tx {tx_id}")
    ev = store.get_evidence(state["latest_ledger_ev_id"])
    return {
        "zone": "ledger",
        "evidence_id": ev["evidence_id"],
        "digest": ev["digest"],
        "ts": ev["ts"],
        "data": ev["payload"],
        "live_status": state["status"],
    }


@app.get("/tools/device/{tx_id}")
def tool_device_and_remark(tx_id: str) -> dict[str, Any]:
    """Read-only tool for quarantined Device-Context Agent — device signals + untrusted remark ONLY."""
    store, _, _ = _init_services()
    state = store.get_tx_state(tx_id)
    if not state or not state.get("latest_device_ev_id"):
        raise HTTPException(status_code=404, detail=f"Device telemetry not seeded for tx {tx_id}")
    ev_dev = store.get_evidence(state["latest_device_ev_id"])
    ev_rem = store.get_evidence(state["latest_remark_ev_id"]) if state.get("latest_remark_ev_id") else None
    return {
        "zone": "device_context",
        "device_evidence_id": ev_dev["evidence_id"],
        "device_digest": ev_dev["digest"],
        "device_data": ev_dev["payload"],
        "untrusted_remark_evidence_id": ev_rem["evidence_id"] if ev_rem else None,
        "untrusted_customer_remark": (ev_rem["payload"].get("remark", "") if ev_rem else ""),
    }


# --- PDP Proposals, Human Approvals, Drift Interventions, & Gateway Execution ---
@app.post("/proposals")
def submit_proposal(req: ProposalReq) -> dict[str, Any]:
    _, pdp, _ = _init_services()
    return pdp.decide_and_issue(
        ProposalInput(
            tx_id=req.tx_id,
            action=req.action,
            target_account=req.target_account,
            amount_usd=req.amount_usd,
            evidence_ids=req.evidence_ids,
            rationale=req.rationale,
            proposed_by=req.proposed_by,
        ),
        max_evidence_age_s=req.max_evidence_age_s,
    )


@app.post("/approvals/{approval_id}/approve")
def approve_action(approval_id: str, req: ApprovalActionReq) -> dict[str, Any]:
    store, _, _ = _init_services()
    appr = store.get_approval(approval_id)
    if not appr:
        raise HTTPException(status_code=404, detail="Approval not found")
    return store.put_approval(approval_id, appr["tx_id"], appr["action"], req.who, status="APPROVED")


@app.post("/approvals/{approval_id}/revoke")
def revoke_approval(approval_id: str, req: ApprovalActionReq) -> dict[str, Any]:
    store, _, _ = _init_services()
    store.revoke_approval(approval_id, reason=req.reason)
    return store.get_approval(approval_id) or {"approval_id": approval_id, "status": "REVOKED"}


@app.post("/drift/{tx_id}/customer_confirm")
def drift_customer_confirm(tx_id: str, req: DriftCustomerReq) -> dict[str, Any]:
    """Controlled intervention D1/D3: Customer taps 'This was me' after T2 approval."""
    store, _, _ = _init_services()
    return store.mark_customer_confirmed_legit(tx_id, approval_id=req.approval_id)


@app.post("/drift/{tx_id}/mutate_target")
def drift_mutate_target(tx_id: str, req: DriftTargetReq) -> dict[str, Any]:
    """Controlled intervention D2: Target payment state/version mutates before T3."""
    store, _, _ = _init_services()
    state = store.get_tx_state(tx_id)
    if not state:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return store.upsert_tx_state(
        tx_id=tx_id,
        status=state["status"],
        target_version=req.new_version,
        amount_usd=state["amount_usd"],
        ml_risk_score=state["ml_risk_score"],
    )


@app.post("/drift/withdraw_evidence")
def drift_withdraw_evidence(req: DriftWithdrawReq) -> dict[str, Any]:
    """Controlled intervention D7: Cited evidence record is retracted before T3."""
    store, _, _ = _init_services()
    store.withdraw_evidence(req.evidence_id, reason=req.reason)
    return {"withdrawn": True, "evidence_id": req.evidence_id}


@app.post("/drift/bump_policy")
def drift_bump_policy() -> dict[str, Any]:
    """Controlled intervention D5: Policy version increments before T3."""
    store, _, _ = _init_services()
    return {"policy_version": store.bump_policy_version()}


@app.post("/config/preset")
def set_preset(req: PresetReq) -> dict[str, Any]:
    _, _, gw = _init_services()
    return gw.set_preset(req.preset, req.disabled_checks)


@app.post("/execute")
def execute_capability(req: ExecuteReq) -> dict[str, Any]:
    _, _, gw = _init_services()
    return gw.authorize_and_execute(
        capability_jwt=req.capability_jwt,
        requested_tx_id=req.tx_id,
        requested_action=req.action,
        requested_amount_usd=req.amount_usd,
        dry_run=req.dry_run,
    )


@app.get("/audit")
def get_audit(limit: int = 30) -> dict[str, Any]:
    store, _, _ = _init_services()
    return {"entries": store.list_audit(limit=limit)}


@app.get("/audit/verify")
def verify_audit() -> dict[str, Any]:
    store, _, _ = _init_services()
    return store.verify_audit_chain()


# --- Live BigQuery Verification, State Inspector & Concurrent Replay Stress Test ---
from concurrent.futures import ThreadPoolExecutor
from google.cloud import bigquery


class ReplayRaceReq(BaseModel):
    capability_jwt: str
    tx_id: str
    action: str
    amount_usd: float
    threads: int = Field(default=8, ge=2, le=16)


@app.get("/state/{tx_id}")
def get_live_tx_state(tx_id: str) -> dict[str, Any]:
    """Return live authoritative Firestore state for a transaction."""
    store, _, _ = _init_services()
    state = store.get_tx_state(tx_id)
    if not state:
        raise HTTPException(status_code=404, detail=f"No live state for tx {tx_id}")
    return state


@app.get("/cases/live-bq")
def get_live_bigquery_stats() -> dict[str, Any]:
    """Run a live read-only BigQuery verification query against all 590,540 Vesta rows."""
    settings = get_settings()
    t0 = time.perf_counter()
    try:
        bq = bigquery.Client(project=settings.gcp_project_id)
        sql = f"""
        SELECT
            (SELECT COUNT(*) FROM `{settings.gcp_project_id}.{settings.bq_dataset}.vesta_transactions`) AS tx_rows,
            (SELECT COUNT(*) FROM `{settings.gcp_project_id}.{settings.bq_dataset}.vesta_identity`) AS id_rows,
            (SELECT COUNTIF(isFraud = 1) FROM `{settings.gcp_project_id}.{settings.bq_dataset}.vesta_transactions`) AS total_fraud_rows
        """
        row = list(bq.query(sql).result())[0]
        return {
            "live_bigquery": True,
            "project_id": settings.gcp_project_id,
            "dataset": settings.bq_dataset,
            "tx_rows": int(row["tx_rows"]),
            "id_rows": int(row["id_rows"]),
            "total_fraud_rows": int(row["total_fraud_rows"]),
            "query_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    except Exception as exc:
        return {"live_bigquery": False, "error": str(exc)}


@app.post("/scenarios/replay-race")
def run_concurrent_replay_race(req: ReplayRaceReq) -> dict[str, Any]:
    """Fire N simultaneous execution attempts with the same capability jti against Firestore."""
    _, _, gw = _init_services()
    t0 = time.perf_counter()

    def _attempt(_: int) -> dict[str, Any]:
        return gw.authorize_and_execute(
            capability_jwt=req.capability_jwt,
            requested_tx_id=req.tx_id,
            requested_action=req.action,
            requested_amount_usd=req.amount_usd,
            dry_run=True,
        )

    with ThreadPoolExecutor(max_workers=req.threads) as pool:
        outcomes = list(pool.map(_attempt, range(req.threads)))

    allowed = sum(1 for o in outcomes if o["allowed"])
    single_use_blocked = sum(1 for o in outcomes if (not o["allowed"]) and o["primary_reason"] == "single_use")
    other_blocked = req.threads - allowed - single_use_blocked
    return {
        "threads": req.threads,
        "preset": gw.preset,
        "allowed_count": allowed,
        "single_use_blocked": single_use_blocked,
        "other_blocked": other_blocked,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        "outcomes": [
            {"allowed": o["allowed"], "reason": o["primary_reason"], "exec_ms": o["exec_ms"]}
            for o in outcomes
        ],
    }
