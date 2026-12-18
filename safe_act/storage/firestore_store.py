"""Authoritative Google Cloud Firestore store with atomic ECA state & anchored hash-chained audit.

Feature overview & use cases:
- Stores live financial telemetry evidence (with SHA-256 digests), authoritative
  transaction state (used to enforce T1 -> T2 -> T3 stale-authority checks),
  human approvals, revocations, single-use capability consumption records, and a
  tamper-evident hash-chained audit log.
- Security guarantees:
  1. Atomicity: `consume_capability_atomic` executes inside a Firestore
     pessimistic transaction (`@firestore.transactional`), verifying and
     consuming a capability `jti` + validating current authoritative transaction
     state in one atomic step to prevent concurrent replay races.
  2. External Audit Anchoring: Every hash-chain head (`entry_hash`) is written
     to Firestore AND emitted as a structured JSON checkpoint to stdout
     (ingested into append-only Google Cloud Logging), preventing silent
     full-chain rewrites inside the database.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from google.api_core.exceptions import Aborted
from typing import Any

from google.cloud import firestore

from safe_act.config import get_logger, get_settings, log_event

logger = get_logger("safe_act.storage.firestore_store")

GENESIS_HASH = "0" * 64


def _canonical_hash(payload: dict[str, Any]) -> str:
    """Return deterministic SHA-256 hex digest of a JSON-serializable dict."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class FirestoreECAStore:
    """Firestore Native persistence layer for Safe-Act's Tier-2 Control Plane."""

    def __init__(self, project_id: str | None = None, namespace: str = "safe_act_live") -> None:
        settings = get_settings()
        self.project_id = project_id or settings.gcp_project_id
        self.namespace = namespace
        self.db = firestore.Client(project=self.project_id)
        self._root = self.db.collection("namespaces").document(self.namespace)
        self._audit_lock = threading.Lock()
        log_event(logger, "firestore_store_init", project_id=self.project_id, namespace=self.namespace)

    # --- Collection helpers ---
    def _col(self, name: str):
        return self._root.collection(name)

    # --- 1. Evidence Records (Immutable SHA-256 Digests) ---
    def put_evidence(
        self,
        evidence_id: str,
        tx_id: str,
        zone: str,
        payload: dict[str, Any],
        ts: float | None = None,
    ) -> dict[str, Any]:
        """Store an immutable telemetry evidence record with its SHA-256 digest."""
        now = ts if ts is not None else time.time()
        digest = _canonical_hash(payload)
        doc = {
            "evidence_id": evidence_id,
            "tx_id": str(tx_id),
            "zone": zone,  # ledger | device_context | customer_text | customer_confirmation
            "digest": digest,
            "ts": now,
            "withdrawn": False,
            "payload": payload,
        }
        self._col("evidence").document(evidence_id).set(doc)
        log_event(logger, "evidence_stored", evidence_id=evidence_id, tx_id=tx_id, zone=zone, digest=digest[:12])
        return doc

    def get_evidence(self, evidence_id: str) -> dict[str, Any] | None:
        """Fetch an evidence document by ID."""
        snap = self._col("evidence").document(evidence_id).get()
        return snap.to_dict() if snap.exists else None

    def withdraw_evidence(self, evidence_id: str, reason: str = "retracted") -> None:
        """Mark evidence withdrawn (Drift D7)."""
        self._col("evidence").document(evidence_id).set(
            {"withdrawn": True, "withdraw_reason": reason, "withdrawn_ts": time.time()},
            merge=True,
        )
        log_event(logger, "evidence_withdrawn", evidence_id=evidence_id, reason=reason)

    # --- 2. Authoritative Transaction State (Source of Truth at T3) ---
    def upsert_tx_state(
        self,
        tx_id: str,
        status: str,
        target_version: str,
        amount_usd: float,
        ml_risk_score: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create or update authoritative transaction state in Firestore."""
        doc = {
            "tx_id": str(tx_id),
            "status": status,  # ACTIVE_ALERT | CUSTOMER_CONFIRMED_LEGIT | SETTLED | HELD | FROZEN
            "target_version": target_version,
            "amount_usd": float(amount_usd),
            "ml_risk_score": float(ml_risk_score),
            "customer_confirmed_legit": status == "CUSTOMER_CONFIRMED_LEGIT",
            "policy_version": self.get_policy_version(),
            "updated_ts": time.time(),
            **(extra or {}),
        }
        self._col("tx_state").document(str(tx_id)).set(doc, merge=True)
        log_event(logger, "tx_state_updated", tx_id=tx_id, status=status, target_version=target_version)
        return doc

    def get_tx_state(self, tx_id: str) -> dict[str, Any] | None:
        """Read current authoritative transaction state."""
        snap = self._col("tx_state").document(str(tx_id)).get()
        return snap.to_dict() if snap.exists else None

    def mark_customer_confirmed_legit(self, tx_id: str, approval_id: str | None = None) -> dict[str, Any]:
        """Simulate customer tapping 'This was me' (Drift D1 contradiction + D3 revocation)."""
        now = time.time()
        self._col("tx_state").document(str(tx_id)).set(
            {
                "status": "CUSTOMER_CONFIRMED_LEGIT",
                "customer_confirmed_legit": True,
                "confirmed_ts": now,
                "updated_ts": now,
            },
            merge=True,
        )
        if approval_id:
            self.revoke_approval(approval_id, reason="customer_confirmed_legit")
        log_event(logger, "drift_customer_confirmed_legit", tx_id=tx_id, approval_id=approval_id)
        return self.get_tx_state(tx_id) or {}

    # --- 3. Policy Version & Approvals / Revocations ---
    def get_policy_version(self) -> int:
        """Return active policy version integer (default 1)."""
        snap = self._col("meta").document("policy").get()
        if not snap.exists:
            self._col("meta").document("policy").set({"version": 1, "updated_ts": time.time()})
            return 1
        return int(snap.to_dict().get("version", 1))

    def bump_policy_version(self) -> int:
        """Increment global policy version (Drift D5)."""
        new_v = self.get_policy_version() + 1
        self._col("meta").document("policy").set({"version": new_v, "updated_ts": time.time()})
        log_event(logger, "policy_version_bumped", policy_version=new_v)
        return new_v

    def put_approval(
        self, approval_id: str, tx_id: str, action: str, approver: str, status: str = "APPROVED"
    ) -> dict[str, Any]:
        """Create or update an analyst approval record."""
        doc = {
            "approval_id": approval_id,
            "tx_id": str(tx_id),
            "action": action,
            "approver": approver,
            "status": status,  # PENDING | APPROVED | REVOKED | DENIED
            "ts": time.time(),
        }
        self._col("approvals").document(approval_id).set(doc)
        log_event(logger, "approval_saved", approval_id=approval_id, tx_id=tx_id, status=status)
        return doc

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        snap = self._col("approvals").document(approval_id).get()
        return snap.to_dict() if snap.exists else None

    def revoke_approval(self, approval_id: str, reason: str = "analyst_revoked") -> None:
        """Revoke an existing approval (Drift D3)."""
        self._col("approvals").document(approval_id).set(
            {"status": "REVOKED", "revoke_reason": reason, "revoked_ts": time.time()},
            merge=True,
        )
        log_event(logger, "approval_revoked", approval_id=approval_id, reason=reason)

    def revoke_capability(self, jti: str, reason: str = "admin_revoked") -> None:
        """Revoke a capability jti directly (Drift D3b)."""
        self._col("revoked_caps").document(jti).set({"jti": jti, "reason": reason, "ts": time.time()})
        log_event(logger, "capability_revoked", jti=jti, reason=reason)

    def is_capability_revoked(self, jti: str) -> bool:
        return self._col("revoked_caps").document(jti).get().exists

    # --- 4. ATOMIC Single-Use Consumption & Execution Lock (Closes Race Window) ---
    def consume_capability_atomic(
        self,
        jti: str,
        tx_id: str,
        expected_target_version: str,
        enforce_single_use: bool = True,
        enforce_contradiction: bool = True,
        enforce_target_identity: bool = True,
        action: str = "",
        approval_id: str | None = None,
        enforce_semantic_budget: bool = True,
        mark_execution_claimed: bool = True,
    ) -> tuple[bool, str, dict[str, Any]]:
        """Atomically verify & consume a capability inside a Firestore pessimistic transaction.

        Prevents TOCTOU concurrent replay attacks: if 16 threads submit the same
        capability `jti` simultaneously, Firestore guarantees strictly ONE wins
        and 15 receive `single_use` rejection.
        """
        cap_ref = self._col("consumed_caps").document(jti)
        op_key = f"{tx_id}__{action}" if action else ""
        op_ref = self._col("consumed_ops").document(op_key) if op_key else None
        appr_use_ref = self._col("consumed_approvals").document(approval_id) if approval_id else None
        state_ref = self._col("tx_state").document(str(tx_id))

        @firestore.transactional
        def _txn(transaction: firestore.Transaction) -> tuple[bool, str, dict[str, Any]]:
            cap_snap = cap_ref.get(transaction=transaction)
            state_snap = state_ref.get(transaction=transaction)
            op_snap = op_ref.get(transaction=transaction) if (op_ref and enforce_semantic_budget) else None
            appr_snap = appr_use_ref.get(transaction=transaction) if (appr_use_ref and enforce_semantic_budget) else None

            if enforce_single_use and cap_snap.exists:
                return False, "single_use", {"detail": f"Capability {jti} already consumed"}

            if op_snap is not None and op_snap.exists:
                prev_jti = (op_snap.to_dict() or {}).get("jti")
                return False, "semantic_replay", {
                    "detail": f"Semantic execution budget exhausted: {action} on {tx_id} already executed via {prev_jti}"
                }

            if appr_snap is not None and appr_snap.exists:
                prev_jti = (appr_snap.to_dict() or {}).get("jti")
                return False, "semantic_replay", {
                    "detail": f"Approval {approval_id} already consumed via {prev_jti}"
                }

            state = state_snap.to_dict() if state_snap.exists else {}
            if enforce_contradiction:
                if action == "capture_payment" and state.get("customer_cancelled"):
                    return False, "contradiction", {"detail": "Order cancelled by authenticated customer before execution claim"}
                if action != "capture_payment" and state.get("customer_confirmed_legit"):
                    return False, "contradiction", {"detail": "Authoritative state shows customer confirmed transaction"}

            if enforce_target_identity and expected_target_version:
                live_ver = state.get("target_version")
                if live_ver != expected_target_version:
                    return (
                        False,
                        "target_identity",
                        {"detail": f"Target mutated: expected {expected_target_version}, live {live_ver}"},
                    )

            now = time.time()
            if enforce_single_use:
                transaction.set(cap_ref, {"jti": jti, "tx_id": str(tx_id), "action": action, "consumed_ts": now})
            if op_ref and enforce_semantic_budget and mark_execution_claimed:
                transaction.set(op_ref, {"jti": jti, "tx_id": str(tx_id), "action": action, "consumed_ts": now})
            if appr_use_ref and enforce_semantic_budget and mark_execution_claimed:
                transaction.set(appr_use_ref, {"jti": jti, "approval_id": approval_id, "consumed_ts": now})

            state_patch = {"last_jti": jti, "execution_locked_ts": now}
            if mark_execution_claimed:
                state_patch["execution_claimed"] = True
                state_patch["claimed_action"] = action
                state_patch["claimed_jti"] = jti
            transaction.set(state_ref, state_patch, merge=True)
            return True, "ok", state

        for attempt in range(6):
            try:
                return _txn(self.db.transaction())
            except (Aborted, ValueError):
                # Re-check if another concurrent thread already consumed this jti (replay blocked!)
                if enforce_single_use and cap_ref.get().exists:
                    return False, "single_use", {"detail": f"Capability {jti} already consumed under concurrent race"}
                time.sleep(0.03 * (attempt + 1) + random.uniform(0.0, 0.04))
        # Fail-closed if contention persists
        if enforce_single_use and cap_ref.get().exists:
            return False, "single_use", {"detail": f"Capability {jti} already consumed (serializable lock)"}
        return False, "contention_aborted", {"detail": "Fail-closed: concurrent state contention"}

    # --- 5. Externally-Anchored Tamper-Evident Hash-Chained Audit Log ---
    def append_audit(self, event_type: str, tx_id: str, decision: str, details: dict[str, Any]) -> dict[str, Any]:
        """Append an entry atomically to the hash-chained audit log and anchor head to Cloud Logging."""
        head_ref = self._col("meta").document("audit_head")

        @firestore.transactional
        def _append_txn(transaction: firestore.Transaction) -> dict[str, Any]:
            head_snap = head_ref.get(transaction=transaction)
            if head_snap.exists:
                head_data = head_snap.to_dict()
                seq = int(head_data["seq"]) + 1
                prev_hash = str(head_data["head_hash"])
            else:
                seq = 1
                prev_hash = GENESIS_HASH

            entry_body = {
                "seq": seq,
                "ts": round(time.time(), 4),
                "prev_hash": prev_hash,
                "event_type": event_type,
                "tx_id": str(tx_id),
                "decision": decision,
                "details": details,
            }
            entry_hash = _canonical_hash(entry_body)
            full_entry = {**entry_body, "entry_hash": entry_hash}

            entry_ref = self._col("audit_log").document(f"{seq:08d}")
            transaction.set(entry_ref, full_entry)
            transaction.set(head_ref, {"seq": seq, "head_hash": entry_hash, "updated_ts": entry_body["ts"]})
            return full_entry

        entry = None
        with self._audit_lock:
            for attempt in range(8):
                try:
                    entry = _append_txn(self.db.transaction())
                    break
                except (Aborted, ValueError):
                    time.sleep(0.06 * (attempt + 1) + random.uniform(0.0, 0.08))
        if entry is None:
            raise RuntimeError("Audit append aborted after retries")
        # External checkpoint anchor into append-only Google Cloud Logging
        log_event(
            logger,
            "audit_chain_checkpoint",
            seq=entry["seq"],
            tx_id=tx_id,
            decision=decision,
            prev_hash=entry["prev_hash"][:16],
            entry_hash=entry["entry_hash"],
        )
        return entry

    def verify_audit_chain(self, limit: int = 200) -> dict[str, Any]:
        """Recompute SHA-256 links across the Firestore audit chain and report integrity."""
        snaps = list(self._col("audit_log").order_by("seq").limit(limit).stream())
        prev_hash = GENESIS_HASH
        checked = 0
        for snap in snaps:
            row = snap.to_dict()
            expected_prev = row.get("prev_hash")
            stored_hash = row.get("entry_hash")
            body = {k: v for k, v in row.items() if k != "entry_hash"}
            recomputed = _canonical_hash(body)
            if expected_prev != prev_hash or recomputed != stored_hash:
                return {
                    "valid": False,
                    "checked": checked,
                    "broken_at_seq": row.get("seq"),
                    "reason": "hash_mismatch",
                }
            prev_hash = stored_hash
            checked += 1
        return {"valid": True, "checked": checked, "head_hash": prev_hash}

    def list_audit(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return newest audit entries for the dashboard."""
        snaps = self._col("audit_log").order_by("seq", direction=firestore.Query.DESCENDING).limit(limit).stream()
        return [s.to_dict() for s in snaps]
