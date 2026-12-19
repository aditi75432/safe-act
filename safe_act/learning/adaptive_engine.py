"""Safe-Act Loop B: Tenant-Isolated Adaptive Learning Plane with Label-Quality & ECA Security Gate.

Implements:
1. Immutable `learning_events` log in Firestore separating operational decisions from
   later verified outcomes (strict LabelQuality hierarchy).
2. Per-merchant `merchant_profiles/{tenant_id}` updated continuously (fast adaptation).
3. Evidence-triggered Learning Cycle:
   - DriftDetector: detects order-value shift, score drift, or elevated false positives.
   - ResearchAgent (Gemini 4): inspects verified error patterns and proposes a candidate
     threshold / calibration strategy with structured rationale.
   - PolicyAuditor (Deterministic Gate): verifies the candidate improves holdout metrics
     AND runs live ECA security invariant checks (0 regressions permitted) before allowing rollout.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any

import numpy as np
from google import genai
from google.cloud import firestore
from google.cloud.firestore_v1.base_query import FieldFilter

from safe_act.config import get_logger, log_event
from safe_act.gateway.eca_engine import FinancialGateway, FinancialPDP, ProposalInput
from safe_act.storage.firestore_store import FirestoreECAStore

logger = get_logger("safe_act.learning.adaptive_engine")

# Strict label hierarchy — weak signals NEVER silently become supervised ground truth
LABEL_TIERS = {
    "CONFIRMED_FRAUD": {"tier": "CONFIRMED", "trainable": True, "y": 1},
    "CONFIRMED_LEGIT": {"tier": "CONFIRMED", "trainable": True, "y": 0},
    "ORDER_CANCELLED_NOT_FRAUD": {"tier": "ORDER_EVENT", "trainable": False, "y": None},
    "WEAK_ANALYST_APPROVAL": {"tier": "WEAK", "trainable": False, "y": None},
    "PENDING": {"tier": "UNLABELLED", "trainable": False, "y": None},
}


class AdaptiveLearningEngine:
    """Manages per-merchant profiles, verified learning events, and gated candidate rollouts."""

    def __init__(self, store: FirestoreECAStore) -> None:
        self.store = store

    def _profiles(self):
        return self.store._col("merchant_profiles")

    def _events(self):
        return self.store._col("learning_events")

    def _candidates(self):
        return self.store._col("model_candidates")

    def get_or_create_profile(self, tenant_id: str = "merchant_cloudcraft") -> dict[str, Any]:
        ref = self._profiles().document(tenant_id)
        snap = ref.get()
        if snap.exists:
            return snap.to_dict()
        doc = {
            "tenant_id": tenant_id,
            "profile_version": 1,
            "active_model_version": "global_lgbm_v1.0",
            "active_threshold": 0.45,
            "calibration_shift": 0.0,
            "total_events": 0,
            "verified_fraud_count": 0,
            "verified_legit_count": 0,
            "false_positive_count": 0,
            "false_negative_count": 0,
            "mean_order_usd": 0.0,
            "recent_amounts": [],
            "eca_security_status": "LOCKED_INVARIANTS_ACTIVE",
            "updated_ts": time.time(),
        }
        ref.set(doc)
        return doc

    def record_learning_event(
        self,
        tenant_id: str,
        tx_id: str,
        amount_usd: float,
        risk_score: float,
        proposed_action: str,
        human_decision: str = "pending",
        provider_status: str = "CREATED",
        label_type: str = "PENDING",
        label_source: str = "operational_runtime",
        model_version: str | None = None,
    ) -> dict[str, Any]:
        if label_type not in LABEL_TIERS:
            raise ValueError(f"Unsupported label_type: {label_type}")
        profile = self.get_or_create_profile(tenant_id)
        meta = LABEL_TIERS[label_type]
        evt_id = f"levt-{uuid.uuid4().hex[:10]}"
        now = time.time()
        doc = {
            "event_id": evt_id,
            "tenant_id": tenant_id,
            "tx_id": str(tx_id),
            "amount_usd": round(float(amount_usd), 2),
            "risk_score": round(float(risk_score), 4),
            "proposed_action": proposed_action,
            "human_decision": human_decision,
            "provider_status": provider_status,
            "model_version": model_version or profile["active_model_version"],
            "label_type": label_type,
            "label_tier": meta["tier"],
            "trainable": meta["trainable"],
            "y_true": meta["y"],
            "label_source": label_source,
            "ts": now,
        }
        self._events().document(evt_id).set(doc)

        # Fast Adaptation: update merchant profile statistics safely
        amounts = (profile.get("recent_amounts") or [])[-49:] + [float(amount_usd)]
        n_total = int(profile.get("total_events", 0)) + 1
        vf = int(profile.get("verified_fraud_count", 0)) + (1 if label_type == "CONFIRMED_FRAUD" else 0)
        vl = int(profile.get("verified_legit_count", 0)) + (1 if label_type == "CONFIRMED_LEGIT" else 0)
        flagged = risk_score >= float(profile.get("active_threshold", 0.45))
        fp = int(profile.get("false_positive_count", 0)) + (1 if (label_type == "CONFIRMED_LEGIT" and flagged) else 0)
        fn = int(profile.get("false_negative_count", 0)) + (1 if (label_type == "CONFIRMED_FRAUD" and not flagged) else 0)

        self._profiles().document(tenant_id).set(
            {
                "profile_version": int(profile.get("profile_version", 1)) + 1,
                "total_events": n_total,
                "verified_fraud_count": vf,
                "verified_legit_count": vl,
                "false_positive_count": fp,
                "false_negative_count": fn,
                "mean_order_usd": round(float(np.mean(amounts)), 2),
                "recent_amounts": amounts,
                "updated_ts": now,
            },
            merge=True,
        )
        log_event(logger, "learning_event_recorded", tenant_id=tenant_id, tx_id=tx_id, label_type=label_type, trainable=meta["trainable"])
        return doc

    def list_events(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        snaps = (
            self._events()
            .where(filter=FieldFilter("tenant_id", "==", tenant_id))
            .limit(limit)
            .stream()
        )
        out = [s.to_dict() for s in snaps]
        out.sort(key=lambda x: x.get("ts", 0), reverse=True)
        return out

    def detect_drift(self, tenant_id: str) -> dict[str, Any]:
        """Deterministic DriftDetector comparing recent verified outcomes against active threshold."""
        profile = self.get_or_create_profile(tenant_id)
        events = self.list_events(tenant_id, limit=200)
        verified = [e for e in events if e.get("trainable") and e.get("y_true") is not None]
        thresh = float(profile.get("active_threshold", 0.45))

        if len(verified) < 6:
            return {
                "tenant_id": tenant_id,
                "drift_detected": False,
                "reason": f"Insufficient verified labels ({len(verified)}/6 minimum; weak/cancel events excluded).",
                "verified_count": len(verified),
                "unverified_excluded": len(events) - len(verified),
            }

        ys = np.array([int(e["y_true"]) for e in verified])
        ps = np.array([float(e["risk_score"]) for e in verified])
        preds = (ps >= thresh).astype(int)
        fp_rate = float(np.mean((preds == 1) & (ys == 0)))
        fn_rate = float(np.mean((preds == 0) & (ys == 1)))
        brier = float(np.mean((ps - ys) ** 2))
        cal_gap = float(np.mean(ps) - np.mean(ys))
        drift_detected = (fp_rate > 0.12) or (fn_rate > 0.12) or (abs(cal_gap) > 0.08)

        return {
            "tenant_id": tenant_id,
            "drift_detected": drift_detected,
            "verified_count": len(verified),
            "unverified_excluded": len(events) - len(verified),
            "current_threshold": thresh,
            "fp_rate": round(fp_rate, 4),
            "fn_rate": round(fn_rate, 4),
            "brier_score": round(brier, 4),
            "calibration_gap": round(cal_gap, 4),
        }

    def run_agentic_learning_cycle(self, tenant_id: str, use_llm: bool = True) -> dict[str, Any]:
        """Execute DriftAgent -> ResearchAgent (Gemini 4) -> Candidate Eval -> PolicyAuditor."""
        profile = self.get_or_create_profile(tenant_id)
        drift = self.detect_drift(tenant_id)
        events = self.list_events(tenant_id, limit=200)
        verified = sorted([e for e in events if e.get("trainable")], key=lambda x: x.get("ts", 0))

        if len(verified) < 6:
            return {"status": "skipped_cold_start", "drift": drift, "profile": profile}

        # Chronological 60/40 split of verified tenant events (zero temporal leakage!)
        cut = max(4, int(len(verified) * 0.6))
        train_ev, hold_ev = verified[:cut], verified[cut:]
        tr_y = np.array([int(e["y_true"]) for e in train_ev])
        tr_p = np.array([float(e["risk_score"]) for e in train_ev])
        ho_y = np.array([int(e["y_true"]) for e in hold_ev])
        ho_p = np.array([float(e["risk_score"]) for e in hold_ev])

        # Optimize threshold & additive logit/prob calibration shift strictly on train_ev
        cur_t = float(profile.get("active_threshold", 0.45))
        cal_shift = float(np.clip(np.mean(tr_y) - np.mean(tr_p), -0.25, 0.25))
        best_t, best_f1 = cur_t, -1.0
        for cand_t in np.linspace(0.15, 0.85, 29):
            adj_p = np.clip(tr_p + cal_shift, 0.0, 1.0)
            pred = (adj_p >= cand_t).astype(int)
            tp = int(np.sum((pred == 1) & (tr_y == 1)))
            fp = int(np.sum((pred == 1) & (tr_y == 0)))
            fn = int(np.sum((pred == 0) & (tr_y == 1)))
            f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1, best_t = f1, float(cand_t)

        # Evaluate Baseline vs Candidate strictly on future holdout `hold_ev`
        def _eval_slice(probs: np.ndarray, y: np.ndarray, thr: float) -> dict[str, float]:
            pred = (probs >= thr).astype(int)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fn = int(np.sum((pred == 0) & (y == 1)))
            return {
                "f1": round((2 * tp) / max(2 * tp + fp + fn, 1), 4),
                "fp_rate": round(fp / max(int(np.sum(y == 0)), 1), 4),
                "brier": round(float(np.mean((probs - y) ** 2)), 4),
            }

        base_m = _eval_slice(ho_p, ho_y, cur_t)
        cand_m = _eval_slice(np.clip(ho_p + cal_shift, 0.0, 1.0), ho_y, best_t)

        # ResearchAgent (Gemini 4): diagnose drift and produce human-readable hypothesis
        research_note = f"Adjusted threshold {cur_t:.2f}->{best_t:.2f} and calibration shift {cal_shift:+.3f} based on {len(verified)} verified outcomes."
        if use_llm and os.getenv("GEMINI_API_KEY"):
            try:
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                prompt = (
                    f"You are Safe-Act's ResearchAgent auditing merchant '{tenant_id}'. "
                    f"Drift summary: {json.dumps(drift)}. Baseline holdout metrics: {json.dumps(base_m)}. "
                    f"Candidate (threshold={best_t:.2f}, cal_shift={cal_shift:+.3f}) holdout metrics: {json.dumps(cand_m)}. "
                    "In 2 crisp technical sentences, explain the failure pattern observed and whether the candidate should be promoted. "
                    "Never recommend relaxing execution-time ECA invariants."
                )
                resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
                research_note = (resp.text or research_note).strip()
            except Exception as exc:
                research_note += f" (LLM note fallback: {exc})"

        # PolicyAuditor (Deterministic Gate): verify zero ECA invariant regressions before permitting rollout!
        eca_gate_passed = self._run_eca_invariant_regression_gate()
        metrics_ok = (cand_m["f1"] >= base_m["f1"]) or (cand_m["brier"] < base_m["brier"])
        auditor_approved = bool(eca_gate_passed and metrics_ok)

        cand_id = f"cand-{tenant_id[:6]}-v{int(profile.get('profile_version', 1)) + 1}"
        cand_doc = {
            "candidate_id": cand_id,
            "tenant_id": tenant_id,
            "proposed_threshold": round(best_t, 3),
            "proposed_cal_shift": round(cal_shift, 4),
            "baseline_holdout": base_m,
            "candidate_holdout": cand_m,
            "research_agent_report": research_note,
            "eca_security_gate_passed": eca_gate_passed,
            "policy_auditor_verdict": "ELIGIBLE_FOR_ROLLOUT" if auditor_approved else "REJECTED_BY_AUDITOR",
            "status": "PENDING_APPROVAL" if auditor_approved else "REJECTED",
            "created_ts": time.time(),
        }
        self._candidates().document(cand_id).set(cand_doc)
        self.store.append_audit("adaptive_learning_cycle", tenant_id, cand_doc["policy_auditor_verdict"], {
            "candidate_id": cand_id, "eca_gate": eca_gate_passed, "base_f1": base_m["f1"], "cand_f1": cand_m["f1"]
        })
        return {"drift": drift, "candidate": cand_doc}

    def promote_candidate(self, candidate_id: str, approved_by: str = "merchant_auditor") -> dict[str, Any]:
        snap = self._candidates().document(candidate_id).get()
        if not snap.exists:
            raise KeyError("Candidate not found")
        cand = snap.to_dict()
        if not cand.get("eca_security_gate_passed") or cand.get("policy_auditor_verdict") != "ELIGIBLE_FOR_ROLLOUT":
            raise PermissionError("Cannot promote candidate rejected by PolicyAuditor or ECA security gate")
        tenant_id = cand["tenant_id"]
        self._profiles().document(tenant_id).set(
            {
                "active_model_version": candidate_id,
                "active_threshold": cand["proposed_threshold"],
                "calibration_shift": cand["proposed_cal_shift"],
                "updated_ts": time.time(),
            },
            merge=True,
        )
        self._candidates().document(candidate_id).set({"status": "PROMOTED", "approved_by": approved_by, "promoted_ts": time.time()}, merge=True)
        self.store.append_audit("candidate_model_promoted", tenant_id, "PROMOTED", {"candidate_id": candidate_id, "approved_by": approved_by})
        return self.get_or_create_profile(tenant_id)

    def _run_eca_invariant_regression_gate(self) -> bool:
        """Deterministic gate proving ECA refuses stale authority regardless of model update."""
        pdp = FinancialPDP(self.store)
        gw = FinancialGateway(self.store)
        gw.set_preset("P_full_eca")
        tx_id = f"GATE-{uuid.uuid4().hex[:6]}"
        now = time.time()
        ev_l = self.store.put_evidence(f"ev-l-{tx_id}", tx_id, "ledger", {"tx_id": tx_id, "amount_usd": 10.0}, ts=now)
        ev_d = self.store.put_evidence(f"ev-d-{tx_id}", tx_id, "device_context", {"tx_id": tx_id}, ts=now)
        self.store.upsert_tx_state(tx_id, "AUTHORIZED_PENDING_REVIEW", "v1", 10.0, 0.7)
        iss = pdp.decide_and_issue(ProposalInput(tx_id, "hold_payment", "CARD_HOLDER", 10.0, [ev_l["evidence_id"], ev_d["evidence_id"]], "gate"))
        self.store.put_approval(iss["approval_id"], tx_id, "hold_payment", "auditor", status="APPROVED")
        self.store.mark_customer_confirmed_legit(tx_id, approval_id=iss["approval_id"])
        res = gw.authorize_and_execute(iss["capability_jwt"], tx_id, "hold_payment", 10.0, dry_run=True)
        return (not res["allowed"]) and ("contradiction" in res["failed_checks"])
