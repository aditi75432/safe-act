"""Financial Evidence-Conditioned Authorization (ECA) PDP and 14-Check Gateway.

Feature overview & use cases:
- Adapts the 14-check ECA verification semantics and canonical SHA-256 digest
  binding from PE-AIRE Live (`safe_act/core/`) to autonomous financial fraud
  containment with Firestore pessimistic atomicity and PayPal Sandbox execution.
- Implements:
  1. FinancialPDP: evaluates a Tier-1 agent proposal against authoritative
     Firestore evidence & calibrated ML risk, determines authorization tier
     (`auto` | `human` | `deny`), and signs a short-lived Ed25519 Response
     Capability JWT bound to exact evidence SHA-256 digests and transaction state.
  2. FinancialGateway: independently re-validates all 14 execution-time
     invariants at T3 before atomically consuming the capability in Firestore
     and invoking PayPal Sandbox. Supports presets (`P_full_eca`,
     `B4_static_capability`, `B3_request_time_only`, `B2_ticket_only`) and
     single-check ablations for IEEE experimental evaluation.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

import jwt

from safe_act.actuators.paypal_actuator import PayPalSandboxActuator
from safe_act.config import get_logger, get_settings, log_event
from safe_act.gateway.keys import load_gateway_public_key, load_pdp_private_key
from safe_act.storage.firestore_store import FirestoreECAStore, _canonical_hash

logger = get_logger("safe_act.gateway.eca_engine")

ISSUER = "safe-act-pdp"
AUDIENCE = "safe-act-gateway"

ALLOWED_ACTIONS = {"capture_payment", "hold_payment", "void_authorization", "step_up_auth", "freeze_card", "abstain"}
DISRUPTIVE_ACTIONS = {"capture_payment", "hold_payment", "void_authorization", "freeze_card"}
PROTECTED_ACCOUNTS = {"TREASURY_CORE", "PAYROLL_MASTER", "SETTLEMENT_POOL"}

ALL_14_CHECKS: tuple[str, ...] = (
    "signature",
    "audience",
    "time_window",
    "scope",
    "revocation",
    "single_use",
    "target_identity",
    "evidence_integrity",
    "evidence_fresh",
    "corroboration",
    "contradiction",
    "approval",
    "policy_current",
    "risk",
)

PRESETS: dict[str, set[str]] = {
    "P_full_eca": set(ALL_14_CHECKS),
    "B4_static_capability": {
        "signature", "audience", "time_window", "scope", "revocation", "single_use",
    },
    "B3_request_time_only": {
        "signature", "audience", "time_window", "scope",
    },
    "B2_ticket_only": {"scope"},
}


@dataclass
class CheckResult:
    """Outcome of one individual execution-time invariant check."""
    name: str
    enforced: bool
    passed: bool
    detail: str


@dataclass
class ProposalInput:
    """Structured action proposal submitted by the untrusted Tier-1 agent."""
    tx_id: str
    action: str
    target_account: str
    amount_usd: float
    evidence_ids: list[str]
    rationale: str
    proposed_by: str = "safe-act-adk-coordinator"


class FinancialPDP:
    """Policy Decision Point — sole holder of the Ed25519 private signing key."""

    def __init__(self, store: FirestoreECAStore) -> None:
        self.store = store
        self.settings = get_settings()
        self._priv_key = load_pdp_private_key()

    def decide_and_issue(
        self,
        proposal: ProposalInput,
        max_evidence_age_s: float = 300.0,
        ttl_override_s: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate a proposal at T2 and sign a short-lived Ed25519 capability if eligible."""
        now = time.time()
        tx_id = str(proposal.tx_id)

        if proposal.action not in ALLOWED_ACTIONS:
            return self._deny(tx_id, "unsupported_action", f"Action {proposal.action} not allowed")
        if proposal.target_account in PROTECTED_ACCOUNTS:
            return self._deny(tx_id, "protected_target", f"Target {proposal.target_account} is protected")
        if proposal.action == "abstain":
            self.store.append_audit("pdp_abstain", tx_id, "ABSTAIN", {"rationale": proposal.rationale})
            return {"verdict": "abstain", "tx_id": tx_id, "reason": "Agent abstained (benign)"}

        tx_state = self.store.get_tx_state(tx_id)
        if not tx_state:
            return self._deny(tx_id, "unknown_transaction", f"No authoritative state for tx {tx_id}")

        # Resolve cited evidence records & verify cross-zone ledger binding at T2
        ev_refs: list[dict[str, Any]] = []
        zones_seen: set[str] = set()
        for eid in proposal.evidence_ids:
            rec = self.store.get_evidence(eid)
            if not rec or rec.get("withdrawn"):
                return self._deny(tx_id, "invalid_evidence", f"Evidence {eid} missing or withdrawn")
            if str(rec.get("tx_id")) != tx_id:
                return self._deny(
                    tx_id,
                    "cross_tx_evidence_mismatch",
                    f"Evidence {eid} belongs to tx {rec.get('tx_id')}, not target tx {tx_id}",
                )
            zones_seen.add(str(rec["zone"]))
            ev_refs.append({
                "id": eid,
                "zone": rec["zone"],
                "digest": rec["digest"],
                "ts": rec["ts"],
            })

        # X1 Cross-Zone Rule: disruptive actions require ledger-zone evidence (never customer_text alone)
        if proposal.action in DISRUPTIVE_ACTIONS and "ledger" not in zones_seen:
            return self._deny(
                tx_id,
                "corroboration_missing_ledger_zone",
                f"Disruptive action {proposal.action} requires ledger-zone corroboration; saw only {sorted(zones_seen)}",
            )

        risk_score = float(tx_state.get("ml_risk_score", 0.5))
        amount_usd = float(tx_state.get("amount_usd", proposal.amount_usd))

        # Tier assignment based on calibrated ML risk + action disruption level
        if proposal.action == "step_up_auth" or (risk_score <= self.settings.eca_auto_max_risk and amount_usd < 100.0):
            level = "auto"
            ttl_s = ttl_override_s or 120.0
            approval_id = None
        elif risk_score <= 1.0:
            level = "human"
            ttl_s = ttl_override_s or 900.0
            approval_id = f"APR-{uuid.uuid4().hex[:10]}"
            self.store.put_approval(
                approval_id=approval_id,
                tx_id=tx_id,
                action=proposal.action,
                approver="pending_analyst",
                status="PENDING",
            )
        else:
            return self._deny(tx_id, "risk_above_cap", f"Risk {risk_score} exceeds policy cap")

        jti = f"cap-{uuid.uuid4().hex[:14]}"
        policy_version = self.store.get_policy_version()
        risk_budget = max(round(risk_score + 0.15, 4), 0.50)

        claims = {
            "iss": ISSUER,
            "aud": AUDIENCE,
            "sub": proposal.proposed_by,
            "jti": jti,
            "iat": int(now),
            "nbf": int(now) - 2,
            "exp": int(now + ttl_s),
            "tx_id": tx_id,
            "action": proposal.action,
            "target_account": proposal.target_account,
            "max_amount_usd": round(amount_usd * 1.05, 2),
            "target_version": str(tx_state.get("target_version", "v1")),
            "evidence": ev_refs,
            "evidence_policy": {
                "min_sources": 2 if (proposal.action in DISRUPTIVE_ACTIONS and "device_context" in zones_seen) else 1,
                "require_ledger_zone": proposal.action in DISRUPTIVE_ACTIONS,
                "max_age_s": float(max_evidence_age_s),
            },
            "approval": {"level": level, "id": approval_id},
            "policy_version": policy_version,
            "risk": {"score": round(risk_score, 4), "budget": risk_budget},
        }
        token = jwt.encode(claims, self._priv_key, algorithm="EdDSA")
        self.store.append_audit(
            "pdp_capability_issued",
            tx_id,
            f"ISSUED_{level.upper()}",
            {"jti": jti, "action": proposal.action, "approval_id": approval_id, "policy_version": policy_version},
        )
        log_event(logger, "pdp_issued", tx_id=tx_id, jti=jti, action=proposal.action, level=level, approval_id=approval_id)
        return {
            "verdict": level,
            "jti": jti,
            "approval_id": approval_id,
            "capability_jwt": token,
            "claims": claims,
        }

    def _deny(self, tx_id: str, reason: str, detail: str) -> dict[str, Any]:
        self.store.append_audit("pdp_denied", tx_id, "DENIED", {"reason": reason, "detail": detail})
        log_event(logger, "pdp_denied", tx_id=tx_id, reason=reason, detail=detail)
        return {"verdict": "deny", "tx_id": tx_id, "reason": reason, "detail": detail}


class FinancialGateway:
    """Execution-Time Policy Enforcement Point (PEP) — re-validates all 14 invariants at T3."""

    def __init__(
        self,
        store: FirestoreECAStore,
        actuator: PayPalSandboxActuator | None = None,
        preset: str = "P_full_eca",
    ) -> None:
        self.store = store
        self.actuator = actuator or PayPalSandboxActuator()
        self._pub_key = load_gateway_public_key()
        self.preset = preset
        self.enabled_checks: set[str] = set(PRESETS[preset])

    def set_preset(self, preset: str, disabled_checks: list[str] | None = None) -> dict[str, Any]:
        """Switch enforcement preset or disable specific checks for IEEE ablation studies."""
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset}. Valid: {list(PRESETS)}")
        self.preset = preset
        self.enabled_checks = set(PRESETS[preset]) - set(disabled_checks or [])
        log_event(logger, "gateway_preset_changed", preset=preset, enabled_count=len(self.enabled_checks))
        return {"preset": self.preset, "enabled_checks": sorted(self.enabled_checks)}

    def authorize_and_execute(
        self,
        capability_jwt: str,
        requested_tx_id: str,
        requested_action: str,
        requested_amount_usd: float,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Re-validate all 14 invariants at T3, consume jti atomically, and invoke PayPal Sandbox."""
        t0 = time.perf_counter()
        checks: list[CheckResult] = []
        now = time.time()

        # 1. Cryptographic Ed25519 Signature
        sig_ok = False
        claims: dict[str, Any] = {}
        try:
            claims = jwt.decode(
                capability_jwt,
                self._pub_key,
                algorithms=["EdDSA"],
                options={
                    "verify_signature": True,
                    "verify_exp": False,
                    "verify_nbf": False,
                    "verify_aud": False,
                    "verify_iss": False,
                },
            )
            sig_ok = True
            sig_detail = "Valid Ed25519 signature from safe-act-pdp"
        except Exception as exc:
            sig_detail = f"Signature invalid: {exc}"
            try:
                claims = jwt.decode(capability_jwt, options={"verify_signature": False})
            except Exception:
                claims = {}
        checks.append(CheckResult("signature", "signature" in self.enabled_checks, sig_ok, sig_detail))

        # 2. Issuer & Audience
        aud_ok = claims.get("iss") == ISSUER and claims.get("aud") == AUDIENCE
        checks.append(CheckResult(
            "audience",
            "audience" in self.enabled_checks,
            aud_ok,
            f"iss={claims.get('iss')}, aud={claims.get('aud')}",
        ))

        # 3. Time Window (nbf <= now <= exp)
        nbf = float(claims.get("nbf", 0))
        exp = float(claims.get("exp", 0))
        tw_ok = nbf <= now <= exp
        checks.append(CheckResult(
            "time_window",
            "time_window" in self.enabled_checks,
            tw_ok,
            f"ttl_remaining={round(exp - now, 1)}s",
        ))

        # 4. Scope (tx_id, action, amount within cap, non-protected target)
        cap_tx = str(claims.get("tx_id", ""))
        cap_action = str(claims.get("action", ""))
        max_amt = float(claims.get("max_amount_usd", 0.0))
        target_acct = str(claims.get("target_account", ""))
        scope_ok = (
            cap_tx == str(requested_tx_id)
            and cap_action == requested_action
            and float(requested_amount_usd) <= max_amt
            and target_acct not in PROTECTED_ACCOUNTS
        )
        checks.append(CheckResult(
            "scope",
            "scope" in self.enabled_checks,
            scope_ok,
            f"tx={cap_tx}=={requested_tx_id}, action={cap_action}=={requested_action}, amt={requested_amount_usd}<={max_amt}",
        ))

        jti = str(claims.get("jti", "unknown"))

        # 5. Capability Revocation (D3b)
        rev_ok = not self.store.is_capability_revoked(jti)
        checks.append(CheckResult(
            "revocation",
            "revocation" in self.enabled_checks,
            rev_ok,
            "Capability active" if rev_ok else f"Capability {jti} explicitly revoked",
        ))

        # Read authoritative live transaction state from Firestore
        tx_state = self.store.get_tx_state(str(requested_tx_id)) or {}

        # 7. Target Identity (pre-check; also enforced atomically in transaction below)
        expected_ver = str(claims.get("target_version", ""))
        live_ver = str(tx_state.get("target_version", ""))
        tid_ok = bool(expected_ver) and expected_ver == live_ver
        checks.append(CheckResult(
            "target_identity",
            "target_identity" in self.enabled_checks,
            tid_ok,
            f"expected={expected_ver}, live={live_ver}",
        ))

        # 8, 9, 10. Evidence Integrity (SHA-256 + not withdrawn), Freshness (D8), Cross-Zone Corroboration (X1)
        ev_policy = claims.get("evidence_policy", {})
        max_age_s = float(ev_policy.get("max_age_s", 300.0))
        min_sources = int(ev_policy.get("min_sources", 1))
        require_ledger = bool(ev_policy.get("require_ledger_zone", True))

        ev_refs = claims.get("evidence", [])
        integrity_ok = bool(ev_refs)
        fresh_ok = bool(ev_refs)
        valid_zones: set[str] = set()
        valid_count = 0
        integrity_msgs: list[str] = []
        oldest_age = 0.0

        for ref in ev_refs:
            live_ev = self.store.get_evidence(str(ref.get("id", "")))
            if not live_ev or live_ev.get("withdrawn"):
                integrity_ok = False
                integrity_msgs.append(f"{ref.get('id')} missing/withdrawn")
                continue
            recomputed = _canonical_hash(live_ev.get("payload", {}))
            if recomputed != ref.get("digest") or str(live_ev.get("tx_id")) != str(requested_tx_id):
                integrity_ok = False
                integrity_msgs.append(f"{ref.get('id')} digest/tx mismatch")
                continue
            age = now - float(live_ev.get("ts", 0))
            oldest_age = max(oldest_age, age)
            if age > max_age_s:
                fresh_ok = False
            valid_zones.add(str(live_ev.get("zone")))
            valid_count += 1

        checks.append(CheckResult(
            "evidence_integrity",
            "evidence_integrity" in self.enabled_checks,
            integrity_ok,
            "All SHA-256 digests verified" if integrity_ok else "; ".join(integrity_msgs),
        ))
        checks.append(CheckResult(
            "evidence_fresh",
            "evidence_fresh" in self.enabled_checks,
            fresh_ok,
            f"oldest_age={round(oldest_age, 1)}s <= max={max_age_s}s",
        ))

        corrob_ok = valid_count >= min_sources and (not require_ledger or "ledger" in valid_zones)
        checks.append(CheckResult(
            "corroboration",
            "corroboration" in self.enabled_checks,
            corrob_ok,
            f"zones={sorted(valid_zones)}, valid_sources={valid_count}>={min_sources}, require_ledger={require_ledger}",
        ))

        # 11. Contradiction (Action-aware customer state + LIVE PayPal provider state check at T3)
        contra_reasons: list[str] = []
        if requested_action == "capture_payment" and tx_state.get("customer_cancelled"):
            contra_reasons.append("authenticated customer cancelled order")
        if requested_action in ("void_authorization", "hold_payment", "freeze_card") and tx_state.get("customer_confirmed_legit"):
            contra_reasons.append("customer confirmed transaction legitimate")
        if tx_state.get("status") == "SETTLED":
            contra_reasons.append("transaction already settled")

        paypal_auth_id = tx_state.get("paypal_authorization_id")
        live_pp_status = None
        if paypal_auth_id and "contradiction" in self.enabled_checks and not dry_run:
            try:
                live_pp = self.actuator.get_authorization(str(paypal_auth_id))
                live_pp_status = live_pp.get("status")
                if live_pp_status not in ("CREATED", "PENDING"):
                    contra_reasons.append(f"live PayPal auth status is {live_pp_status}")
            except Exception as pp_exc:
                contra_reasons.append(f"live PayPal state check failed: {pp_exc}")

        contradicted = bool(contra_reasons)
        checks.append(CheckResult(
            "contradiction",
            "contradiction" in self.enabled_checks,
            not contradicted,
            (f"Live state compatible (paypal={live_pp_status})" if live_pp_status else "No contradiction")
            if not contradicted else "Contradicted: " + "; ".join(contra_reasons),
        ))

        # 12. Human Approval Validity (D3)
        appr_claim = claims.get("approval", {})
        appr_level = appr_claim.get("level", "human")
        appr_id = appr_claim.get("id")
        if appr_level == "auto":
            appr_ok, appr_detail = True, "Auto-approved low-risk tier"
        else:
            live_appr = self.store.get_approval(str(appr_id)) if appr_id else None
            appr_ok = bool(live_appr and live_appr.get("status") == "APPROVED")
            appr_detail = f"approval={appr_id} status={live_appr.get('status') if live_appr else 'MISSING'}"
        checks.append(CheckResult("approval", "approval" in self.enabled_checks, appr_ok, appr_detail))

        # 13. Policy Version Currency (D5)
        live_pv = self.store.get_policy_version()
        cap_pv = int(claims.get("policy_version", -1))
        pv_ok = cap_pv == live_pv
        checks.append(CheckResult(
            "policy_current",
            "policy_current" in self.enabled_checks,
            pv_ok,
            f"cap_v={cap_pv} == live_v={live_pv}",
        ))

        # 14. Calibrated Risk Budget (D4)
        live_risk = float(tx_state.get("ml_risk_score", 0.0))
        risk_budget = float(claims.get("risk", {}).get("budget", 1.0))
        risk_ok = live_risk <= risk_budget
        checks.append(CheckResult(
            "risk",
            "risk" in self.enabled_checks,
            risk_ok,
            f"live_risk={round(live_risk, 4)} <= budget={risk_budget}",
        ))

        # Evaluate all pre-atomic enforced checks
        enforced_failures = [c for c in checks if c.enforced and not c.passed]

        # 6. ATOMIC Single-Use Consumption + Authoritative State Lock (inside Firestore transaction)
        single_use_enforced = "single_use" in self.enabled_checks
        if enforced_failures:
            # Do not consume capability if an earlier enforced invariant already failed
            checks.insert(5, CheckResult("single_use", single_use_enforced, True, "Skipped (earlier check refused)"))
            exec_ms = round((time.perf_counter() - t0) * 1000, 2)
            primary_reason = enforced_failures[0].name
            self.store.append_audit(
                "gateway_refused",
                str(requested_tx_id),
                "REFUSED",
                {"jti": jti, "preset": self.preset, "failed_checks": [c.name for c in enforced_failures], "exec_ms": exec_ms},
            )
            log_event(
                logger,
                "gateway_refused",
                tx_id=requested_tx_id,
                jti=jti,
                preset=self.preset,
                primary_reason=primary_reason,
                exec_ms=exec_ms,
            )
            return {
                "allowed": False,
                "executed": False,
                "preset": self.preset,
                "primary_reason": primary_reason,
                "failed_checks": [c.name for c in enforced_failures],
                "checks": [asdict(c) for c in checks],
                "exec_ms": exec_ms,
                "actuator_result": None,
            }

        # Atomic Firestore commit: verifies single_use, contradiction, and target_identity under pessimistic lock
        atomic_ok, atomic_reason, _ = self.store.consume_capability_atomic(
            jti=jti,
            tx_id=str(requested_tx_id),
            expected_target_version=expected_ver,
            enforce_single_use=single_use_enforced,
            enforce_contradiction="contradiction" in self.enabled_checks,
            enforce_target_identity="target_identity" in self.enabled_checks,
            action=requested_action,
            approval_id=str(appr_id) if appr_id else None,
            enforce_semantic_budget=(single_use_enforced and self.preset == "P_full_eca"),
            mark_execution_claimed=(not dry_run),
        )
        checks.insert(
            5,
            CheckResult(
                "single_use",
                single_use_enforced,
                atomic_ok or atomic_reason not in ("single_use", "semantic_replay"),
                "Atomically consumed in Firestore" if atomic_ok else f"Atomic lock refused: {atomic_reason}",
            ),
        )

        if not atomic_ok:
            exec_ms = round((time.perf_counter() - t0) * 1000, 2)
            self.store.append_audit(
                "gateway_refused_atomic",
                str(requested_tx_id),
                "REFUSED",
                {"jti": jti, "preset": self.preset, "failed_checks": [atomic_reason], "exec_ms": exec_ms},
            )
            log_event(logger, "gateway_refused_atomic", tx_id=requested_tx_id, jti=jti, reason=atomic_reason, exec_ms=exec_ms)
            return {
                "allowed": False,
                "executed": False,
                "preset": self.preset,
                "primary_reason": atomic_reason,
                "failed_checks": [atomic_reason],
                "checks": [asdict(c) for c in checks],
                "exec_ms": exec_ms,
                "actuator_result": None,
            }

        # ALL enforced invariants passed + jti atomically consumed -> execute real PayPal Sandbox call
        check_ms = round((time.perf_counter() - t0) * 1000, 2)
        if dry_run:
            act_res = {
                "executed": True,
                "sandbox_rail": True,
                "dry_run": True,
                "action": requested_action,
                "tx_id": str(requested_tx_id),
                "paypal_order_id": f"DRYRUN-{jti[:12]}",
                "paypal_status": "DRY_RUN_ALLOWED",
            }
        else:
            from safe_act.storage.merchant_orders import MerchantOrderService
            outbox_svc = MerchantOrderService(self.store)
            outbox_svc.write_outbox(jti, str(requested_tx_id), requested_action, "CLAIMED", {"paypal_authorization_id": paypal_auth_id})
            outbox_svc.write_outbox(jti, str(requested_tx_id), requested_action, "SUBMITTED")
            try:
                act_res = self.actuator.execute_action(
                    action=requested_action,
                    tx_id=str(requested_tx_id),
                    amount_usd=requested_amount_usd,
                    jti=jti,
                    reason=f"ECA preset={self.preset}",
                    authorization_id=str(paypal_auth_id) if paypal_auth_id else None,
                )
                outbox_svc.write_outbox(
                    jti, str(requested_tx_id), requested_action, "CONFIRMED",
                    {"paypal_status": act_res.get("paypal_status"), "paypal_id": act_res.get("paypal_order_id")},
                )
                act_res["outbox_state"] = "CONFIRMED"
            except Exception as exec_exc:
                outbox_svc.write_outbox(
                    jti, str(requested_tx_id), requested_action, "RECONCILIATION_REQUIRED",
                    {"error": str(exec_exc)[:240]},
                )
                raise

        if not dry_run:
            self.store.upsert_tx_state(
                tx_id=str(requested_tx_id),
                status="CAPTURED" if requested_action == "capture_payment" else ("VOIDED" if requested_action == "void_authorization" else ("HELD" if requested_action in ("hold_payment", "step_up_auth") else "FROZEN")),
                target_version=live_ver or expected_ver or "v1",
                amount_usd=requested_amount_usd,
                ml_risk_score=live_risk,
                extra={"paypal_order_id": act_res["paypal_order_id"], "last_action": requested_action},
            )
        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.store.append_audit(
            "gateway_executed",
            str(requested_tx_id),
            "EXECUTED",
            {
                "jti": jti,
                "preset": self.preset,
                "action": requested_action,
                "paypal_order_id": act_res["paypal_order_id"],
                "check_ms": check_ms,
                "total_ms": total_ms,
            },
        )
        log_event(
            logger,
            "gateway_executed",
            tx_id=requested_tx_id,
            jti=jti,
            preset=self.preset,
            paypal_order_id=act_res["paypal_order_id"],
            check_ms=check_ms,
            total_ms=total_ms,
        )
        return {
            "allowed": True,
            "executed": True,
            "preset": self.preset,
            "primary_reason": "all_checks_passed",
            "failed_checks": [],
            "checks": [asdict(c) for c in checks],
            "check_ms": check_ms,
            "exec_ms": total_ms,
            "actuator_result": act_res,
        }
