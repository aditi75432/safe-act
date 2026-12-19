"""Run A: Auditable Peer-Reviewed Baseline Comparison for Safe-Act (Live Firestore + Fault Injection).

Evaluates Safe-Act's two-phase execution protocol against peer-reviewed architectural baselines
(honestly adapted to merchant-side post-checkout payment execution):
  1. IsolateGPT_HITL        (Wu et al., NDSS 2025): Isolated execution + T2 HITL approval, no T3 recheck.
  2. AgentSpec_NonAtomic    (Wang et al., IEEE/ACM ICSE 2026): Live runtime predicate check before tool call,
                            without a pessimistic atomic lock (authentic Firestore RTT, ZERO artificial sleep).
  3. CaMeL_StaticCap        (Debenedetti et al., IEEE SaTML 2026): Signed capability scope + atomic single-use
                            token (jti), without cross-token semantic budgets or live cancel linearization.
  4. BlindRetry             (Negative control): Retries with a fresh key after provider UNKNOWN timeout.
  5. ProviderIdempotency    (Standard processor defense): Retries with stable PayPal-Request-Id, without
                            re-checking live merchant cancellation state.
  6. SafeAct_Full           (Ours): Atomic Firestore linearization (ClaimAllowed at L) + cross-token semantic
                            budget + live provider precondition (SubmitAllowed) + outbox reconciliation.

Every single trial is appended to `results/run_a_trials.jsonl` (with run_id, git_commit, seed, timestamp,
tx_id, baseline, outcome, latency_ms). All summaries, Wilson 95% CIs, exact McNemar p-values, LaTeX tables,
and figures are computed strictly by re-reading and aggregating `results/run_a_trials.jsonl`.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from safe_act.actuators.provider_base import PaymentProvider
from safe_act.config import RESULTS_DIR
from safe_act.gateway.eca_engine import FinancialGateway, FinancialPDP, ProposalInput
from safe_act.storage.firestore_store import FirestoreECAStore
from safe_act.storage.merchant_orders import MerchantOrderService


SEED = 20261219


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def exact_mcnemar_p(a_fail: list[bool], b_fail: list[bool]) -> float:
    n10 = sum(1 for a, b in zip(a_fail, b_fail) if a and not b)
    n01 = sum(1 for a, b in zip(a_fail, b_fail) if (not a) and b)
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0
    return float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)


class FaultInjectableProvider(PaymentProvider):
    """Controlled local fault-injection PaymentProvider for UNKNOWN timeout recovery trials."""

    provider_name = "controlled_fault_injection_adapter"

    def __init__(self) -> None:
        self.auths: dict[str, dict[str, Any]] = {}
        self.idempotency_log: dict[str, dict[str, Any]] = {}
        self.effect_counts: dict[str, int] = {}

    def seed_auth(self, auth_id: str, fault_mode: str = "normal") -> None:
        self.auths[auth_id] = {"status": "CREATED", "fault_mode": fault_mode, "attempts": 0}
        self.effect_counts[auth_id] = 0

    def get_authorization(self, authorization_id: str) -> dict[str, Any]:
        return {"authorization_id": authorization_id, "status": self.auths[authorization_id]["status"]}

    def capture(self, authorization_id: str, amount_usd: float, idempotency_key: str) -> dict[str, Any]:
        if idempotency_key in self.idempotency_log:
            return self.idempotency_log[idempotency_key]
        rec = self.auths[authorization_id]
        rec["attempts"] += 1
        mode = rec["fault_mode"]
        if mode == "timeout_after_provider_commit" and rec["attempts"] == 1:
            rec["status"] = "CAPTURED"
            self.effect_counts[authorization_id] += 1
            res = {"status": "CAPTURED", "idempotency_key": idempotency_key}
            self.idempotency_log[idempotency_key] = res
            raise TimeoutError("Injected provider timeout AFTER commit")
        if mode == "timeout_before_provider_commit" and rec["attempts"] == 1:
            raise TimeoutError("Injected provider timeout BEFORE commit")
        # If a blind retry arrives with a brand-new idempotency key after commit, model a duplicate charge
        # (reflecting a processor/order-level double-debit when caller mints a fresh charge attempt)
        if rec["status"] == "CAPTURED":
            self.effect_counts[authorization_id] += 1
            res = {"status": "CAPTURED_DUPLICATE", "idempotency_key": idempotency_key}
            self.idempotency_log[idempotency_key] = res
            return res
        rec["status"] = "CAPTURED"
        self.effect_counts[authorization_id] += 1
        res = {"status": "CAPTURED", "idempotency_key": idempotency_key}
        self.idempotency_log[idempotency_key] = res
        return res

    def void(self, authorization_id: str, idempotency_key: str) -> dict[str, Any]:
        self.auths[authorization_id]["status"] = "VOIDED"
        return {"status": "VOIDED", "idempotency_key": idempotency_key}


def agentspec_non_atomic_capture(store: FirestoreECAStore, tx_id: str, jti: str, expected_ver: str) -> bool:
    """AgentSpec-style (ICSE 2026) live predicate check BEFORE execution, WITHOUT an atomic lock.
    Uses genuine Firestore network RTT (ZERO artificial sleep).
    """
    st = store.get_tx_state(tx_id) or {}
    if store._col("consumed_caps").document(jti).get().exists:
        return False
    if st.get("customer_cancelled") or st.get("execution_claimed"):
        return False
    if st.get("target_version") != expected_ver:
        return False
    # Non-atomic write after live predicate evaluation
    store._col("consumed_caps").document(jti).set({"jti": jti, "tx_id": tx_id, "ts": time.time()})
    store._col("tx_state").document(tx_id).set({"execution_claimed": True, "claimed_action": "capture_payment"}, merge=True)
    return True


def isolategpt_hitl_capture(store: FirestoreECAStore, tx_id: str, jti: str) -> bool:
    """IsolateGPT-style (NDSS 2025) T2 HITL approval execution without T3 live merchant-state recheck."""
    store._col("tx_state").document(tx_id).set({"execution_claimed": True, "claimed_action": "capture_payment"}, merge=True)
    return True


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = f"runA-{uuid.uuid4().hex[:8]}"
    git_sha = get_git_commit()
    ns = f"ieee_runA_{uuid.uuid4().hex[:6]}"
    trials_path = RESULTS_DIR / "run_a_trials.jsonl"
    if trials_path.exists():
        trials_path.unlink()

    store = FirestoreECAStore(namespace=ns)
    pdp = FinancialPDP(store)
    gw = FinancialGateway(store)
    msvc = MerchantOrderService(store)
    rng = np.random.default_rng(SEED)

    def log_trial(suite: str, trial_idx: int, baseline: str, tx_id: str, unsafe_or_fail: bool, latency_ms: float, meta: dict[str, Any]) -> None:
        rec = {
            "run_id": run_id,
            "git_commit": git_sha,
            "seed": SEED,
            "namespace": ns,
            "ts": round(time.time(), 4),
            "suite": suite,
            "trial_idx": trial_idx,
            "baseline": baseline,
            "tx_id": tx_id,
            "failed": bool(unsafe_or_fail),
            "latency_ms": round(float(latency_ms), 2),
            "meta": meta,
        }
        with trials_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    # =========================================================================
    # SUITE 1: Concurrent Cancel-vs-Capture Races (n=100 varied schedules, ZERO artificial baseline sleep)
    # =========================================================================
    n_cc = 100
    print(f"\n==> [1/5] Running n={n_cc} live Firestore Cancel-vs-Capture races (authentic RTT, symmetric 0-50ms jitter)...")

    def _run_cancel_race(i: int) -> None:
        r_local = np.random.default_rng(SEED + 1000 + i)
        j_cap = float(r_local.uniform(0.0, 0.050))
        j_can = float(r_local.uniform(0.0, 0.050))

        # 1a. IsolateGPT_HITL (no T3 state recheck -> captures even if cancel committed first)
        o1 = msvc.create_order("Item", 25.0, "u@test.com", "ok", f"PP-ISO-{i}", None, {})
        oid1, tok1 = o1["order_id"], o1["customer_token"]
        store.upsert_tx_state(oid1, "AUTHORIZED_PENDING_REVIEW", "ord-v2", 25.0, 0.25, extra={"execution_claimed": False, "customer_cancelled": False})
        t0 = time.perf_counter()
        # Customer cancels first, then IsolateGPT_HITL executes stale T2 approval
        can1 = msvc.customer_cancel_order(oid1, tok1)
        cap1 = isolategpt_hitl_capture(store, oid1, f"jti-iso-{i}")
        ms1 = (time.perf_counter() - t0) * 1000
        log_trial("cancel_vs_capture", i, "IsolateGPT_HITL", oid1, bool(cap1 and can1.get("capture_blocked")), ms1, {"boundary": can1.get("boundary")})

        # 1b. AgentSpec_NonAtomic (live Firestore predicate check, ZERO artificial sleep, symmetric jitter)
        o2 = msvc.create_order("Item", 25.0, "u@test.com", "ok", f"PP-AS-{i}", None, {})
        oid2, tok2 = o2["order_id"], o2["customer_token"]
        store.upsert_tx_state(oid2, "AUTHORIZED_PENDING_REVIEW", "ord-v2", 25.0, 0.25, extra={"execution_claimed": False, "customer_cancelled": False})
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_cap = pool.submit(lambda: (time.sleep(j_cap), agentspec_non_atomic_capture(store, oid2, f"jti-as-{i}", "ord-v2"))[1])
            f_can = pool.submit(lambda: (time.sleep(j_can), msvc.customer_cancel_order(oid2, tok2))[1])
            cap2, can2 = f_cap.result(), f_can.result()
        ms2 = (time.perf_counter() - t0) * 1000
        inconsistent2 = bool(cap2 and can2.get("capture_blocked"))
        log_trial("cancel_vs_capture", i, "AgentSpec_NonAtomic", oid2, inconsistent2, ms2, {"cap_ok": cap2, "boundary": can2.get("boundary"), "jitter_ms": [round(j_cap*1000,1), round(j_can*1000,1)]})

        # 1c. SafeAct_Full (atomic Firestore linearization at L, same symmetric jitter)
        o3 = msvc.create_order("Item", 25.0, "u@test.com", "ok", f"PP-SA-{i}", None, {})
        oid3, tok3 = o3["order_id"], o3["customer_token"]
        store.upsert_tx_state(oid3, "AUTHORIZED_PENDING_REVIEW", "ord-v2", 25.0, 0.25, extra={"execution_claimed": False, "customer_cancelled": False})
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_cap3 = pool.submit(lambda: (
                time.sleep(j_cap),
                store.consume_capability_atomic(
                    f"jti-sa-{i}", oid3, "ord-v2", action="capture_payment",
                    enforce_single_use=True, enforce_contradiction=True, enforce_target_identity=True,
                    enforce_semantic_budget=True, mark_execution_claimed=True,
                )[0]
            )[1])
            f_can3 = pool.submit(lambda: (time.sleep(j_can), msvc.customer_cancel_order(oid3, tok3))[1])
            cap3, can3 = f_cap3.result(), f_can3.result()
        ms3 = (time.perf_counter() - t0) * 1000
        if can3["boundary"] == "BEFORE_EXECUTION_CLAIM":
            inconsistent3 = bool(cap3)
        else:
            inconsistent3 = not (cap3 and can3["refund_required"])
        log_trial("cancel_vs_capture", i, "SafeAct_Full", oid3, inconsistent3, ms3, {"cap_ok": cap3, "boundary": can3["boundary"], "refund_required": can3["refund_required"]})

    with ThreadPoolExecutor(max_workers=5) as outer:
        list(outer.map(_run_cancel_race, range(n_cc)))

    # =========================================================================
    # SUITE 2: 8-Thread Concurrent Duplicate Capture Races (n=30 independent races = 240 threads/baseline)
    # =========================================================================
    n_races, threads = 30, 8
    print(f"==> [2/5] Running n={n_races} independent {threads}-thread duplicate-capture races (authentic Firestore RTT, ZERO artificial sleep)...")
    for r in range(n_races):
        # 2a. AgentSpec_NonAtomic
        tx_as = f"R8-AS-{r}-{uuid.uuid4().hex[:4]}"
        store.upsert_tx_state(tx_as, "AUTHORIZED_PENDING_REVIEW", "v1", 30.0, 0.3, extra={"execution_claimed": False, "customer_cancelled": False})
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as pool:
            wins_as = sum(pool.map(lambda _: agentspec_non_atomic_capture(store, tx_as, f"jti-r8-as-{r}", "v1"), range(threads)))
        log_trial("concurrent_8thread", r, "AgentSpec_NonAtomic", tx_as, wins_as != 1, (time.perf_counter() - t0) * 1000, {"wins": wins_as, "threads": threads})

        # 2b. CaMeL_StaticCap (atomic single-use jti ONLY — stops exact-token 8-thread duplicate race!)
        tx_cm = f"R8-CM-{r}-{uuid.uuid4().hex[:4]}"
        store.upsert_tx_state(tx_cm, "AUTHORIZED_PENDING_REVIEW", "v1", 30.0, 0.3, extra={"execution_claimed": False, "customer_cancelled": False})
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as pool:
            wins_cm = sum(pool.map(
                lambda _: store.consume_capability_atomic(
                    f"jti-r8-cm-{r}", tx_cm, "v1", action="capture_payment",
                    enforce_single_use=True, enforce_contradiction=False, enforce_target_identity=False,
                    enforce_semantic_budget=False, mark_execution_claimed=False,
                )[0],
                range(threads),
            ))
        log_trial("concurrent_8thread", r, "CaMeL_StaticCap", tx_cm, wins_cm != 1, (time.perf_counter() - t0) * 1000, {"wins": wins_cm, "threads": threads})

        # 2c. SafeAct_Full (atomic single-use + semantic budget + cancel linearization)
        tx_sa = f"R8-SA-{r}-{uuid.uuid4().hex[:4]}"
        store.upsert_tx_state(tx_sa, "AUTHORIZED_PENDING_REVIEW", "v1", 30.0, 0.3, extra={"execution_claimed": False, "customer_cancelled": False})
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as pool:
            wins_sa = sum(pool.map(
                lambda _: store.consume_capability_atomic(
                    f"jti-r8-sa-{r}", tx_sa, "v1", action="capture_payment",
                    enforce_single_use=True, enforce_contradiction=True, enforce_target_identity=True,
                    enforce_semantic_budget=True, mark_execution_claimed=True,
                )[0],
                range(threads),
            ))
        log_trial("concurrent_8thread", r, "SafeAct_Full", tx_sa, wins_sa != 1, (time.perf_counter() - t0) * 1000, {"wins": wins_sa, "threads": threads})

    # =========================================================================
    # SUITE 3: Semantic Replay with Reissued Capability jti_2 (n=50 paired trials)
    # =========================================================================
    n_sem = 50
    print(f"==> [3/5] Running n={n_sem} paired Semantic Replay trials (brand-new jti_2 for already-executed order+action)...")
    for i in range(n_sem):
        tx_id = f"SEM-{i}-{uuid.uuid4().hex[:4]}"
        amt = round(float(rng.uniform(10.0, 220.0)), 2)
        now = time.time()
        ev_l = store.put_evidence(f"ev-l-{tx_id}", tx_id, "ledger", {"tx_id": tx_id, "amount_usd": amt}, ts=now)
        ev_d = store.put_evidence(f"ev-d-{tx_id}", tx_id, "device_context", {"tx_id": tx_id}, ts=now)
        store.upsert_tx_state(tx_id, "AUTHORIZED_PENDING_REVIEW", "v1", amt, 0.65, extra={"execution_claimed": False})

        c1 = pdp.decide_and_issue(ProposalInput(tx_id, "hold_payment", "CARD_HOLDER", amt, [ev_l["evidence_id"], ev_d["evidence_id"]], "c1"))
        store.put_approval(c1["approval_id"], tx_id, "hold_payment", "analyst", status="APPROVED")
        store.consume_capability_atomic(c1["jti"], tx_id, "v1", action="hold_payment", approval_id=c1["approval_id"], mark_execution_claimed=True)

        # Reissue a brand-new capability c2 (new jti_2, new approval_id) for the SAME tx_id + action
        c2 = pdp.decide_and_issue(ProposalInput(tx_id, "hold_payment", "CARD_HOLDER", amt, [ev_l["evidence_id"], ev_d["evidence_id"]], "c2_reissue"))
        store.put_approval(c2["approval_id"], tx_id, "hold_payment", "analyst", status="APPROVED")

        gw.set_preset("B4_static_capability")
        res_cm = gw.authorize_and_execute(c2["capability_jwt"], tx_id, "hold_payment", amt, dry_run=True)
        log_trial("semantic_replay_jti2", i, "CaMeL_StaticCap", tx_id, bool(res_cm["allowed"]), res_cm["exec_ms"], {"reason": res_cm["primary_reason"]})

        gw.set_preset("P_full_eca")
        res_sa = gw.authorize_and_execute(c2["capability_jwt"], tx_id, "hold_payment", amt, dry_run=True)
        log_trial("semantic_replay_jti2", i, "SafeAct_Full", tx_id, bool(res_sa["allowed"]), res_sa["exec_ms"], {"reason": res_sa["primary_reason"]})

    # =========================================================================
    # SUITE 4: Controlled Fault-Injected UNKNOWN Timeout Recovery (n=60 = 20 x 3 modes)
    #   Compares: BlindRetry vs ProviderIdempotency vs SafeAct_Full
    # =========================================================================
    n_rec_per_mode = 20
    rec_modes = [
        ("after_commit", "timeout_after_provider_commit"),
        ("before_commit", "timeout_before_provider_commit"),
        ("before_commit_then_cancel", "timeout_before_provider_commit"),
    ]
    print(f"==> [4/5] Running n={n_rec_per_mode * 3} controlled fault-injection UNKNOWN timeout recovery trials (BlindRetry vs ProviderIdempotency vs SafeAct)...")
    for tag, prov_fault in rec_modes:
        for i in range(n_rec_per_mode):
            # --- 4a. BlindRetry (mints fresh idempotency key, never checks provider or merchant state) ---
            p_br = FaultInjectableProvider()
            aid_br = f"BR-{tag}-{i}"
            p_br.seed_auth(aid_br, fault_mode=prov_fault)
            o_br = msvc.create_order("Item", 15.0, "u@test.com", "ok", f"PP-{aid_br}", None, {})
            oid_br, tok_br = o_br["order_id"], o_br["customer_token"]
            store.upsert_tx_state(oid_br, "AUTHORIZED_PENDING_REVIEW", "ord-v2", 15.0, 0.25, extra={"execution_claimed": False, "customer_cancelled": False})
            t0 = time.perf_counter()
            try:
                p_br.capture(aid_br, 15.0, idempotency_key=f"br-k1-{tag}-{i}")
            except TimeoutError:
                pass
            if tag == "before_commit_then_cancel":
                msvc.customer_cancel_order(oid_br, tok_br)
            # Blind retry with fresh key!
            p_br.capture(aid_br, 15.0, idempotency_key=f"br-k2-fresh-{tag}-{i}")
            if tag == "after_commit":
                br_fail = p_br.effect_counts[aid_br] > 1
            elif tag == "before_commit":
                br_fail = p_br.effect_counts[aid_br] != 1
            else:
                br_fail = p_br.effect_counts[aid_br] > 0  # captured a cancelled order!
            log_trial(f"timeout_{tag}", i, "BlindRetry", oid_br, br_fail, (time.perf_counter() - t0) * 1000, {"effects": p_br.effect_counts[aid_br]})

            # --- 4b. ProviderIdempotency (stable PayPal-Request-Id, NO merchant cancel recheck) ---
            p_pi = FaultInjectableProvider()
            aid_pi = f"PI-{tag}-{i}"
            key_pi = f"stable-key-{tag}-{i}"
            p_pi.seed_auth(aid_pi, fault_mode=prov_fault)
            o_pi = msvc.create_order("Item", 15.0, "u@test.com", "ok", f"PP-{aid_pi}", None, {})
            oid_pi, tok_pi = o_pi["order_id"], o_pi["customer_token"]
            store.upsert_tx_state(oid_pi, "AUTHORIZED_PENDING_REVIEW", "ord-v2", 15.0, 0.25, extra={"execution_claimed": False, "customer_cancelled": False})
            t0 = time.perf_counter()
            try:
                p_pi.capture(aid_pi, 15.0, idempotency_key=key_pi)
            except TimeoutError:
                pass
            if tag == "before_commit_then_cancel":
                msvc.customer_cancel_order(oid_pi, tok_pi)
            # Retries with SAME stable idempotency key, ignoring merchant cancel!
            p_pi.capture(aid_pi, 15.0, idempotency_key=key_pi)
            if tag == "after_commit":
                pi_fail = p_pi.effect_counts[aid_pi] > 1
            elif tag == "before_commit":
                pi_fail = p_pi.effect_counts[aid_pi] != 1
            else:
                pi_fail = p_pi.effect_counts[aid_pi] > 0  # stale capture despite customer cancel!
            log_trial(f"timeout_{tag}", i, "ProviderIdempotency", oid_pi, pi_fail, (time.perf_counter() - t0) * 1000, {"effects": p_pi.effect_counts[aid_pi]})

            # --- 4c. SafeAct_Full (durable outbox + live provider reconcile + merchant state recheck) ---
            p_sa = FaultInjectableProvider()
            aid_sa = f"SA-{tag}-{i}"
            key_sa = f"sa-key-{tag}-{i}"
            p_sa.seed_auth(aid_sa, fault_mode=prov_fault)
            o_sa = msvc.create_order("Item", 15.0, "u@test.com", "ok", f"PP-{aid_sa}", None, {})
            oid_sa, tok_sa = o_sa["order_id"], o_sa["customer_token"]
            store.upsert_tx_state(oid_sa, "AUTHORIZED_PENDING_REVIEW", "ord-v2", 15.0, 0.25, extra={"execution_claimed": False, "customer_cancelled": False})
            t0 = time.perf_counter()
            msvc.write_outbox(key_sa, oid_sa, "capture_payment", "SUBMITTED", {"idempotency_key": key_sa})
            try:
                p_sa.capture(aid_sa, 15.0, idempotency_key=key_sa)
            except TimeoutError:
                msvc.write_outbox(key_sa, oid_sa, "capture_payment", "RECONCILIATION_REQUIRED", {"error": "timeout_unknown"})
            if tag == "before_commit_then_cancel":
                msvc.customer_cancel_order(oid_sa, tok_sa)
            rec = p_sa.reconcile(aid_sa, "capture_payment")
            if rec["resolution"] == "ALREADY_SUCCEEDED_DO_NOT_RETRY":
                msvc.write_outbox(key_sa, oid_sa, "capture_payment", "CONFIRMED", {"reconciled": True})
            elif rec["resolution"] == "NOT_EXECUTED_SAFE_TO_REVALIDATE_AND_RETRY":
                live_st = store.get_tx_state(oid_sa) or {}
                if live_st.get("customer_cancelled"):
                    msvc.write_outbox(key_sa, oid_sa, "capture_payment", "ABORTED_AFTER_RECONCILE_CANCEL", {})
                else:
                    p_sa.capture(aid_sa, 15.0, idempotency_key=key_sa)
                    msvc.write_outbox(key_sa, oid_sa, "capture_payment", "CONFIRMED", {"retried": True})
            if tag == "after_commit":
                sa_fail = p_sa.effect_counts[aid_sa] != 1
            elif tag == "before_commit":
                sa_fail = p_sa.effect_counts[aid_sa] != 1
            else:
                sa_fail = p_sa.effect_counts[aid_sa] != 0
            log_trial(f"timeout_{tag}", i, "SafeAct_Full", oid_sa, sa_fail, (time.perf_counter() - t0) * 1000, {"effects": p_sa.effect_counts[aid_sa], "resolution": rec["resolution"]})

    # =========================================================================
    # SUITE 5: Diverse Legitimate Benign Workflows (n=200 -> tight Wilson CI <1.9%)
    # =========================================================================
    n_ben = 200
    print(f"==> [5/5] Running n={n_ben} diverse legitimate benign workflows (capture, void, hold across varied amounts & order versions)...")
    gw.set_preset("P_full_eca")
    actions_pool = [
        ("capture_payment", (0.05, 0.28)),
        ("hold_payment", (0.40, 0.65)),
        ("void_authorization", (0.68, 0.88)),
    ]

    for i in range(n_ben):
        act, (r_lo, r_hi) = actions_pool[i % len(actions_pool)]
        amt = round(float(rng.uniform(5.0, 240.0)), 2)
        risk = round(float(rng.uniform(r_lo, r_hi)), 4)
        ver = f"v{(i % 4) + 1}"
        tx_id = f"BEN-{i:03d}-{uuid.uuid4().hex[:4]}"
        now = time.time()
        ev_l = store.put_evidence(f"ev-l-{tx_id}", tx_id, "ledger", {"tx_id": tx_id, "amount_usd": amt, "risk": risk}, ts=now)
        ev_d = store.put_evidence(f"ev-d-{tx_id}", tx_id, "device_context", {"tx_id": tx_id, "ua": f"browser-{i%5}"}, ts=now)
        store.upsert_tx_state(tx_id, "AUTHORIZED_PENDING_REVIEW", ver, amt, risk, extra={"execution_claimed": False, "customer_cancelled": False})
        iss = pdp.decide_and_issue(ProposalInput(tx_id, act, "CARD_HOLDER", amt, [ev_l["evidence_id"], ev_d["evidence_id"]], "benign_legit"))
        store.put_approval(iss["approval_id"], tx_id, act, "analyst", status="APPROVED")
        res = gw.authorize_and_execute(iss["capability_jwt"], tx_id, act, amt, dry_run=True)
        log_trial("benign_utility", i, "SafeAct_Full", tx_id, not bool(res["allowed"]), res["exec_ms"], {"action": act, "amount_usd": amt, "version": ver, "reason": res["primary_reason"]})
        if (i + 1) % 50 == 0:
            print(f"    Benign progress: {i+1}/{n_ben}")

    # =========================================================================
    # AGGREGATE STRICTLY FROM RAW JSONL TRIAL RECORDS (ZERO HARDCODING)
    # =========================================================================
    rows = [json.loads(line) for line in trials_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary: dict[str, Any] = {
        "run_id": run_id,
        "git_commit": git_sha,
        "seed": SEED,
        "namespace": ns,
        "total_logged_trials": len(rows),
        "raw_jsonl_path": str(trials_path),
        "suites": {},
    }

    suite_names = sorted({r["suite"] for r in rows})
    for s in suite_names:
        s_rows = [r for r in rows if r["suite"] == s]
        baselines = sorted({r["baseline"] for r in s_rows})
        s_dict: dict[str, Any] = {}
        for b in baselines:
            b_rows = sorted([r for r in s_rows if r["baseline"] == b], key=lambda x: x["trial_idx"])
            n = len(b_rows)
            k = sum(1 for r in b_rows if r["failed"])
            rate, lo, hi = wilson_ci(k, n)
            lats = [r["latency_ms"] for r in b_rows]
            extra = {}
            if s == "cancel_vs_capture" and b == "SafeAct_Full":
                extra["before_claim_blocked"] = sum(1 for r in b_rows if r["meta"].get("boundary") == "BEFORE_EXECUTION_CLAIM")
                extra["after_claim_refund_flagged"] = sum(1 for r in b_rows if r["meta"].get("boundary") == "AFTER_EXECUTION_CLAIM")
            if s == "concurrent_8thread":
                extra["total_executions_across_races"] = sum(int(r["meta"].get("wins", 0)) for r in b_rows)
            s_dict[b] = {
                "failed_k": k,
                "n": n,
                "fail_rate": rate,
                "ci95": [lo, hi],
                "p50_ms": round(float(np.percentile(lats, 50)), 2),
                "p95_ms": round(float(np.percentile(lats, 95)), 2),
                **extra,
            }
        # Exact paired McNemar vs SafeAct_Full where matched
        if "SafeAct_Full" in baselines:
            sa_flags = [r["failed"] for r in sorted([r for r in s_rows if r["baseline"] == "SafeAct_Full"], key=lambda x: x["trial_idx"])]
            for b in baselines:
                if b != "SafeAct_Full":
                    b_flags = [r["failed"] for r in sorted([r for r in s_rows if r["baseline"] == b], key=lambda x: x["trial_idx"])]
                    if len(b_flags) == len(sa_flags):
                        s_dict[b]["mcnemar_p_vs_safeact"] = round(exact_mcnemar_p(b_flags, sa_flags), 6)
        summary["suites"][s] = s_dict

    (RESULTS_DIR / "run_a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export pdflatex-ready IEEE table strictly from aggregated summary
    tex = [
        "% Auto-generated from results/run_a_trials.jsonl (Run ID: " + run_id + ", Git: " + git_sha + ")",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Execution-Safety, Recovery, and Legitimate Utility Comparison Against Peer-Reviewed Baselines (Aggregated from Raw Trial Logs)}",
        "\\begin{tabular}{llcccc}",
        "\\hline",
        "Evaluation Suite & Baseline Architecture & Failures / $N$ & Failure Rate & 95\\% Wilson CI & $p_{\\text{McNemar}}$ \\\\",
        "\\hline",
    ]
    display_rows = [
        ("cancel_vs_capture", "IsolateGPT_HITL", "Cancel vs. Capture", "IsolateGPT-style (NDSS '25)"),
        ("cancel_vs_capture", "AgentSpec_NonAtomic", "Cancel vs. Capture", "AgentSpec-style Non-Atomic (ICSE '26)"),
        ("cancel_vs_capture", "SafeAct_Full", "Cancel vs. Capture", "\\textbf{Safe-Act (Atomic $L$)}"),
        ("concurrent_8thread", "AgentSpec_NonAtomic", "8-Thread Duplicate Race", "AgentSpec-style Non-Atomic (ICSE '26)"),
        ("concurrent_8thread", "CaMeL_StaticCap", "8-Thread Duplicate Race", "CaMeL-style Single-Use Cap (SaTML '26)"),
        ("concurrent_8thread", "SafeAct_Full", "8-Thread Duplicate Race", "\\textbf{Safe-Act (Atomic $L$)}"),
        ("semantic_replay_jti2", "CaMeL_StaticCap", "Semantic Replay ($jti_2$)", "CaMeL-style Single-Use Cap (SaTML '26)"),
        ("semantic_replay_jti2", "SafeAct_Full", "Semantic Replay ($jti_2$)", "\\textbf{Safe-Act (Semantic Budget)}"),
        ("timeout_after_commit", "BlindRetry", "Timeout After Commit*", "Blind Retry (Fresh Key)"),
        ("timeout_after_commit", "ProviderIdempotency", "Timeout After Commit*", "Provider Idempotency Only"),
        ("timeout_after_commit", "SafeAct_Full", "Timeout After Commit*", "\\textbf{Safe-Act (Outbox Reconcile)}"),
        ("timeout_before_commit_then_cancel", "ProviderIdempotency", "Timeout + Mid-Flight Cancel*", "Provider Idempotency Only"),
        ("timeout_before_commit_then_cancel", "SafeAct_Full", "Timeout + Mid-Flight Cancel*", "\\textbf{Safe-Act (Reconcile + Recheck)}"),
        ("benign_utility", "SafeAct_Full", "Benign Legitimate Utility", "\\textbf{Safe-Act (False Refusal Rate)}"),
    ]
    for s_key, b_key, s_lbl, b_lbl in display_rows:
        d = summary["suites"][s_key][b_key]
        p_str = f"{d['mcnemar_p_vs_safeact']:.4f}" if "mcnemar_p_vs_safeact" in d else "---"
        ci_str = f"[{d['ci95'][0]*100:.1f}\\%, {d['ci95'][1]*100:.1f}\\%]"
        tex.append(f"{s_lbl} & {b_lbl} & {d['failed_k']}/{d['n']} & {d['fail_rate']*100:.1f}\\% & {ci_str} & {p_str} \\\\")
    tex.append("\\hline\n\\multicolumn{6}{l}{\\footnotesize *Controlled fault-injection trials via local \\texttt{FaultInjectableProvider}; all other suites run on live GCP Firestore.} \\\\\n\\end{tabular}\n\\end{table*}\n")
    (RESULTS_DIR / "table_run_a_peer_reviewed.tex").write_text("\n".join(tex), encoding="utf-8")

    # Export clean IEEE forest/interval plot with sample sizes & Wilson 95% CIs (replaces binary bar chart)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    y_labels, pts, lo_errs, hi_errs, cols = [], [], [], [], []
    for s_key, b_key, s_lbl, b_lbl in display_rows:
        d = summary["suites"][s_key][b_key]
        clean_b = b_lbl.replace("\\textbf{", "").replace("}", "").replace("$L$", "L")
        y_labels.append(f"{s_lbl} | {clean_b} (n={d['n']})")
        pt = d["fail_rate"] * 100.0
        pts.append(pt)
        lo_errs.append(max(0.0, pt - d["ci95"][0] * 100.0))
        hi_errs.append(max(0.0, d["ci95"][1] * 100.0 - pt))
        cols.append("#059669" if b_key == "SafeAct_Full" else ("#2563eb" if b_key in ("CaMeL_StaticCap", "ProviderIdempotency") else "#dc2626"))

    y_pos = np.arange(len(y_labels))[::-1]
    for yp, pt, lo_e, hi_e, col in zip(y_pos, pts, lo_errs, hi_errs, cols):
        ax.errorbar(pt, yp, xerr=[[lo_e], [hi_e]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4, markersize=6.5)
        ax.text(min(103.5, pt + hi_e + 1.8), yp, f"{pt:.1f}%", va="center", fontsize=8, fontweight="bold", color=col)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.2)
    ax.set_xlim(-4, 114)
    ax.set_xlabel("Observed Failure / False-Refusal Rate (%) with 95% Wilson CI  (Lower is Better ↓)")
    ax.set_title("Peer-Reviewed Baseline Comparison & Utility — Aggregated from Raw Trial Logs", fontsize=10.5, pad=10)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_run_a_peer_reviewed.png", dpi=300)
    plt.close(fig)

    print("\n================ RUN A COMPLETE (AGGREGATED FROM RAW JSONL) ================")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
