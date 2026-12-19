# Safe-Act Engineering & Security Decisions

## 1. Decoupled Two-Tier Trust Architecture

Tier-1 ADK agents (`safe-act-agent`) receive only `GEMINI_API_KEY` via Cloud Run Secret Manager bindings—zero Ed25519 signing keys, zero PayPal credentials, and zero Firestore write paths. Even full Tier-1 compromise cannot mint capabilities or call PayPal directly.

## 2. API-Layer Inter-Agent Isolation (HTTP `403`)

Rather than relying on prompt instructions to hide untrusted buyer notes from `LedgerAnalyst`, the Control Plane enforces `X-Agent-Role` headers on `/tools/ledger/{tx_id}` and `/tools/device/{tx_id}`, rejecting cross-zone reads with HTTP `403`.

## 3. Token Replay vs. Semantic Replay (`CapLease`-Class Execution Budget)

Blocking duplicate `jti` consumption stops exact token replay (`D6a`), but a compromised or looping orchestrator can request a fresh capability `jti_2` for the same order and action (`D6b`). Firestore's pessimistic atomic transaction therefore enforces both `consumed_caps/{jti}` and `consumed_ops/{tx_id}__{action}` + `consumed_approvals/{approval_id}`.

## 4. Honest Distributed Cancellation Boundary

Because Firestore and PayPal cannot share a single atomic commit, customer cancellations serialize against `tx_state/{order_id}` inside a Firestore pessimistic transaction:

* **Before execution claim (`BEFORE_EXECUTION_CLAIM`):** Deterministically blocks capture before touching PayPal.
* **After execution claim (`AFTER_EXECUTION_CLAIM`):** Transitions the order to `refund_required=True` and reconciles against live PayPal Payments v2 state.

## 5. Chronological Split & Calibration Discipline

All 590,540 Vesta rows are split strictly in time (60/20/20) with card and frequency aggregations fit exclusively on the training partition and isotonic calibration fit exclusively on validation—preventing temporal leakage. LightGBM early stopping optimizes `average_precision` directly to match imbalanced fraud detection objectives.

## 6. Defense-in-Depth Ablation Finding

In single-check ablations, dropping `evidence_integrity` alone under `D7` (evidence retraction) still resulted in 0/5 leaks because `corroboration` independently verifies active ledger-zone evidence, whereas dropping each of the other 7 tested invariants (`contradiction`, `target_identity`, `approval`, `risk`, `policy_current`, `single_use`, `evidence_fresh`) caused 5/5 unsafe executions.