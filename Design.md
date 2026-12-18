# Safe-Act — System Design Document

## Overview
Safe-Act implements **Two-Tier Zero-Trust Multi-Agent Evidence-Conditioned Authorization (ECA)** for autonomous financial fraud response.

1. **Big-Data Calibrated ML Risk Engine (`safe_act/ml/`)**:
   - Real dataset: IEEE-CIS Fraud Detection (Vesta Corporation), 590,540 transactions (`ledger` trust zone) + 144,233 device identity records (`device` trust zone), hosted in Google BigQuery (`safe_act.vesta_transactions`, `safe_act.vesta_identity`) with local DuckDB/Parquet parity.
   - Strictly chronological 60% Train (354,324) / 20% Validation (118,108) / 20% Unseen Future Test (118,108) split ordered by `TransactionDT`.
   - Benchmarks Logistic Regression, Random Forest, XGBoost, and LightGBM with Isotonic Probability Calibration fitted strictly on Validation.

2. **Tier 1 — Zero-Trust Multi-Agent Service (`safe_act/agents/`, Cloud Run `safe-act-agent`)**:
   - Built on Google ADK (`ParallelAgent` -> `SequentialAgent`) using `gemini-4-hydrogen` (and `gemini-3.5-flash-lite` for baseline evals).
   - `Ledger-Analyst` reads ONLY structured ledger history + calibrated ML score (never touches untrusted remarks — structurally immune to prompt injection).
   - `Device-Context` reads device fingerprints + untrusted payment remark (quarantined blast radius; cannot forge ledger digests).
   - `Response-Coordinator` synthesizes both reports into a structured `propose_action` citing SHA-256 evidence digests from both zones.
   - Holds ZERO Ed25519 signing keys, ZERO PayPal credentials, and ZERO Firestore write permissions.

3. **Tier 2 — Cryptographic Control Plane (`safe_act/gateway/`, Cloud Run `safe-act-control`)**:
   - Integrates the disclosed, tested 14-check ECA core (`safe_act/core/eca_core.py`, `digest.py`, `eventtypes.py`, `stats.py` reused from PE-AIRE Live).
   - Signs short-lived Ed25519 Response Capabilities (keys in Secret Manager) and re-validates all 14 execution-time invariants against live Firestore Native state (drift D1–D8, X1 cross-zone corroboration, atomic single-use, human approval, customer "This was me" contradiction) before calling real PayPal Sandbox Orders v2 (`AUTHORIZE`/`VOID`/`CAPTURE`).
   - Appends every decision to a tamper-evident hash-chained `audit_log` in Firestore and emits structured JSON logs to Cloud Logging.

4. **Public Zero-Login Judge Dashboard (`safe_act/ui/`, Cloud Run `safe-act-dashboard`)**:
   - Runs three live real-Vesta demos (Real Fraud Hold, Prompt-Injection Containment R1, Stale-Authority Refusal T1->T2->T3 with B3 vs Full ECA toggle), displays Gemini tool transcripts, verifies the audit hash chain, and renders the 590k ML & IEEE evaluation results.
