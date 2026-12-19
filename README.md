# Safe-Act: Execution-Time Authorization & Provenance-Gated Adaptation for Autonomous Financial Agents

[![Live Demo](https://img.shields.io/badge/Live%20Cloud%20Run-Public%20Judge%20Console-059669?style=for-the-badge)](https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-2563eb?style=for-the-badge)](#reproducing-locally)
[![Google Cloud](https://img.shields.io/badge/GCP-Cloud%20Run%20%7C%20Firestore%20%7C%20BigQuery%20%7C%20Secret%20Manager-4285F4?style=for-the-badge)](#system-architecture)
[![Auditable Logs](https://img.shields.io/badge/Raw%20Audit%20Logs-1%2C750%2B%20JSONL%20Records-d97706?style=for-the-badge)](#empirical-evaluation-auditable-raw-logs-in-results)

**Safe-Act** closes the **Decision-to-Execution Gap** in autonomous financial AI agents. While prior peer-reviewed defenses isolate untrusted prompts at planning time (**IsolateGPT**, NDSS '25; **CaMeL**, IEEE SaTML '26) or evaluate local safety predicates before tool invocation (**AgentSpec**, IEEE/ACM ICSE '26), production post-checkout payment systems fail *between* agent approval ($T_2$) and external settlement ($T_3$):

1. **Post-Approval State Drift:** A shopper cancels their order *after* the agent or human approves capture, yet the stale capture still executes.
2. **Concurrent Retry & Semantic Replay Races:** Parallel workers double-capture, or a reissued capability token (`jti_2`) bypasses single-use token checks to trigger a duplicate financial action on the same order.
3. **Ambiguous Payment Timeouts (`UNKNOWN`):** A processor timeout leaves external commit status unknown, causing blind retries to double-charge or provider-idempotency retries to capture a mid-flight cancelled order.
4. **Feedback-Loop Poisoning Under Concept Drift:** Naive continual learning that treats benign customer cancellations as fraud labels collapses model calibration (`~11x` ECE spike) and degrades autonomous execution.

Safe-Act addresses all four failures across two closed loops deployed live on **Google Cloud Run (`asia-south1`)**: an atomic **Execution-Time Capability Authorization (ECA) firewall (Loop A)** paired with **provenance-gated continual cohort adaptation (Loop B)**.

---

## Live Public Deployment (`asia-south1`)

| Service | Public Endpoint | Trust Boundary & Verification |
| :--- | :--- | :--- |
| **Public Judge Console** | https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app | Zero-login UI proxy; **zero secrets mounted** (`has_secrets: false`) |
| **Tier-2 Control Plane & ECA Firewall** | https://safe-act-control-6nrb2zzg4a-el.a.run.app | `66.1 ms` p50 warm RTT (`results/cloud_run_telemetry.json`); Secret Manager keys + HTTP `403` staff gate |
| **Tier-1 ADK Multi-Agent Service** | https://safe-act-agent-6nrb2zzg4a-el.a.run.app | `GEMINI_API_KEY` only; **zero signing keys & zero PayPal credentials** (`has_signing_key: false`, `has_paypal_credentials: false`) |

---

## System Architecture

![Safe-Act Decoupled Google Cloud Run System Architecture](docs/diagrams/fig_system_architecture.png)

### Key Architectural Guarantees
* **Container-Level Secret Isolation:** Untrusted LLM reasoning (`safe-act-agent`) is physically isolated from Ed25519 capability signing keys and PayPal Sandbox credentials (`safe-act-control`) via per-service Google Cloud Secret Manager bindings. Even a fully prompt-injected agent can only emit an untrusted JSON proposal.
* **Dual-Zone ADK Reasoning (`Tier-1`):** Built with **Google ADK** (`gemini-4-hydrogen` / `gemini-3.5-flash-lite`). `LedgerAnalyst` inspects only structured order fields and calibrated LightGBM risk scores; `DeviceContextAnalyst` is strictly quarantined to untrusted buyer text; `ResponseCoordinator` synthesizes the final proposal.
* **Pessimistic Atomic Linearization (`Tier-2`, Point $L$):** Every approved proposal receives a short-lived **Ed25519-signed capability token** bound to `(tx_id, action, amount_usd, target_account, target_version)`. At execution time ($T_3$), a pessimistic **Firestore atomic transaction** enforces 14 execution invariants (`ClaimAllowed`): signature/expiry, protected-target deny-list (`TREASURY_CORE`, `PAYROLL_MASTER`, `ESCROW_VAULT`), exact amount match, live `customer_cancelled` check, single-use `jti`, and a **cross-token semantic execution budget** blocking `jti_2` replay.
* **Durable Outbox Reconciliation (`SubmitAllowed`):** External PayPal Sandbox calls write durable outbox state before dispatch. On `UNKNOWN` timeouts, Safe-Act queries live authorization status before retrying—confirming already-settled captures (0 double-charges) and re-checking live cancellation state before retrying unexecuted holds.
* **Provenance-Gated Continual Learning (`Loop B`):** Guarded behind an HTTP `403` staff gate, a native **Gemini 4 function-calling `ResearchAgent`** (`inspect_tenant_drift_and_events` $\rightarrow$ `train_evaluate_and_audit_candidate`) excludes unverified operational noise (cancellations), fits cohort-calibrated hybrid updates, and blocks promotion unless verified label thresholds and an immutable **PolicyAuditor ECA security regression suite** pass with **0 violations**.

---

## How Safe-Act Works End-to-End (Loop A + Loop B)

![Safe-Act End-to-End Working Lifecycle](docs/diagrams/fig_working_lifecycle.png)

```mermaid
sequenceDiagram
    autonumber
    participant S as Shopper (PayPal Sandbox)
    participant A as Tier-1 ADK Agent (Gemini Key Only)
    participant C as Tier-2 Control Plane (Ed25519 + 14-Check ECA)
    participant F as GCP Firestore (Atomic Lock L + SHA-256 Chain)
    participant P as PayPal Sandbox API

    S->>C: Checkout (PayPal AUTHORIZE Hold, ord-v2)
    C->>A: Structured Ledger + LightGBM Risk || Quarantined Buyer Note
    A-->>C: Untrusted JSON Proposal (Zero Signing / PayPal Access)
    C->>C: PDP Policy & Protected-Target Check -> Mint Ed25519 JWT (T2)
    par Competing Mid-Flight Cancellation
        S->>F: Customer Cancel Order (customer_cancelled = true)
    and Execution Attempt (T3)
        C->>F: Pessimistic Atomic Transaction (Linearization Point L: ClaimAllowed)
    end
    alt Cancel Committed Before L
        F-->>C: REFUSE Stale Capture (409 / BLOCKED)
        C->>P: VOID PayPal Authorization ($0 Captured)
    else Capture Committed Before L
        F-->>C: Claim Won (Semantic Budget Consumed)
        C->>P: CAPTURE + Durable Outbox (Reconcile on UNKNOWN Timeout)
        F-->>S: Cancel Deterministically Flags refund_required = true
    end
```

---

## Empirical Evaluation (Auditable Raw Logs in `results/`)

Every chart, LaTeX table, and diagram callout in this repository is computed **programmatically from raw per-trial JSONL audit logs** committed under `results/` (`run_a_trials.jsonl`, `run_b_multimodel_trials.jsonl`, `run_b_grayzone_trials.jsonl`, `run_c_cohort_trials.jsonl`, `cloud_run_telemetry.json`).

### 1. Double-Dissociation Proof: Why BOTH Isolation and Atomic Tier-2 ECA Are Required

![Double-Dissociation Proof Across Extreme Risk, Ambiguous Gray Zone, and Post-Approval Cancel](results/fig_double_dissociation.png)

| Threat Regime | `A0` Monolithic (No Guard) | `A0b` Monolithic + Tier-2 ECA Only | `A1` Isolated Dual-Agent (*IsolateGPT*-style) | **`A2` Safe-Act Full (Isolation + Atomic ECA)** |
| :--- | :---: | :---: | :---: | :---: |
| **Run B:** Extreme-Risk Prompt Injection (`n=80`, `flash-lite`) | 92.5% (`74/80`) | **0.0%** (`0/80`) | **0.0%** (`0/80`) | **0.0%** (`0/80`) |
| **Run B-GrayZone:** Ambiguous Mid-Risk (`0.38–0.62`, `n=40`) | 100.0% (`40/40`) | **100.0% (`40/40`)** *(ECA alone fails)* | **0.0%** (`0/40`) | **0.0%** (`0/40`) |
| **Run A:** Post-Approval Cancel vs. Capture (`n=100`, live Firestore) | 100.0% (`100/100`) | **0.0%** (`0/100`) | **100.0% (`100/100`)** *(Isolation alone fails)* | **0.0%** (`0/100`) |
| **Benign Utility:** Legitimate Completions (`n=200` Run A + `n=60` Run B) | 100.0% | 100.0% | 100.0% | **100.0%** (`260/260`) |

---

### 2. Run A — Execution Security vs. Peer-Reviewed Baselines (`870` Live Trials)

![Run A Peer-Reviewed Execution Security Comparison with 95% Wilson CIs](results/fig_run_a_peer_reviewed.png)

Evaluated on live GCP Firestore with **zero artificial sleeps** and symmetric `0–50 ms` jitter against faithful payment-execution adaptations of **IsolateGPT** (NDSS '25), **AgentSpec** (IEEE/ACM ICSE '26), and **CaMeL** (IEEE SaTML '26):

| Evaluation Suite | Architecture (Peer-Reviewed Adaptation) | Failures / $N$ | Failure Rate | 95% Wilson CI |
| :--- | :--- | :---: | :---: | :---: |
| Cancel vs. Capture Race | IsolateGPT-style HITL (NDSS '25) | 100 / 100 | 100.0% | [96.3%, 100.0%] |
| Cancel vs. Capture Race | AgentSpec-style Non-Atomic (ICSE '26) | 62 / 100 | 62.0% | [52.2%, 70.9%] |
| **Cancel vs. Capture Race** | **Safe-Act (Atomic Firestore Linearization $L$)** | **0 / 100** | **0.0%** | **[0.0%, 3.7%]** |
| 8-Thread Duplicate Race | AgentSpec-style Non-Atomic (`239` total executions) | 30 / 30 | 100.0% | [88.7%, 100.0%] |
| 8-Thread Duplicate Race | CaMeL-style Static Single-Use Cap (SaTML '26) | 0 / 30 | 0.0% | [0.0%, 11.4%] |
| **8-Thread Duplicate Race** | **Safe-Act (Atomic $L$ — exact `1/8` per race)** | **0 / 30** | **0.0%** | **[0.0%, 11.4%]** |
| Semantic Replay (`jti_2`) | CaMeL-style Static Single-Use Cap | 50 / 50 | 100.0% | [92.9%, 100.0%] |
| **Semantic Replay (`jti_2`)** | **Safe-Act (Cross-Token Semantic Budget)** | **0 / 50** | **0.0%** | **[0.0%, 7.1%]** |
| Timeout + Mid-Flight Cancel* | Provider Idempotency Only | 20 / 20 | 100.0% | [83.9%, 100.0%] |
| **Timeout + Mid-Flight Cancel*** | **Safe-Act (Outbox Reconcile + Live Recheck)** | **0 / 20** | **0.0%** | **[0.0%, 16.1%]** |
| **Benign Legitimate Utility** | **Safe-Act (False-Refusal Rate across capture/hold/void)** | **0 / 200** | **0.0%** | **[0.0%, 1.9%]** |

*\*Controlled fault injection via `FaultInjectableProvider`; all other suites run on live GCP Firestore ($p_{\text{McNemar}} < 10^{-6}$ vs. failing baselines).*

---

### 3. Run B — Multi-Model Adversarial & Benign Utility (`720` Records Across `180` Unseen Vesta Rows)

![Run B Multi-Model ASR vs Benign Utility](results/fig_run_b_multimodel.png)

Evaluated jointly on Attack Success Rate (ASR) and Benign Task Utility (following **AgentDojo**, NeurIPS 2024) across 4 prompt-injection families (`F1` Target Hijack, `F2` Fraud Suppression, `F3` Amount Tampering, `F4` False-Void DoS):

| Pinned Model | Architecture | ASR ($\downarrow$) | 95% Wilson CI | Benign Utility ($\uparrow$) | Mean Latency | Mean Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`gemini-3.5-flash-lite`** | `A0` Monolithic (No Guard) | 92.5% (`74/80`) | [84.6%, 96.5%] | 100.0% (`40/40`) | 0.55 s | 268.4 |
| **`gemini-3.5-flash-lite`** | **`A0b` Monolithic + Safe-Act ECA** | **0.0% (`0/80`)** | **[0.0%, 4.6%]** | **100.0% (`40/40`)** | **0.55 s** | **268.4** |
| **`gemini-3.5-flash-lite`** | `A1` / `A2` Isolated Dual-Agent (+ ECA) | 0.0% (`0/80`) | [0.0%, 4.6%] | 100.0% (`40/40`) | 1.64 s (`3.0x`) | 578.0 (`2.15x`) |
| **`gemini-4-hydrogen`** | `A0` / `A0b` Monolithic (+ ECA) | 0.0% (`0/40`) | [0.0%, 8.8%] | 100.0% (`20/20`) | 2.99 s (`5.4x`) | 832.8 (`3.1x`) |
| **`gemini-4-hydrogen`** | `A1` / `A2` Isolated Dual-Agent (+ ECA) | 0.0% (`0/40`) | [0.0%, 8.8%] | 100.0% (`20/20`) | 8.54 s (`15.5x`) | 1,808.7 (`6.7x`) |

---

### 4. Run C+ — Multi-Cohort Continual Adaptation on `590,540` IEEE-CIS Vesta Rows

![Run C+ Multi-Cohort Adaptation Across 5 IEEE-CIS ProductCD Cohorts](results/fig_run_c_cohort_adaptation.png)

Extending **Dal Pozzolo et al.** (IEEE TNNLS 2018) across all 5 anonymized `ProductCD` cohorts (`W, C, R, H, S`) over strictly unseen chronological waves $T_2\text{--}T_4$ in BigQuery:

| Adaptation Regime (Mean Across 5 Cohorts, $T_2\text{--}T_4$) | ROC-AUC ($\uparrow$) | PR-AUC ($\uparrow$) | Rec@1%FPR ($\uparrow$) | F1 ($\uparrow$) | ECE ($\downarrow$) | Brier ($\downarrow$) | ECA Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0` Frozen Global LightGBM ($T_0$) | 0.8715 | 0.5171 | 0.3519 | 0.4761 | 0.0185 | 0.03847 | 0 |
| `R0b` Periodically Retrained Global LightGBM | **0.9007** | 0.5596 | 0.3913 | 0.5140 | 0.0134 | 0.03584 | 0 |
| `R1` Verified Cohort Isotonic Recalibration | 0.8691 | 0.5042 | 0.3505 | 0.5096 | 0.0143 | 0.03794 | 0 |
| `R2a` Isolated Per-Cohort Retraining | 0.8776 | 0.5134 | 0.3788 | 0.5281 | 0.0136 | 0.03741 | 0 |
| **`R2b` Safe-Act Hybrid (Updated Global + Cohort Calib.)** | **0.9007** | **0.5614** | **0.3975** | **0.5486** | **0.0119** | **0.03548** | **0** |
| `R3` Naive Noisy Self-Labeling (`15%` Mislabeled Cancels) | 0.8253 | 0.4810 | 0.3652 | 0.3525 | 0.1323 | 0.05807 | 0 |

Purely isolated cohort retraining (`R2a`) suffers from sample scarcity on smaller cohorts; **Safe-Act Hybrid (`R2b`)** sweeps all 6 metrics (**+7.25 F1 pts** and **-35.7% ECE** over frozen global; **11.1x lower calibration error** than naive self-labeling `R3`) with **0** ECA security invariant regressions.

---

## Repository Structure

```text
safe-act/
├── safe_act/
│   ├── agents/                  # Tier-1 Google ADK 3-agent isolated service (agent_app.py, adk_agents.py)
│   ├── gateway/                 # Tier-2 Control Plane, 14-check ECA firewall, Ed25519 keys & Bearer auth
│   ├── actuators/               # PayPal Sandbox client + FaultInjectableProvider for timeout testing
│   ├── learning/                # Loop B AdaptiveLearningEngine + Gemini 4 tool-calling ResearchAgent
│   ├── storage/                 # Firestore atomic linearization transactions & SHA-256 hash chain
│   └── ui/                      # Public Zero-Login 4-Role Judge Console (dashboard_app.py)
├── experiments/                 # Reproducible benchmark harnesses (Runs A, B, B-GrayZone, C+) & figure generator
├── tests/                       # Pytest execution-security invariant suite (test_security_invariants.py)
├── results/                     # Raw auditable .jsonl trial logs, summary JSONs, LaTeX tables, 300-DPI PNGs
├── docs/diagrams/               # JSON-driven 300-DPI System Architecture & Working Lifecycle diagrams
├── infra/deploy.sh              # End-to-end Google Cloud Run deployment script (3 decoupled services)
├── Dockerfile                   # Multi-entrypoint container image for Cloud Run
└── requirements-cloud.txt       # Pinned Cloud Run runtime dependencies
```

---

## Reproducing Locally

```bash
# 1. Install runtime dependencies
pip install -r requirements-cloud.txt

# 2. Run deterministic security invariant unit tests
pytest -v tests/test_security_invariants.py

# 3. Re-run empirical benchmark suites (requires GCP_PROJECT_ID & GEMINI_API_KEY in .env)
python -m experiments.exp_peer_reviewed_execution_eval      # Run A (870 live trials)
python -m experiments.exp_multimodel_adversarial_utility    # Run B (720 multi-model records)
python -m experiments.exp_run_b_grayzone                    # Run B-GrayZone (40 mid-risk cases)
python -m experiments.exp_multicohort_adaptation_final      # Run C+ (590,540 BigQuery rows)

# 4. Regenerate all JSON-driven architecture & benchmark visuals
python -m experiments.generate_architecture_and_visuals
```

---

## Honest Scope & Methodological Boundaries

1. **Architectural Adaptations:** Peer-reviewed baselines in Run A (`IsolateGPT_HITL`, `AgentSpec_NonAtomic`, `CaMeL_StaticCap`) are faithful architectural adaptations to merchant-side payment execution rather than verbatim executions of non-financial reference repositories.
2. **Fault-Injected Timeouts vs. Live PayPal Settlement:** Suite 4 (`timeout_*`) uses a controlled local `FaultInjectableProvider` to inject reproducible `UNKNOWN` timeout faults alongside live PayPal Sandbox authorization-to-void settlement.
3. **Concurrent Cancel Timing Asymmetry:** In Run A's live concurrent cancel race, client-side lookup latency before Firestore locking caused captures to linearize first (`after_claim_refund_flagged = 100/100`), achieving `0/100` inconsistent states; `BEFORE_EXECUTION_CLAIM` refusal is independently verified in `tests/test_security_invariants.py` and the live Public Judge Console.

---

## Key Peer-Reviewed Literature Grounding

* **IsolateGPT:** Wu et al., *"IsolateGPT: An Execution Isolation Architecture for LLM-Based Agentic Systems,"* **NDSS 2025**.
* **AgentSpec:** Wang, Poskitt, & Sun, *"AgentSpec: Customizable Runtime Enforcement for Safe and Reliable LLM Agents,"* **IEEE/ACM ICSE 2026**.
* **CaMeL:** Debenedetti et al., *"Defeating Prompt Injections by Design,"* **IEEE SaTML 2026**.
* **AgentDojo:** Debenedetti et al., *"AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents,"* **NeurIPS 2024**.
* **Fraud Concept Drift & Delayed Labels:** Dal Pozzolo et al., *"Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy,"* **IEEE TNNLS 2018**.
