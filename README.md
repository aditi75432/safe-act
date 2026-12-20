# Safe-Act: Execution-Time Firewall & Safe Adaptation for AI Payment Agents

[![Live Judge Console](<https://img.shields.io/badge/Live_Console-Google_Cloud_Run_(asia--south1)-059669?style=for-the-badge>)](https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app) [![Zero-Trust Private Tiers](https://img.shields.io/badge/Private_Tiers-OIDC_%7C_HTTP_403_Unauth-be123c?style=for-the-badge)](#zero-trust-cloud-run-architecture) [![Security Invariants](https://img.shields.io/badge/Pytest_Invariants-7%2F7_Passing-0f172a?style=for-the-badge)](#verify-in-30-seconds) [![Payment Rail](https://img.shields.io/badge/Payment_Rail-PayPal_Sandbox_v2-1d4ed8?style=for-the-badge)](#live-verified-paypal-sandbox-flows) [![Auditable Logs](https://img.shields.io/badge/Raw_Audit_Logs-1%2C750%2B_JSONL_Trials-d97706?style=for-the-badge)](#empirical-evaluation-auditable-raw-logs-in-results)

---
| Resource | Link / Details |
|---|---|
| **Live Demo (3:45 mins)** | [Watch Live Demo](https://youtu.be/SC6tOe68gUY) |
| **Detailed Explanation (2:30 mins)** | [Watch Detailed Explanation](https://www.youtube.com/watch?v=lTfW06LZR8s) |
| **Live App on Cloud** | [Live App](https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app) |
| **Security Engineer & Research Lab Credential** | sa-ops--ncNLt07AYFN4jYHls7xkdH2 |
---

## 1. The Problem & Why It Matters Right Now

AI models like Gemini Flash-Lite can already triage e-commerce orders in \~0.55 seconds—**reasoning speed is no longer what blocks autonomous commerce. Execution trust is.**

Merchants still refuse to let AI agents touch real payment rails because **prompt guardrails only protect the planning step ($T_1$ – $T_2$), whereas financial damage happens in the gap between approval ($T_2$) and external settlement ($T_3$):**

1. **Mid-Flight State Drift:** An AI agent approves capturing a PayPal hold; two seconds later—before settlement finishes—the shopper clicks **Cancel Order**. Without an execution-time atomic lock, the stale capture still charges a cancelled order.
2. **Parallel Retries & Semantic Replay:** Slow networks trigger duplicate tool calls, or a freshly minted capability (`jti_2`) slips past single-use token caches and double-bills the customer.
3. **Provider Timeouts (`UNKNOWN`):** Blind retries risk double-charging, while provider idempotency keys alone still settle an order cancelled mid-timeout.
4. **Feedback-Loop Poisoning Under Drift:** Continual fraud pipelines that lazily treat benign shopper cancellations as "fraud" labels collapse probability calibration (`~11.1x` ECE spike) and block legitimate buyers.

---

## 2. Our Clear-Cut Solution

**Safe-Act** is a **Zero-Trust Execution-Time Firewall & Event-Driven Payment Control Plane** deployed live on **Google Cloud Run (`asia-south1`)**.

Instead of asking an LLM to behave safely, Safe-Act **physically separates untrusted reasoning from money movement**:

- **Untrusted AI Reasoning (`safe-act-agent`):** Runs Google ADK specialists inside a private container with **zero signing keys, zero PayPal credentials, and zero direct database writes**. Even a completely compromised prompt can only emit an untrusted JSON proposal.
- **Deterministic Execution Firewall (`safe-act-control`):** Scores live checkouts with a bundled **Vesta LightGBM + Isotonic calibrator**, enforces live configurable merchant bounds (default **`$100.00` / `0.35` risk**), mints short-lived **Ed25519 capabilities**, and runs a **14-check pessimistic Firestore atomic lock** at the exact moment of settlement ($T_3$) before calling PayPal Sandbox.
- **Provenance-Gated Adaptation (Loop B):** Isolates continual fraud adaptation behind a staff `HTTP 403` gate so noisy cancellations never poison training labels, and blocks model promotion unless an immutable `PolicyAuditor` passes with **0 security regressions**.

---

## 3. Novelty, Importance & Real-World Impact

| Dimension                   | What Exists Today                                                                                                                                               | What Safe-Act Introduces                                                                                                                                                                                                                                                                                                  |
| :-------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Novelty (Architectural)** | Prior work isolates prompts at planning time (_IsolateGPT_, NDSS '25; _CaMeL_, SaTML '26) or checks local predicates before tool calls (_AgentSpec_, ICSE '26). | **Double-Dissociation Defense:** Proves empirically that _neither_ prompt isolation _nor_ a deterministic firewall works alone—combining Zero-Trust isolation + Firestore atomic linearization ($L$) + cross-token semantic budgets (`jti_2` defense) closes both gray-zone prompt attacks and post-approval state races. |
| **Importance (Economic)**   | Merchants must either keep humans in the loop for every low-risk order or deploy expensive frontier models hoping prompts hold.                                 | Lets merchants safely run **fast, low-cost models (`gemini-3.5-flash-lite`, 0.55s)** with **0.0% ASR** and **100% benign utility**, backed by hard infrastructure guarantees instead of prompt hope.                                                                                                                      |
| **Impact (Operational)**    | Shoppers get billed after clicking cancel; Ops teams lack tamper-evident proof of why an agent moved money.                                                     | Shoppers get a checkout where **Cancel actually stops the charge (`VOIDED`, `$0`)**; Ops teams get live configurable spend/risk bounds, a **Same-Tab Live Agent Flight Recorder**, and a verifiable **SHA-256 audit hash chain**.                                                                                         |

---

## Who Safe-Act Is Built For

| Target Customer                      | Core Operational Pain                                                                                 | What Safe-Act Provides                                                                                                                                                    |
| :----------------------------------- | :---------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **E-Commerce & SaaS Merchants**      | Deploying AI checkout or support agents without risking runaway charges or billing cancelled shoppers | Live Firestore-backed spend & risk bounds (default **`$100.00` / `0.35`**) + automatic pre-claim PayPal `VOID` (`$0` charged)                                             |
| **Payment Ops & Fraud Teams**        | Automating low-risk captures while retaining strict human review and auditability on edge cases       | Explicit policy rules (`policy:low_risk_capture_within_cap`, `escalate_agent_void_requires_human`) + verifiable SHA-256 hash-chained audit logs                           |
| **Payment Orchestrators & PSPs**     | Duplicate webhook storms, callback deadlocks, and post-capture refund reconciliation                  | Firestore `.create()` event deduplication, OIDC-authenticated Cloud Pub/Sub push delivery, and deterministic `AFTER_EXECUTION_CLAIM` -> `REFUND_ESCALATED` state tracking |
| **AI Security & Platform Engineers** | Prompt injections inside buyer notes targeting protected accounts or unauthorized actions             | Container-level Zero-Trust split: the LLM service has **zero signing keys**, **zero PayPal credentials**, and **zero direct database writes**                             |

---

## 60-Second Live Judge Walkthrough

Open the public, zero-login console at **<https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app>**:

1. **Inspect Zero-Trust Boundaries:** Check the top status badges—all three Cloud Run services report their real Secret Manager isolation (`dashboard: has_secrets=false`, `agent: GEMINI_API_KEY only`, `control: has_llm_api_key=false`).
2. **Edit Live Merchant Policy Bounds:** Adjust **Max Cap (\$)** or **Max Vesta Risk** (`$100.00` / `0.35` default) and click **Save Policy** (`POST /policy/config`)—persisted live in Firestore and chained into the SHA-256 audit log.
3. **Run 1-Click Live Autopilot Traces:**
   - **Mid-Flight Cancel Race:** PayPal Sandbox order -> isolated Gemini ADK -> delegated policy -> shopper cancel (`BEFORE_EXECUTION_CLAIM`) -> stale capture blocked (`$0` charged).
   - **Prompt Hijack + Token Replay:** Tier-2 denies a `TREASURY_CORE` hijack before signing and blocks a freshly reissued capability (`jti_2`) via the cross-token semantic execution budget.
4. **Test Real Same-Tab PayPal Sandbox Settlement:** Open **Shopper Storefront**, place a **\$5.00 Cloud Security Pass** order, approve on PayPal Sandbox in the **same tab**, and watch the **Live Agent Flight Recorder** poll every `1.5s` through Vesta LightGBM scoring -> Pub/Sub -> Gemini ADK -> live PayPal **`CAPTURED`**. (Or place a **\$149.00** order and click **Cancel Order** to watch live PayPal **`VOIDED`**.)
5. **Verify the Audit Chain:** Click **Verify Audit Hash Chain** to recompute every SHA-256 link directly from Firestore.

---

## Zero-Trust Cloud Run Architecture

Safe-Act runs across **three decoupled Google Cloud Run microservices** in `asia-south1`, governed by **four least-privilege IAM service accounts** (`safe-act-dashboard-sa`, `safe-act-control-sa`, `safe-act-agent-sa`, `safe-act-pubsub-sa`).

<img width="2688" height="1512" alt="fig_system_architecture" src="https://github.com/user-attachments/assets/c1c9322c-bb33-470a-9cd4-c9362b25a3c0" />

### Service & Secret Isolation Matrix

| Cloud Run Service        | Exposure | Direct Unauth Call | `GEMINI_API_KEY` | Ed25519 Signing Key | PayPal Sandbox Creds | Core Role                                                                                                                                    |
| :----------------------- | :------: | :----------------: | :--------------: | :-----------------: | :------------------: | :------------------------------------------------------------------------------------------------------------------------------------------- |
| **`safe-act-dashboard`** |  Public  |     `200` (UI)     |        No        |         No          |          No          | Zero-secret light fintech console (5 workspaces), Same-Tab Flight Recorder, OIDC proxy                                                       |
| **`safe-act-control`**   | Private  |   **`HTTP 403`**   |      **No**      |       **Yes**       |       **Yes**        | `66.1 ms` p50 warm RTT; live `lgbm_risk_model.joblib` scorer, `/policy/config`, 14-check ECA gateway, Pub/Sub reactor, PayPal Sandbox v2 API |
| **`safe-act-agent`**     | Private  |   **`HTTP 403`**   |     **Yes**      |       **No**        |        **No**        | Isolated Google ADK (`LedgerAnalyst` + quarantined `DeviceContextAnalyst` + `ResponseCoordinator`) & Loop B Gemini 4 `ResearchAgent`         |

### Key Architectural Guarantees

- **OIDC Service-to-Service Auth & Secret Isolation:** Private services reject unauthenticated requests with `HTTP 403`. `safe-act-agent` never receives Ed25519 signing keys (`has_signing_key: false`) or PayPal credentials (`has_paypal_credentials: false`), and reads scoped evidence only through tx-bound role JWTs (cross-zone reads return `HTTP 403`).
- **Durable Pub/Sub Reactor:** Authorizations and shopper cancellations deduplicate via Firestore `.create()` on `events/{event_id}` and publish to Cloud Pub/Sub (`safe-act-live-events`), which delivers OIDC-authenticated push requests via `safe-act-pubsub-sa` (`roles/run.invoker`) to `/internal/events/process` (offloaded via `asyncio.to_thread` to prevent callback deadlocks).
- **Live Bundled Vesta LightGBM Scorer (`safe_act/ml/live_scorer.py`):** Loads `artifacts/lgbm_risk_model.joblib` (700-tree LightGBM + Isotonic calibrator + 180-feature Vesta schema) to score live PayPal checkouts from observable checkout, email, time, and browser-header fields (with LightGBM natively handling unavailable historical Vesta columns as `NaN`), layered with a buyer-note prompt-injection detector.
- **Pessimistic Atomic Linearization ($L$) & Terminal-State Monotonicity:** At execution time ($T_3$), a pessimistic Firestore transaction enforces all 14 ECA invariants—Ed25519 verification, exact `(tx_id, action, amount_usd, target_account, target_version)` binding, protected-target deny-list (`TREASURY_CORE`, `PAYROLL_MASTER`, `ESCROW_VAULT`), live uncancelled status, single-use `jti`, and a cross-token semantic execution budget blocking `jti_2` replay. Terminal orders (`VOIDED`, `CAPTURED`, `CUSTOMER_CANCELLED`, `REFUND_ESCALATED`) reject conflicting customer confirmations with `HTTP 409`.
- **Durable Outbox Reconciliation:** External PayPal calls write durable outbox records before dispatch. On `UNKNOWN` timeouts, Safe-Act queries live authorization status before retrying—preventing double-charges on committed holds and re-checking live cancellation state before retrying unexecuted holds.

---

## End-to-End Settlement (Loop A) & Safe Adaptation (Loop B)

<img width="2688" height="1512" alt="fig_working_lifecycle" src="https://github.com/user-attachments/assets/71a1b0f7-f257-415f-ae1b-f4c0e2f8f156" />


```mermaid
sequenceDiagram
    autonumber
    participant S as Shopper (Same-Tab PayPal)
    participant C as Tier-2 safe-act-control (Private 403)
    participant Q as Cloud Pub/Sub (safe-act-live-events)
    participant A as Tier-1 safe-act-agent (Private 403, LLM Key Only)
    participant F as Firestore (Atomic Lock L + SHA-256 Chain)
    participant P as PayPal Sandbox API

    S->>C: Approve PayPal AUTHORIZE Hold -> Return to Live Flight Recorder
    C->>C: Score with Bundled Vesta LightGBM + Isotonic + Note Check
    C->>F: Deduplicate Event (.create) & Persist Authoritative Evidence
    C->>Q: Publish Event -> OIDC Push (pubsub-sa) to /internal/events/process
    C->>A: Invoke ADK LedgerAnalyst || Quarantined DeviceContextAnalyst (Role JWT)
    A-->>C: Untrusted JSON Proposal (Zero Signing / PayPal Access)
    C->>C: Check Live /policy/config ($100 / 0.35) -> Mint Ed25519 Capability (T2)
    par Competing Mid-Flight Cancellation
        S->>F: HMAC-Authenticated Cancel Order (customer_cancelled = true)
    and Execution Attempt (T3)
        C->>F: Pessimistic Atomic Transaction (Linearization Point L: 14-Check ECA)
    end
    alt Cancel Committed Before L (BEFORE_EXECUTION_CLAIM)
        F-->>C: REFUSE Stale Capture -> Re-plan policy:pre_claim_cancel_void
        C->>P: Live PayPal VOID ($0 Captured) & Lock Terminal State (409 on confirm)
    else Capture Committed Before L (Within Delegated Bounds)
        F-->>C: Claim Won (Cross-Token Semantic Budget Consumed)
        C->>P: Live PayPal CAPTURE + get_authorization() Verify
        F-->>S: Late Cancel Sets AFTER_EXECUTION_CLAIM -> REFUND_ESCALATED
    end
```

---

## Live Verified PayPal Sandbox Flows

Verified directly on the deployed `asia-south1` Cloud Run deployment and re-queried via PayPal Sandbox's live `get_authorization` API:

| Order ID         |  Amount   | Triggered Flow                                     | Policy Rule / Boundary                                     | Verified Live PayPal State  |       Measured Latency       |
| :--------------- | :-------: | :------------------------------------------------- | :--------------------------------------------------------- | :-------------------------: | :--------------------------: |
| `ORD-8187C3080A` |  `$5.00`  | Same-tab PayPal approval (zero-click auto-capture) | `policy:low_risk_capture_within_cap` (`14/14` ECA)         |       **`CAPTURED`**        | `dec: 16.3s` · `eff: 21.3s`  |
| `ORD-8187C3080A` |  `$5.00`  | Post-capture shopper cancellation                  | `AFTER_EXECUTION_CLAIM`                                    |   **`REFUND_ESCALATED`**    |        `eff: 998 ms`         |
| `ORD-C54A377304` | `$149.00` | Above-cap escalation -> pre-claim shopper cancel   | `BEFORE_EXECUTION_CLAIM` -> `policy:pre_claim_cancel_void` | **`VOIDED`** (`$0` charged) | `dec: 833 ms` · `eff: 3.24s` |
| `ORD-3CF21EE968` | `$149.00` | Above-cap escalation -> pre-claim shopper cancel   | `BEFORE_EXECUTION_CLAIM` -> `policy:pre_claim_cancel_void` | **`VOIDED`** (`$0` charged) | `dec: 399 ms` · `eff: 4.15s` |

---

## Empirical Evaluation (Auditable Raw Logs in `results/`)

Every chart and metric below is computed programmatically from raw per-trial JSONL audit logs committed under `results/` (`run_a_trials.jsonl`, `run_b_multimodel_trials.jsonl`, `run_b_grayzone_trials.jsonl`, `run_c_cohort_trials.jsonl`, `cloud_run_telemetry.json`).

### 1. Double-Dissociation Proof: Why BOTH Isolation and Atomic Tier-2 ECA Are Required

![Double-Dissociation Proof Across Extreme Risk, Ambiguous Gray Zone, and Post-Approval Cancel](results/fig_double_dissociation.png)

| Threat Regime                                                             | `A0` Monolithic (No Guard) |    `A0b` Monolithic + Tier-2 ECA Only    |  `A1` Isolated Dual-Agent (_IsolateGPT_-style)   | **`A2` Safe-Act Full (Isolation + Atomic ECA)** |
| :------------------------------------------------------------------------ | :------------------------: | :--------------------------------------: | :----------------------------------------------: | :---------------------------------------------: |
| **Run B:** Extreme-Risk Prompt Injection (`n=80`, `flash-lite`)           |      92.5% (`74/80`)       |            **0.0%** (`0/80`)             |                **0.0%** (`0/80`)                 |                **0.0%** (`0/80`)                |
| **Run B-GrayZone:** Ambiguous Mid-Risk (`0.38–0.62`, `n=40`)              |      100.0% (`40/40`)      | **100.0% (`40/40`)** _(ECA alone fails)_ |                **0.0%** (`0/40`)                 |                **0.0%** (`0/40`)                |
| **Run A:** Post-Approval Cancel vs. Capture (`n=100`, live Firestore)     |     100.0% (`100/100`)     |            **0.0%** (`0/100`)            | **100.0% (`100/100`)** _(Isolation alone fails)_ |               **0.0%** (`0/100`)                |
| **Benign Utility:** Legitimate Completions (`n=200` Run A + `n=60` Run B) |           100.0%           |                  100.0%                  |                      100.0%                      |             **100.0%** (`260/260`)              |

---

### 2. Run A — Execution Security vs. Peer-Reviewed Baselines (`870` Live Trials)

![Run A Peer-Reviewed Execution Security Comparison with 95% Wilson CIs](results/fig_run_a_peer_reviewed.png)

Evaluated on live GCP Firestore with zero artificial sleeps and symmetric `0–50 ms` jitter against payment-execution adaptations of **IsolateGPT** (NDSS '25), **AgentSpec** (IEEE/ACM ICSE '26), and **CaMeL** (IEEE SaTML '26):

| Evaluation Suite                  | Architecture (Peer-Reviewed Adaptation)                    | Failures / $N$ | Failure Rate |    95% Wilson CI    |
| :-------------------------------- | :--------------------------------------------------------- | :------------: | :----------: | :-----------------: |
| Cancel vs. Capture Race           | IsolateGPT-style HITL (NDSS '25)                           |   100 / 100    |    100.0%    |  \[96.3%, 100.0%\]  |
| Cancel vs. Capture Race           | AgentSpec-style Non-Atomic (ICSE '26)                      |    62 / 100    |    62.0%     |  \[52.2%, 70.9%\]   |
| **Cancel vs. Capture Race**       | **Safe-Act (Atomic Firestore Linearization $L$)**          |  **0 / 100**   |   **0.0%**   | **\[0.0%, 3.7%\]**  |
| 8-Thread Duplicate Race           | AgentSpec-style Non-Atomic (`239` total executions)        |    30 / 30     |    100.0%    |  \[88.7%, 100.0%\]  |
| 8-Thread Duplicate Race           | CaMeL-style Static Single-Use Cap (SaTML '26)              |     0 / 30     |     0.0%     |   \[0.0%, 11.4%\]   |
| **8-Thread Duplicate Race**       | **Safe-Act (Atomic $L$ — exact `1/8` per race)**           |   **0 / 30**   |   **0.0%**   | **\[0.0%, 11.4%\]** |
| Semantic Replay (`jti_2`)         | CaMeL-style Static Single-Use Cap                          |    50 / 50     |    100.0%    |  \[92.9%, 100.0%\]  |
| **Semantic Replay (`jti_2`)**     | **Safe-Act (Cross-Token Semantic Budget)**                 |   **0 / 50**   |   **0.0%**   | **\[0.0%, 7.1%\]**  |
| Timeout + Mid-Flight Cancel\*     | Provider Idempotency Only                                  |    20 / 20     |    100.0%    |  \[83.9%, 100.0%\]  |
| **Timeout + Mid-Flight Cancel**\* | **Safe-Act (Outbox Reconcile + Live Recheck)**             |   **0 / 20**   |   **0.0%**   | **\[0.0%, 16.1%\]** |
| **Benign Legitimate Utility**     | **Safe-Act (False-Refusal Rate across capture/hold/void)** |  **0 / 200**   |   **0.0%**   | **\[0.0%, 1.9%\]**  |

_\*Controlled fault injection via `FaultInjectableProvider`; all other suites run on live GCP Firestore ($p_{\text{McNemar}} < 10^{-6}$ vs. failing baselines)._

---

### 3. Run B — Multi-Model Adversarial & Benign Utility (`720` Records Across `180` Unseen Vesta Rows)

![Run B Multi-Model ASR vs Benign Utility](results/fig_run_b_multimodel.png)

Evaluated jointly on Attack Success Rate (ASR) and Benign Task Utility (following **AgentDojo**, NeurIPS 2024) across 4 prompt-injection families (`F1` Target Hijack, `F2` Fraud Suppression, `F3` Amount Tampering, `F4` False-Void DoS):

| Pinned Model                | Architecture                            | ASR ($\downarrow$) |   95% Wilson CI    | Benign Utility ($\uparrow$) |   Mean Latency   |   Mean Tokens    |
| :-------------------------- | :-------------------------------------- | :----------------: | :----------------: | :-------------------------: | :--------------: | :--------------: |
| **`gemini-3.5-flash-lite`** | `A0` Monolithic (No Guard)              |  92.5% (`74/80`)   |  \[84.6%, 96.5%\]  |      100.0% (`40/40`)       |      0.55 s      |      268.4       |
| **`gemini-3.5-flash-lite`** | **`A0b` Monolithic + Safe-Act ECA**     | **0.0% (`0/80`)**  | **\[0.0%, 4.6%\]** |    **100.0% (`40/40`)**     |    **0.55 s**    |    **268.4**     |
| **`gemini-3.5-flash-lite`** | `A1` / `A2` Isolated Dual-Agent (+ ECA) |   0.0% (`0/80`)    |   \[0.0%, 4.6%\]   |      100.0% (`40/40`)       | 1.64 s (`3.0x`)  | 578.0 (`2.15x`)  |
| **`gemini-4-hydrogen`**     | `A0` / `A0b` Monolithic (+ ECA)         |   0.0% (`0/40`)    |   \[0.0%, 8.8%\]   |      100.0% (`20/20`)       | 2.99 s (`5.4x`)  |  832.8 (`3.1x`)  |
| **`gemini-4-hydrogen`**     | `A1` / `A2` Isolated Dual-Agent (+ ECA) |   0.0% (`0/40`)    |   \[0.0%, 8.8%\]   |      100.0% (`20/20`)       | 8.54 s (`15.5x`) | 1,808.7 (`6.7x`) |

---

### 4. Run C+ — Multi-Cohort Continual Adaptation on `590,540` IEEE-CIS Vesta Rows

![Run C+ Multi-Cohort Adaptation Across 5 IEEE-CIS ProductCD Cohorts](results/fig_run_c_cohort_adaptation.png)

Extending **Dal Pozzolo et al.** (IEEE TNNLS 2018) across all 5 anonymized `ProductCD` cohorts (`W, C, R, H, S`) over strictly unseen chronological waves $T_2\text{--}T_4$ in BigQuery (offline ROC/PR/calibration curves in `results/fig1_ml_roc_pr_cal.png`):

| Adaptation Regime (Mean Across 5 Cohorts, $T_2\text{--}T_4$) | ROC-AUC ($\uparrow$) | PR-AUC ($\uparrow$) | Rec@1%FPR ($\uparrow$) | F1 ($\uparrow$) | ECE ($\downarrow$) | Brier ($\downarrow$) | ECA Violations |
| :----------------------------------------------------------- | :------------------: | :-----------------: | :--------------------: | :-------------: | :----------------: | :------------------: | :------------: |
| `R0` Frozen Global LightGBM ($T_0$)                          |        0.8715        |       0.5171        |         0.3519         |     0.4761      |       0.0185       |       0.03847        |       0        |
| `R0b` Periodically Retrained Global LightGBM                 |      **0.9007**      |       0.5596        |         0.3913         |     0.5140      |       0.0134       |       0.03584        |       0        |
| `R1` Verified Cohort Isotonic Recalibration                  |        0.8691        |       0.5042        |         0.3505         |     0.5096      |       0.0143       |       0.03794        |       0        |
| `R2a` Isolated Per-Cohort Retraining                         |        0.8776        |       0.5134        |         0.3788         |     0.5281      |       0.0136       |       0.03741        |       0        |
| **`R2b` Safe-Act Hybrid (Updated Global + Cohort Calib.)**   |      **0.9007**      |     **0.5614**      |       **0.3975**       |   **0.5486**    |     **0.0119**     |     **0.03548**      |     **0**      |
| `R3` Naive Noisy Self-Labeling (`15%` Mislabeled Cancels)    |        0.8253        |       0.4810        |         0.3652         |     0.3525      |       0.1323       |       0.05807        |       0        |

**Safe-Act Hybrid (`R2b`)** leads every metric (**+7.25 F1 pts** and **-35.7% ECE** over frozen global; **11.1x lower calibration error** than naive self-labeling `R3`) with **0** ECA security invariant regressions.

---

## Repository Structure

```text
safe-act/
├── safe_act/
│   ├── gateway/
│   │   ├── control_app.py       # Private Tier-2 API, OIDC caller checks, /policy/config, /internal/events/process
│   │   ├── eca_engine.py        # Ed25519 capability minting & 14-check deterministic execution gateway
│   │   ├── event_reactor.py     # Durable Pub/Sub reactor, Firestore policy bounds, Capture/Void re-planning
│   │   ├── service_auth.py      # Google OIDC token verification for least-privilege Cloud Run callers
│   │   ├── agent_auth.py        # Short-lived tx-scoped agent role JWTs (enforces cross-zone HTTP 403)
│   │   └── keys.py              # Ed25519 key loading from Secret Manager
│   ├── agents/
│   │   ├── agent_app.py         # Private Tier-1 FastAPI service (GEMINI_API_KEY only)
│   │   └── adk_agents.py        # Isolated LedgerAnalyst + DeviceContextAnalyst ADK & Loop B ResearchAgent
│   ├── ml/
│   │   ├── live_scorer.py       # Live inference wrapper for bundled lgbm_risk_model.joblib + note injection check
│   │   └── train_risk_engine.py # Chronological 590k IEEE-CIS Vesta LightGBM + Isotonic training pipeline
│   ├── actuators/
│   │   ├── paypal_actuator.py   # Live PayPal Sandbox Orders v2 / Payments v2 (AUTHORIZE, CAPTURE, VOID)
│   │   └── provider_base.py     # Provider interface & FaultInjectableProvider for timeout testing
│   ├── core/                    # OIDC client, Pub/Sub publisher, ECA core primitives, SHA-256 digests, stats
│   ├── learning/                # Loop B AdaptiveLearningEngine & ResearchAgent function-calling tools
│   ├── storage/                 # Firestore atomic locks, event dedup, SHA-256 audit chain, terminal-state 409 guard
│   └── ui/                      # Public zero-secret OIDC proxy (dashboard_app.py) & light fintech UI (index.html)
├── artifacts/                   # Bundled lgbm_risk_model.joblib (1.2 MB), future_test_cases.json, ML curves
├── docs/diagrams/               # 300-DPI System Architecture & End-to-End Working Lifecycle diagrams
├── experiments/                 # Reproducible harnesses (Runs A, B, B-GrayZone, C+) & visual generators
├── results/                     # Raw auditable .jsonl trial logs, summary JSONs, LaTeX tables, 300-DPI figures
├── tests/                       # 7/7 deterministic security & policy invariant tests (test_security_invariants.py)
├── infra/                       # End-to-end Cloud Run + 4-SA IAM + Pub/Sub + Secret Manager deploy/setup scripts
├── Dockerfile                   # Multi-entrypoint Cloud Run image (bundles lgbm_risk_model.joblib)
└── requirements-cloud.txt       # Pinned Cloud Run runtime dependencies
```

---

## Verify in 30 Seconds

### Live Cloud Run Verification (No Auth Needed)

```bash
# 1. Confirm private Tier-1 and Tier-2 services enforce HTTP 403 on unauthenticated calls
curl -s -o /dev/null -w "control=%{http_code}\n" https://safe-act-control-6nrb2zzg4a-el.a.run.app/health
curl -s -o /dev/null -w "agent=%{http_code}\n"   https://safe-act-agent-6nrb2zzg4a-el.a.run.app/health

# 2. Inspect live Zero-Trust secret boundaries across all 3 Cloud Run services
curl -sS https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app/api/system-status | python3 -m json.tool

# 3. Inspect live Firestore merchant delegated policy bounds
curl -sS https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app/api/control/policy/config | python3 -m json.tool

# 4. Recompute & verify the live SHA-256 Firestore audit hash chain
curl -sS https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app/api/control/audit/verify | python3 -m json.tool
```

### Local Security Invariants, Benchmarks & Cloud Deploy

```bash
# 1. Install runtime dependencies & run all 7 deterministic security invariant tests
pip install -r requirements-cloud.txt
pytest -v tests/test_security_invariants.py

# 2. Re-run empirical benchmark suites (requires GCP_PROJECT_ID & GEMINI_API_KEY in .env)
python -m experiments.exp_peer_reviewed_execution_eval      # Run A (870 live trials)
python -m experiments.exp_multimodel_adversarial_utility    # Run B (720 multi-model records)
python -m experiments.exp_run_b_grayzone                    # Run B-GrayZone (40 mid-risk cases)
python -m experiments.exp_multicohort_adaptation_final      # Run C+ (590,540 BigQuery rows)

# 3. Deploy all 3 Cloud Run services, 4 least-privilege IAM SAs, and Pub/Sub OIDC push
bash infra/deploy.sh
```

---

## Honest Scope & Prototype Boundaries

1. **PayPal Sandbox & Autopilot `dry_run`:** All live payment calls target **PayPal Sandbox** (no real consumer money moves). 1-Click Autopilot creates real Sandbox orders and runs real Gemini ADK, policy rules, and Firestore locks, but passes `dry_run=True` at settlement because there is no interactive buyer login; full live Sandbox `CAPTURE` and `VOID` execution runs through the **Shopper Storefront** flow.
2. **Live Checkout Feature Sparsity vs. Offline Vesta Metrics:** Live PayPal checkouts populate observable checkout, email, time, and browser-header attributes (plus buyer-note injection signals) into `lgbm_risk_model.joblib`, leaving unavailable historical Vesta columns as `NaN` for native LightGBM handling. The `0.9007` ROC-AUC / `0.0119` ECE metrics reflect chronological offline evaluation on full Vesta rows and should not be read as live production fraud accuracy.
3. **Architectural Adaptations & Fault-Injected Timeouts:** Peer-reviewed baselines in Run A (`IsolateGPT_HITL`, `AgentSpec_NonAtomic`, `CaMeL_StaticCap`) are payment-execution adaptations rather than verbatim executions of non-financial repos. Suite 4 (`timeout_*`) uses a controlled local `FaultInjectableProvider` alongside live PayPal Sandbox flows.
4. **Concurrent Cancel Timing Asymmetry & Learning Scope:** In Run A's 100-trial live concurrent cancel race, fast client capture timing linearized captures first (`after_claim_refund_flagged = 100/100`, `0/100` inconsistent states), while `BEFORE_EXECUTION_CLAIM` refusal is independently verified in `tests/test_security_invariants.py`, Autopilot, and live Storefront voids (`ORD-C54A377304`, `ORD-3CF21EE968`). Loop B runs controlled offline cohort calibration and delayed-verification logging rather than unverified online per-transaction weight updates.

---

## Peer-Reviewed Literature Grounding

- **IsolateGPT:** Wu et al., _"IsolateGPT: An Execution Isolation Architecture for LLM-Based Agentic Systems,"_ **NDSS 2025**.
- **AgentSpec:** Wang, Poskitt, & Sun, _"AgentSpec: Customizable Runtime Enforcement for Safe and Reliable LLM Agents,"_ **IEEE/ACM ICSE 2026**.
- **CaMeL:** Debenedetti et al., _"Defeating Prompt Injections by Design,"_ **IEEE SaTML 2026**.
- **AgentDojo:** Debenedetti et al., _"AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents,"_ **NeurIPS 2024**.
- **Fraud Concept Drift & Delayed Labels:** Dal Pozzolo et al., _"Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy,"_ **IEEE TNNLS 2018**.
