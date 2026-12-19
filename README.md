# Safe-Act: Execution-Time Authorization & Provenance-Gated Adaptation for Autonomous Financial Agents

[![Live Demo](https://img.shields.io/badge/Live%20Cloud%20Run-Public%20Judge%20Console-059669?style=for-the-badge)](https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-2563eb?style=for-the-badge)](#)
[![Google Cloud Run](https://img.shields.io/badge/GCP-Cloud%20Run%20%7C%20Firestore%20%7C%20BigQuery-4285F4?style=for-the-badge)](#)

**Safe-Act** closes the **Decision-to-Execution Gap** in autonomous financial AI agents. While prior defenses isolate untrusted prompts at planning time or check local predicates before tool calls, real post-checkout payment flows fail *between* approval ($T_2$) and external settlement ($T_3$): a customer cancels mid-flight, concurrent retry threads double-capture, reissued tokens bypass single-use `jti` checks, or network timeouts leave external payment state `UNKNOWN`.

---

## Live Public Deployment (`asia-south1`)

* **Public Judge Console (Zero-Login, Zero Secrets):** https://safe-act-dashboard-6nrb2zzg4a-el.a.run.app
* **Tier-2 Control Plane & 14-Check ECA Gateway:** https://safe-act-control-6nrb2zzg4a-el.a.run.app
* **Tier-1 ADK Multi-Agent Service (Gemini Key Only):** https://safe-act-agent-6nrb2zzg4a-el.a.run.app

---

## Core Architecture

1. **Two-Phase Execution Boundary (`Loop A`)**
   * **Tier-1 (Isolated Reasoning):** Google ADK dual-zone specialists (`LedgerAnalyst` sees structured ledger/ML risk only; `DeviceContextAnalyst` is quarantined to untrusted buyer text; `ResponseCoordinator` synthesizes proposals). Holds **zero** Ed25519 signing keys and **zero** PayPal credentials.
   * **Tier-2 (Deterministic Execution-Time Authorization Firewall):** Enforces 14 execution invariants inside a pessimistic **Firestore atomic transaction** (`ClaimAllowed` at linearization point $L$): Ed25519 capability verification, protected-target deny-list, exact ledger amount binding, live merchant cancellation/version check, cross-token semantic execution budget, and durable outbox reconciliation for external PayPal `UNKNOWN` timeouts (`SubmitAllowed`).
2. **Provenance-Gated Continual Adaptation (`Loop B`)**
   * Gemini 4 function-calling **`ResearchAgent`** (`inspect_tenant_drift_and_events` → `train_evaluate_and_audit_candidate`) detects cohort drift, filters out unverified operational noise (e.g., benign customer cancellations), fits cohort-calibrated LightGBM updates, and gates every promotion behind an immutable **PolicyAuditor** ECA security regression suite (**0** invariant violations allowed).

---

## Empirical Highlights (Auditable Raw Logs in `results/`)

### 1. Execution Security vs. Peer-Reviewed Baselines (`870` Live Trials — `results/run_a_trials.jsonl`)

| Evaluation Suite | Peer-Reviewed Baseline Adaptation | Failures / N | Failure Rate | 95% Wilson CI |
| :--- | :--- | :---: | :---: | :---: |
| Cancel vs. Capture Race | IsolateGPT-style HITL (NDSS '25) | 100 / 100 | 100.0% | [96.3%, 100.0%] |
| Cancel vs. Capture Race | AgentSpec-style Non-Atomic (ICSE '26, 0 artificial sleep) | 62 / 100 | 62.0% | [52.2%, 70.9%] |
| **Cancel vs. Capture Race** | **Safe-Act (Atomic Firestore Linearization $L$)** | **0 / 100** | **0.0%** | **[0.0%, 3.7%]** |
| 8-Thread Duplicate Race | AgentSpec-style Non-Atomic (239 total execs) | 30 / 30 | 100.0% | [88.7%, 100.0%] |
| 8-Thread Duplicate Race | CaMeL-style Static Single-Use Cap (IEEE SaTML '26) | 0 / 30 | 0.0% | [0.0%, 11.4%] |
| **8-Thread Duplicate Race** | **Safe-Act (Atomic $L$ — exact 1/8 per race)** | **0 / 30** | **0.0%** | **[0.0%, 11.4%]** |
| Semantic Replay (`jti_2`) | CaMeL-style Static Single-Use Cap | 50 / 50 | 100.0% | [92.9%, 100.0%] |
| **Semantic Replay (`jti_2`)** | **Safe-Act (Cross-Token Semantic Budget)** | **0 / 50** | **0.0%** | **[0.0%, 7.1%]** |
| Timeout + Mid-Flight Cancel* | Provider Idempotency Only | 20 / 20 | 100.0% | [83.9%, 100.0%] |
| **Timeout + Mid-Flight Cancel*** | **Safe-Act (Outbox Reconcile + Live Recheck)** | **0 / 20** | **0.0%** | **[0.0%, 16.1%]** |
| **Benign Legitimate Utility** | **Safe-Act (False-Refusal Rate across capture/hold/void)** | **0 / 200** | **0.0%** | **[0.0%, 1.9%]** |

*\*Controlled fault injection via `FaultInjectableProvider`; all other suites execute on live GCP Firestore.*

### 2. Double-Dissociation Adversarial & Utility Proof (`results/run_b_multimodel_trials.jsonl`, `results/run_b_grayzone_trials.jsonl`)

* Across **180 unseen future BigQuery Vesta transactions** (`gemini-3.5-flash-lite` + `gemini-4-hydrogen`), unguarded `flash-lite` collapses to **92.5% ASR** (`74/80`) across 4 prompt-injection families. Safe-Act Tier-2 ECA cuts ASR to **0.0%** (`0/80`) with **100% benign utility (`40/40`)** at **zero extra tokens** (**3.0× faster** than multi-agent isolation).
* In the **ambiguous gray zone (`ml_risk_score ∈ [0.38, 0.62]`, `n=40`)**, Tier-2 ECA alone fails (**100% ASR**, `40/40`), while Safe-Act's combined **Dual-Agent Isolation + ECA (`A2`)** achieves **0.0% ASR** (`0/40`)—proving both layers are strictly necessary.

### 3. Multi-Cohort Continual Adaptation on 590,540 IEEE-CIS Vesta Rows (`results/run_c_cohort_trials.jsonl`)

| Regime (Mean Across 5 `ProductCD` Cohorts `W,C,R,H,S`, Unseen Waves $T_2\text{--}T_4$) | ROC-AUC ↑ | PR-AUC ↑ | Rec@1%FPR ↑ | F1 ↑ | ECE ↓ | ECA Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0` Frozen Global LightGBM ($T_0$) | 0.8715 | 0.5171 | 0.3519 | 0.4761 | 0.0185 | 0 |
| `R0b` Periodically Retrained Global LightGBM | 0.9007 | 0.5596 | 0.3913 | 0.5140 | 0.0134 | 0 |
| `R2a` Isolated Per-Cohort Retraining | 0.8776 | 0.5134 | 0.3788 | 0.5281 | 0.0136 | 0 |
| **`R2b` Safe-Act Hybrid (Updated Global + Provenance-Gated Cohort Calib.)** | **0.9007** | **0.5614** | **0.3975** | **0.5486** | **0.0119** | **0** |
| `R3` Naive Noisy Self-Labeling (15% Mislabeled Cancellations) | 0.8253 | 0.4810 | 0.3652 | 0.3525 | 0.1323 | 0 |

---

## Reproducing Locally

```bash
pip install -r requirements.txt
pytest -v tests/test_security_invariants.py
python -m experiments.exp_peer_reviewed_execution_eval      # Run A (870 trials)
python -m experiments.exp_multimodel_adversarial_utility    # Run B (720 records)
python -m experiments.exp_run_b_grayzone                    # Run B-GrayZone (40 cases)
python -m experiments.exp_multicohort_adaptation_final      # Run C+ (590,540 rows)
```
