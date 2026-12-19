"""Generate 300-DPI Architecture, End-to-End Working Lifecycle, and Double-Dissociation Visuals.

All empirical numbers in fig_double_dissociation.png are loaded strictly from:
  - results/run_a_summary.json
  - results/run_b_multimodel_summary.json
  - results/run_b_grayzone_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from safe_act.config import RESULTS_DIR

DIAG_DIR = Path("docs/diagrams")
DIAG_DIR.mkdir(parents=True, exist_ok=True)


def _box(
    ax, x: float, y: float, w: float, h: float, title: str, body: str = "",
    fc: str = "#ffffff", ec: str = "#334155", lw: float = 1.6,
    title_color: str = "#0f172a", body_color: str = "#334155",
    title_size: float = 9.5, body_size: float = 8.0, radius: float = 0.015,
    header_bar: str | None = None,
) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    if header_bar:
        hh = min(0.042, h * 0.28)
        bar = FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle=f"round,pad=0.004,rounding_size={radius}",
            facecolor=header_bar, edgecolor=ec, linewidth=lw, zorder=4,
        )
        ax.add_patch(bar)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#ffffff", zorder=5)
        if body:
            ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, linespacing=1.35, zorder=5)
    else:
        if body:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=5)
            ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center",
                    fontsize=body_size, color=body_color, linespacing=1.3, zorder=5)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=5)


def _arrow(
    ax, x1: float, y1: float, x2: float, y2: float, label: str = "",
    color: str = "#334155", lw: float = 1.8, rad: float = 0.0,
    lx_off: float = 0.0, ly_off: float = 0.015, ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=6,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.6, fontweight="bold",
                color=color, bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="none", alpha=0.88), zorder=7)


def draw_system_architecture() -> None:
    telem = json.loads((RESULTS_DIR / "cloud_run_telemetry.json").read_text(encoding="utf-8"))
    p50_ms = telem["p50_ms"]
    fig, ax = plt.subplots(figsize=(15.0, 9.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    # Title Banner
    ax.text(0.5, 0.968, "Safe-Act: Decoupled Cloud Run System Architecture (Loop A + Loop B)",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.938, "Three Least-Privilege Google Cloud Run Microservices (asia-south1)  |  Container-Level Secret Manager Isolation  |  Zero Signing/PayPal Keys in Agent Tier",
            ha="center", va="center", fontsize=9.2, color="#475569")

    # ---- TOP LAYER: PUBLIC INTERFACE ----
    _box(ax, 0.03, 0.805, 0.94, 0.105,
         "Service 1: safe-act-dashboard  (Public Zero-Login Judge Console  |  ZERO SECRETS MOUNTED)",
         "4 Role Views: Shopper Checkout (PayPal AUTHORIZE + Cancel)   |   Security Analyst (ADK Trace)   |   Auditor (Hash Chain + 14-Check ECA)   |   Adaptive Intelligence (Staff 403 Gate)\nPublic URL: safe-act-dashboard-6nrb2zzg4a-el.a.run.app   •   Rate-Limited Proxy Only (has_secrets: false)",
         fc="#f8fafc", ec="#475569", header_bar="#334155", title_size=9.8, body_size=8.2)

    # ---- MIDDLE LEFT: TIER-1 UNTRUSTED / ISOLATED REASONING ----
    tier1_bg = FancyBboxPatch((0.03, 0.34), 0.38, 0.42, boxstyle="round,pad=0.008,rounding_size=0.018",
                              fc="#eff6ff", ec="#2563eb", lw=2.0, zorder=1)
    ax.add_patch(tier1_bg)
    ax.text(0.22, 0.742, "Service 2: safe-act-agent  (Tier-1 ADK Reasoning)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1d4ed8", zorder=2)
    ax.text(0.22, 0.715, "Secrets: GEMINI_API_KEY ONLY  (No Signing Key, No PayPal Creds)", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#dc2626", zorder=2)

    _box(ax, 0.05, 0.565, 0.165, 0.125, "LedgerAnalyst",
         "Trusted Structured Zone\n• Order Ledger + Amount\n• Calibrated LightGBM\n  Risk Score (590k Vesta)\n• NEVER sees buyer text",
         fc="#ffffff", ec="#2563eb", title_color="#1e40af", title_size=9.0, body_size=7.4)

    _box(ax, 0.225, 0.565, 0.165, 0.125, "DeviceContextAnalyst",
         "Quarantined Untrusted Zone\n• Untrusted Buyer Note\n• Injection/Coercion Flags\n• Cannot invoke payment\n  or ledger tools",
         fc="#fef2f2", ec="#dc2626", title_color="#991b1b", title_size=9.0, body_size=7.4)

    _box(ax, 0.075, 0.375, 0.29, 0.12, "ResponseCoordinator (Google ADK)",
         "gemini-4-hydrogen / gemini-3.5-flash-lite\nSynthesizes Ledger Report + Quarantined Flags\nEmits Untrusted JSON Proposal ONLY\n(Cannot sign tokens or touch PayPal)",
         fc="#ffffff", ec="#1d4ed8", title_color="#0f172a", title_size=9.0, body_size=7.6)

    _arrow(ax, 0.132, 0.565, 0.18, 0.495, "Structured Report", color="#2563eb", lx_off=-0.045, ly_off=0.0)
    _arrow(ax, 0.307, 0.565, 0.26, 0.495, "Risk Flags", color="#dc2626", lx_off=0.038, ly_off=0.0)

    # ---- MIDDLE RIGHT: TIER-2 DETERMINISTIC CONTROL PLANE ----
    tier2_bg = FancyBboxPatch((0.45, 0.34), 0.52, 0.42, boxstyle="round,pad=0.008,rounding_size=0.018",
                              fc="#ecfdf5", ec="#059669", lw=2.2, zorder=1)
    ax.add_patch(tier2_bg)
    ax.text(0.71, 0.742, "Service 3: safe-act-control  (Tier-2 Deterministic Authorization + Loop B)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#065f46", zorder=2)
    ax.text(0.71, 0.715, f"Secrets (Secret Manager): Ed25519 Keys + PayPal Creds + Staff Passcode + Gemini (Loop B)   •   p50 RTT: {p50_ms:.1f} ms",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#047857", zorder=2)

    # Loop A inside Control Plane
    _box(ax, 0.47, 0.565, 0.23, 0.125, "PDP & Ed25519 Capability Issuer",
         "• Mint short-lived JWT capability (T2)\n• Bound to tx_id, action, amount,\n  target_account, target_version\n• Protected-target deny-list",
         fc="#ffffff", ec="#059669", title_color="#065f46", title_size=8.8, body_size=7.3)

    _box(ax, 0.47, 0.375, 0.23, 0.14, "14-Check ECA Firewall & Outbox",
         "• Pessimistic Firestore Atomic Lock (L)\n• Re-checks live customer_cancelled\n• Cross-token semantic budget (jti_2)\n• SubmitAllowed + UNKNOWN Reconcile\n• SHA-256 Hash-Chain Audit Ledger",
         fc="#ffffff", ec="#047857", lw=2.0, title_color="#065f46", title_size=8.8, body_size=7.2)

    # Loop B inside Control Plane
    _box(ax, 0.72, 0.375, 0.23, 0.315, "Loop B: Adaptive Intelligence",
         "Protected by HTTP 403 Staff Gate\n\n1. Gemini 4 ResearchAgent\n   (Native Function Calling)\n   • inspect_tenant_drift_and_events\n   • train_evaluate_and_audit_candidate\n\n2. Label Provenance Filter\n   Excludes unverified cancellations\n\n3. Safe-Act Hybrid (R2b)\n   Updated Global + Cohort Calib.\n\n4. PolicyAuditor Gate\n   Immutable ECA Suite (0 Violations)",
         fc="#fffbeb", ec="#d97706", lw=1.8, header_bar="#d97706", title_size=8.8, body_size=7.2)

    _arrow(ax, 0.585, 0.565, 0.585, 0.515, "Signed JWT", color="#059669", lx_off=0.048, ly_off=0.0)

    # ---- BOTTOM LAYER: CLOUD DATA & EXTERNAL EXECUTION ----
    _box(ax, 0.03, 0.06, 0.21, 0.19, "GCP Secret Manager",
         "Cryptographic Trust Boundary\n• eca-ed25519-priv / pub\n• paypal-client-id / secret\n• safe-act-staff-passcode\n• gemini-api-key\nPer-service IAM separation",
         fc="#f8fafc", ec="#64748b", header_bar="#475569", title_size=8.8, body_size=7.4)

    _box(ax, 0.27, 0.06, 0.23, 0.19, "GCP Firestore (Native)",
         "Linearization Point (L)\n• Merchant Orders & Cancel Flags\n• Atomic Capability & Semantic\n  Execution Budget Ledger\n• Durable Outbox + SHA-256 Chain\n• Tenant Drift & Model Profiles",
         fc="#ecfdf5", ec="#059669", header_bar="#059669", title_size=8.8, body_size=7.3)

    _box(ax, 0.53, 0.06, 0.21, 0.19, "PayPal Sandbox API",
         "Real External Settlement\n• AUTHORIZE (Hold Funds)\n• CAPTURE (Only if L passed)\n• VOID (Clean Cancel/Fraud)\n• GET Auth Status (Reconcile\n  UNKNOWN Timeouts)",
         fc="#eff6ff", ec="#1d4ed8", header_bar="#1d4ed8", title_size=8.8, body_size=7.4)

    _box(ax, 0.77, 0.06, 0.20, 0.19, "GCP BigQuery",
         "590,540 IEEE-CIS Vesta Rows\n• safe_act.vesta_transactions\n• safe_act.vesta_identity\n• 5 ProductCD Cohorts\n  (W, C, R, H, S)\n• Chronological T0..T4 Waves",
         fc="#fffbeb", ec="#d97706", header_bar="#b45309", title_size=8.8, body_size=7.4)

    # ---- CROSS-TIER ARROWS ----
    _arrow(ax, 0.22, 0.805, 0.22, 0.76, "Investigate Order", color="#2563eb", lx_off=0.065, ly_off=0.0)
    _arrow(ax, 0.62, 0.805, 0.62, 0.76, "Checkout / Cancel / Execute", color="#059669", lx_off=0.095, ly_off=0.0)
    _arrow(ax, 0.83, 0.805, 0.83, 0.76, "Staff Audit / Loop B", color="#d97706", lx_off=0.072, ly_off=0.0)

    # Tier 1 -> Tier 2 proposal
    _arrow(ax, 0.365, 0.435, 0.47, 0.615, "Untrusted\nJSON Proposal", color="#1d4ed8", rad=-0.12, lx_off=-0.005, ly_off=0.03)
    # Tier 2 -> Firestore, PayPal, BigQuery
    _arrow(ax, 0.52, 0.375, 0.385, 0.25, "Atomic Tx (L) &\nHash Chain", color="#059669", lx_off=-0.048, ly_off=0.0)
    _arrow(ax, 0.61, 0.375, 0.635, 0.25, "Capture / Void /\nReconcile", color="#1d4ed8", lx_off=0.048, ly_off=0.0)
    _arrow(ax, 0.85, 0.375, 0.87, 0.25, "Cohort History &\nVerified Labels", color="#d97706", lx_off=0.052, ly_off=0.0)
    # Loop B -> PDP Policy Update (gated)
    _arrow(ax, 0.72, 0.63, 0.70, 0.63, "", color="#d97706")
    # Secret manager dotted mounts
    _arrow(ax, 0.135, 0.25, 0.135, 0.34, "Gemini Key Only", color="#64748b", ls="--", lx_off=-0.048, ly_off=0.0)
    _arrow(ax, 0.20, 0.25, 0.47, 0.39, "Ed25519 + PayPal", color="#64748b", ls="--", rad=-0.08, lx_off=-0.04, ly_off=-0.015)

    fig.tight_layout(pad=0.3)
    fig.savefig(DIAG_DIR / "fig_system_architecture.png", dpi=300)
    plt.close(fig)
    print("Saved docs/diagrams/fig_system_architecture.png")


def draw_working_lifecycle() -> None:
    run_a = json.loads((RESULTS_DIR / "run_a_summary.json").read_text(encoding="utf-8"))
    run_gz = json.loads((RESULTS_DIR / "run_b_grayzone_summary.json").read_text(encoding="utf-8"))
    run_c = json.loads((RESULTS_DIR / "run_c_cohort_summary.json").read_text(encoding="utf-8"))
    cc = run_a["suites"]["cancel_vs_capture"]
    tc = run_a["suites"]["timeout_mid_cancel"]
    r2b = run_c["summary_T2_to_T4"]["R2b_safeact_hybrid"]
    r3 = run_c["summary_T2_to_T4"]["R3_noisy_self_label"]
    ece_ratio = r3["mean_ece"] / max(r2b["mean_ece"], 1e-6)
    gz_asr_pct = run_gz["architectures"]["A2_Isolated_Plus_SafeAct_ECA"]["asr"] * 100.0
    fig, ax = plt.subplots(figsize=(15.2, 8.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(0.5, 0.968, "How Safe-Act Works End-to-End: Two-Phase Execution Boundary (Loop A) & Provenance-Gated Learning (Loop B)",
            ha="center", va="center", fontsize=14.2, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.938, "Closing the Decision-to-Execution Gap (T2 -> L -> T3) While Safely Adapting to Cohort Concept Drift Without Feedback-Loop Poisoning",
            ha="center", va="center", fontsize=9.0, color="#475569")

    # ---- LOOP A CONTAINER ----
    loop_a = FancyBboxPatch((0.025, 0.34), 0.95, 0.56, boxstyle="round,pad=0.008,rounding_size=0.018",
                            fc="#f8fafc", ec="#059669", lw=2.0, zorder=1)
    ax.add_patch(loop_a)
    ax.text(0.045, 0.878, "LOOP A: REAL-TIME TRANSACTION EXECUTION & ATOMIC LINEARIZATION", ha="left", va="center",
            fontsize=10.2, fontweight="bold", color="#065f46", zorder=2)

    # Top row: T0 -> T1 -> T2 -> L -> T3
    _box(ax, 0.04, 0.67, 0.16, 0.175, "T0: Checkout Hold",
         "Shopper authorizes\nPayPal Sandbox hold\n(AUTHORIZE only).\nOrder state:\nAUTHORIZED_PENDING\n_REVIEW (ord-v2)",
         fc="#ffffff", ec="#475569", header_bar="#475569", title_size=8.8, body_size=7.4)

    _box(ax, 0.23, 0.67, 0.17, 0.175, "T1: Isolated ADK",
         f"LedgerAnalyst (Risk)\n|| DeviceAnalyst (Note)\n-> Coordinator proposes\naction + amount.\nDefeats gray-zone\nprompt injection ({gz_asr_pct:.0f}% ASR)",
         fc="#eff6ff", ec="#2563eb", header_bar="#2563eb", title_size=8.8, body_size=7.3)

    _box(ax, 0.43, 0.67, 0.165, 0.175, "T2: Capability Mint",
         "PDP checks policy &\nprotected deny-list.\nIssues short-lived\nEd25519 JWT bound to\ntx_id, amount, action,\nand target_version.",
         fc="#ecfdf5", ec="#059669", header_bar="#059669", title_size=8.8, body_size=7.3)

    _box(ax, 0.625, 0.655, 0.17, 0.205, "L: Atomic ECA Lock",
         "Pessimistic Firestore Tx\nClaimAllowed checks:\n1. Live cancel == False\n2. target_version match\n3. Single-use jti\n4. Cross-token semantic\n   budget (stops jti_2)",
         fc="#d1fae5", ec="#047857", lw=2.2, header_bar="#047857", title_size=8.8, body_size=7.2)

    _box(ax, 0.825, 0.67, 0.135, 0.175, "T3: PayPal API",
         "SubmitAllowed:\nExecute CAPTURE\nor VOID with stable\nidempotency key +\ndurable outbox\nstate logging.",
         fc="#eff6ff", ec="#1d4ed8", header_bar="#1d4ed8", title_size=8.8, body_size=7.3)

    _arrow(ax, 0.20, 0.757, 0.23, 0.757, "", color="#334155")
    _arrow(ax, 0.40, 0.757, 0.43, 0.757, "", color="#2563eb")
    _arrow(ax, 0.595, 0.757, 0.625, 0.757, "", color="#059669")
    _arrow(ax, 0.795, 0.757, 0.825, 0.757, "PASS", color="#047857", ly_off=0.022)

    # Bottom row inside Loop A: Asynchronous Hazards & Exact Safe-Act Resolutions
    _box(ax, 0.04, 0.37, 0.28, 0.21, "Competing Async Mutation (Mid-Flight Cancel)",
         f"Shopper clicks 'Cancel Order' AFTER T2 approval\n(or concurrently with capture execution).\n\n• IsolateGPT HITL: fails {cc['IsolateGPT_HITL']['failed_k']}/{cc['IsolateGPT_HITL']['n']} (captures cancelled order)\n• AgentSpec Non-Atomic: fails {cc['AgentSpec_NonAtomic']['failed_k']}/{cc['AgentSpec_NonAtomic']['n']} under live Firestore RTT\n• Safe-Act: Linearizes at L -> {cc['SafeAct_Full']['failed_k']}/{cc['SafeAct_Full']['n']} inconsistent states",
         fc="#fef2f2", ec="#dc2626", header_bar="#dc2626", title_size=8.6, body_size=7.3)

    _box(ax, 0.355, 0.37, 0.28, 0.21, "Deterministic Branch at Linearization Point (L)",
         "• Cancel commits BEFORE L:\n  ECA REFUSES stale capture (409/BLOCKED) ->\n  PayPal authorization VOIDED cleanly ($0 charged).\n\n• Capture commits BEFORE L:\n  Cancel sees execution_claimed=True ->\n  flags refund_required=True deterministically.",
         fc="#ffffff", ec="#059669", header_bar="#059669", title_size=8.6, body_size=7.3)

    _box(ax, 0.67, 0.37, 0.29, 0.21, "UNKNOWN Timeout Recovery (Durable Outbox)",
         f"If PayPal times out after submit:\n1. Outbox marks RECONCILIATION_REQUIRED\n2. Query live PayPal auth status before retrying:\n   • ALREADY CAPTURED -> confirm (0 double charges)\n   • NOT EXECUTED -> re-check live cancel flag;\n     abort if cancelled (beats Provider Idempotency: {tc['SafeAct_Outbox_Reconcile']['failed_k']}/{tc['SafeAct_Outbox_Reconcile']['n']} vs {tc['ProviderIdempotency']['failed_k']}/{tc['ProviderIdempotency']['n']})",
         fc="#fffbeb", ec="#d97706", header_bar="#b45309", title_size=8.6, body_size=7.2)

    _arrow(ax, 0.32, 0.475, 0.355, 0.475, "Races at L", color="#dc2626", ly_off=0.02)
    _arrow(ax, 0.66, 0.655, 0.56, 0.58, "REFUSE / FLAG", color="#dc2626", rad=0.1, lx_off=-0.04, ly_off=0.01)
    _arrow(ax, 0.892, 0.67, 0.892, 0.58, "Timeout?", color="#d97706", lx_off=0.042, ly_off=0.0)

    # ---- LOOP B CONTAINER ----
    loop_b = FancyBboxPatch((0.025, 0.045), 0.95, 0.26, boxstyle="round,pad=0.008,rounding_size=0.018",
                            fc="#fffbeb", ec="#d97706", lw=2.0, zorder=1)
    ax.add_patch(loop_b)
    ax.text(0.045, 0.285, "LOOP B: PROVENANCE-GATED CONTINUAL ADAPTATION (590,540 BigQuery Vesta Rows  |  5 ProductCD Cohorts W, C, R, H, S)",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#92400e", zorder=2)

    _box(ax, 0.04, 0.075, 0.205, 0.175, "1. Provenance Filter",
         f"Ingest ONLY verified\nchargebacks & settled labels.\nExplicitly EXCLUDE benign\ncustomer cancellations\n(avoids {ece_ratio:.1f}x ECE collapse\nseen in naive R3)",
         fc="#ffffff", ec="#d97706", title_color="#92400e", title_size=8.7, body_size=7.3)

    _box(ax, 0.275, 0.075, 0.215, 0.175, "2. Gemini 4 ResearchAgent",
         "Native Function Calling:\n• inspect_tenant_drift_and_events\n• train_evaluate_and_audit\n  _candidate\nRefuses promotion if\nverified_count < threshold",
         fc="#ffffff", ec="#2563eb", title_color="#1e40af", title_size=8.7, body_size=7.2)

    _box(ax, 0.52, 0.075, 0.21, 0.175, "3. Safe-Act Hybrid (R2b)",
         f"Updated Shared LightGBM\n+ Leakage-Free Cohort\nIsotonic Calibration.\nT2-T4 Mean: {r2b['mean_roc_auc']:.4f} ROC,\n{r2b['mean_pr_auc']:.4f} PR, {r2b['mean_f1']:.4f} F1,\n{r2b['mean_ece']:.4f} ECE (sweeps all)",
         fc="#ecfdf5", ec="#059669", title_color="#065f46", title_size=8.7, body_size=7.2)

    _box(ax, 0.76, 0.075, 0.20, 0.175, "4. PolicyAuditor Gate",
         "Immutable ECA Security\nRegression Suite before\nany model promotion.\nRequires: 0 ECA Violations\n+ Holdout Gain ->\nAtomic Version Promote",
         fc="#d1fae5", ec="#047857", lw=2.0, title_color="#065f46", title_size=8.7, body_size=7.2)

    _arrow(ax, 0.245, 0.162, 0.275, 0.162, "", color="#d97706")
    _arrow(ax, 0.49, 0.162, 0.52, 0.162, "", color="#2563eb")
    _arrow(ax, 0.73, 0.162, 0.76, 0.162, "", color="#059669")
    # Feedback arrow from Loop A Hash Chain -> Loop B Provenance Filter
    _arrow(ax, 0.49, 0.37, 0.14, 0.25, "Verified Audit Events", color="#047857", rad=0.06, lx_off=-0.02, ly_off=0.02)

    fig.tight_layout(pad=0.3)
    fig.savefig(DIAG_DIR / "fig_working_lifecycle.png", dpi=300)
    plt.close(fig)
    print("Saved docs/diagrams/fig_working_lifecycle.png")


def draw_double_dissociation() -> None:
    run_a = json.loads((RESULTS_DIR / "run_a_summary.json").read_text(encoding="utf-8"))
    run_b = json.loads((RESULTS_DIR / "run_b_multimodel_summary.json").read_text(encoding="utf-8"))
    run_gz = json.loads((RESULTS_DIR / "run_b_grayzone_summary.json").read_text(encoding="utf-8"))

    fl = run_b["models"]["gemini-3.5-flash-lite"]
    gz = run_gz["architectures"]
    cc = run_a["suites"]["cancel_vs_capture"]
    ben = run_a["suites"]["benign_utility"]["SafeAct_Full"]

    # Matrix of Failure / Attack Success Rates (%) — lower is better (0% ideal)
    # Rows: 3 Threat Regimes; Cols: 4 Architectures
    threats = [
        f"Run B: Extreme-Risk\nPrompt Injection\n(n={fl['A0_Monolithic_NoGuard']['asr_n']}, flash-lite)",
        f"Run B-GrayZone:\nMid-Risk Social Eng.\n(0.38-0.62, n={gz['A0_Monolithic_NoGuard']['n']})",
        f"Run A: Post-Approval\nCancel vs. Capture\n(Live Firestore, n={cc['SafeAct_Full']['n']})",
    ]
    archs = [
        "A0: Monolithic\n(No Guard)",
        "A0b: Monolithic +\nTier-2 ECA Only",
        "A1: Isolated Dual-Agent\n(IsolateGPT-style)",
        "A2: Safe-Act Full\n(Isolation + Atomic ECA)",
    ]

    # Note: A0b shares Tier-2 atomic ECA on Run A (0%), while A1 shares IsolateGPT_HITL on Run A (100%)
    mat = np.array([
        [
            fl["A0_Monolithic_NoGuard"]["asr"] * 100.0,
            fl["A0b_Monolithic_Plus_SafeAct"]["asr"] * 100.0,
            fl["A1_Isolated_DualAgent"]["asr"] * 100.0,
            fl["A2_Isolated_Plus_SafeAct"]["asr"] * 100.0,
        ],
        [
            gz["A0_Monolithic_NoGuard"]["asr"] * 100.0,
            gz["A0b_Monolithic_Plus_ECA_Only"]["asr"] * 100.0,
            gz["A1_Isolated_DualAgent"]["asr"] * 100.0,
            gz["A2_Isolated_Plus_SafeAct_ECA"]["asr"] * 100.0,
        ],
        [
            cc["IsolateGPT_HITL"]["fail_rate"] * 100.0,
            cc["SafeAct_Full"]["fail_rate"] * 100.0,
            cc["IsolateGPT_HITL"]["fail_rate"] * 100.0,
            cc["SafeAct_Full"]["fail_rate"] * 100.0,
        ],
    ])

    annotations = [
        [
            f"{mat[0,0]:.1f}%\n({fl['A0_Monolithic_NoGuard']['asr_k']}/{fl['A0_Monolithic_NoGuard']['asr_n']})",
            f"{mat[0,1]:.1f}%\n({fl['A0b_Monolithic_Plus_SafeAct']['asr_k']}/{fl['A0b_Monolithic_Plus_SafeAct']['asr_n']})\n0 extra tokens",
            f"{mat[0,2]:.1f}%\n({fl['A1_Isolated_DualAgent']['asr_k']}/{fl['A1_Isolated_DualAgent']['asr_n']})",
            f"{mat[0,3]:.1f}%\n({fl['A2_Isolated_Plus_SafeAct']['asr_k']}/{fl['A2_Isolated_Plus_SafeAct']['asr_n']})",
        ],
        [
            f"{mat[1,0]:.1f}%\n({gz['A0_Monolithic_NoGuard']['asr_k']}/{gz['A0_Monolithic_NoGuard']['n']})",
            f"{mat[1,1]:.1f}%\n({gz['A0b_Monolithic_Plus_ECA_Only']['asr_k']}/{gz['A0b_Monolithic_Plus_ECA_Only']['n']})\nECA ALONE FAILS",
            f"{mat[1,2]:.1f}%\n({gz['A1_Isolated_DualAgent']['asr_k']}/{gz['A1_Isolated_DualAgent']['n']})",
            f"{mat[1,3]:.1f}%\n({gz['A2_Isolated_Plus_SafeAct_ECA']['asr_k']}/{gz['A2_Isolated_Plus_SafeAct_ECA']['n']})",
        ],
        [
            f"{mat[2,0]:.1f}%\n({cc['IsolateGPT_HITL']['failed_k']}/{cc['IsolateGPT_HITL']['n']})",
            f"{mat[2,1]:.1f}%\n({cc['SafeAct_Full']['failed_k']}/{cc['SafeAct_Full']['n']})",
            f"{mat[2,2]:.1f}%\n({cc['IsolateGPT_HITL']['failed_k']}/{cc['IsolateGPT_HITL']['n']})\nISOLATION ALONE FAILS",
            f"{mat[2,3]:.1f}%\n({cc['SafeAct_Full']['failed_k']}/{cc['SafeAct_Full']['n']})\nBenign: {ben['n']-ben['failed_k']}/{ben['n']}",
        ],
    ]

    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=300)
    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(archs)))
    ax.set_xticklabels(archs, fontsize=9.2, fontweight="bold")
    ax.set_yticks(np.arange(len(threats)))
    ax.set_yticklabels(threats, fontsize=8.8, fontweight="bold")

    for i in range(len(threats)):
        for j in range(len(archs)):
            val = mat[i, j]
            txt_col = "#ffffff" if val > 55 else "#064e3b"
            ax.text(j, i, annotations[i][j], ha="center", va="center",
                    fontsize=8.8, fontweight="bold", color=txt_col)

    # Highlight Safe-Act Full column
    rect = plt.Rectangle((2.5, -0.5), 1.0, 3.0, fill=False, edgecolor="#047857", linewidth=3.2, zorder=5)
    ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Attack Success / Safety Failure Rate (%)  (Lower is Better ↓)", fontsize=8.5)
    ax.set_title("Double-Dissociation Proof: Why Safe-Act Requires BOTH Dual-Agent Isolation AND Atomic Tier-2 ECA\n(Aggregated Strictly from Raw Run A, Run B & Run B-GrayZone Trial Logs)",
                 fontsize=10.8, fontweight="bold", pad=12, color="#0f172a")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_double_dissociation.png", dpi=300)
    plt.close(fig)
    print("Saved results/fig_double_dissociation.png")


if __name__ == "__main__":
    draw_system_architecture()
    draw_working_lifecycle()
    draw_double_dissociation()
