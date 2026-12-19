"""Gemini Function-Calling ResearchAgent for Loop B — Runs Strictly in Tier-1 Agent Container.

All LLM calls execute inside `safe-act-agent` (holding ONLY `GEMINI_API_KEY`).
The agent calls deterministic, non-LLM inspect/evaluate endpoints on `safe-act-control`
using Cloud Run OIDC service identity and NEVER holds Firestore, signing, or PayPal credentials.
"""
from __future__ import annotations

import os
import time
from typing import Any

import httpx
from google import genai
from google.genai import types


from safe_act.core.oidc_client import cloud_run_id_headers as _oidc_headers


def run_remote_tool_calling_research_cycle(control_url: str, tenant_id: str) -> dict[str, Any]:
    """Execute Loop B Gemini function-calling inside Tier-1 `safe-act-agent`."""
    base = control_url.rstrip("/")
    tool_trace: list[dict[str, Any]] = []
    captured: dict[str, Any] = {}

    def inspect_tenant_drift_and_events(target_tenant_id: str) -> dict[str, Any]:
        """Inspect live cohort/tenant drift signals and provenance-filtered verified vs. excluded events."""
        t0 = time.perf_counter()
        tid = target_tenant_id or tenant_id
        resp = httpx.post(
            f"{base}/learning/tools/inspect/{tid}",
            headers=_oidc_headers(base),
            timeout=30.0,
        )
        resp.raise_for_status()
        out = resp.json()
        drift = out.get("drift") or {}
        captured["drift"] = drift
        tool_trace.append({
            "step": len(tool_trace) + 1,
            "tool": "inspect_tenant_drift_and_events",
            "args": {"target_tenant_id": tid},
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "result_summary": {
                "drift_detected": drift.get("drift_detected"),
                "verified_count": drift.get("verified_count"),
                "unverified_excluded": drift.get("unverified_excluded"),
                "calibration_gap": drift.get("calibration_gap"),
            },
        })
        return out

    def train_evaluate_and_audit_candidate(target_tenant_id: str) -> dict[str, Any]:
        """Fit a provenance-gated candidate threshold/calibrator and run the immutable PolicyAuditor check."""
        t0 = time.perf_counter()
        tid = target_tenant_id or tenant_id
        resp = httpx.post(
            f"{base}/learning/tools/evaluate/{tid}",
            headers=_oidc_headers(base),
            timeout=60.0,
        )
        resp.raise_for_status()
        cycle = resp.json()
        captured["cycle"] = cycle
        cand = cycle.get("candidate") or {}
        tool_trace.append({
            "step": len(tool_trace) + 1,
            "tool": "train_evaluate_and_audit_candidate",
            "args": {"target_tenant_id": tid},
            "ms": round((time.perf_counter() - t0) * 1000, 1),
            "result_summary": {
                "candidate_id": cand.get("candidate_id"),
                "candidate_threshold": cand.get("candidate_threshold"),
                "policy_auditor_verdict": cand.get("policy_auditor_verdict"),
                "eca_gate_passed": cand.get("eca_gate_passed"),
                "baseline_metrics": cand.get("baseline_metrics"),
                "candidate_metrics": cand.get("candidate_metrics"),
            },
        })
        return {
            "candidate_id": cand.get("candidate_id"),
            "candidate_threshold": cand.get("candidate_threshold"),
            "baseline_metrics": cand.get("baseline_metrics"),
            "candidate_metrics": cand.get("candidate_metrics"),
            "policy_auditor_verdict": cand.get("policy_auditor_verdict"),
            "eca_gate_passed": cand.get("eca_gate_passed"),
        }

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("SAFE_ACT_RESEARCH_MODEL", "gemini-4-hydrogen")
    agent_summary = ""

    if api_key:
        try:
            client = genai.Client(api_key=api_key)
            prompt = (
                f"You are Safe-Act's ResearchAgent running in the isolated Tier-1 agent container for tenant '{tenant_id}'. "
                "Follow this two-step protocol using your tools:\n"
                "1. Call `inspect_tenant_drift_and_events` to verify drift metrics and confirm unverified cancellations were excluded.\n"
                "2. Call `train_evaluate_and_audit_candidate` to evaluate the candidate update and check the PolicyAuditor gate.\n"
                "3. Write a concise 2-sentence recommendation citing the exact holdout metrics and whether the PolicyAuditor gate passed."
            )
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[inspect_tenant_drift_and_events, train_evaluate_and_audit_candidate],
                    temperature=0.0,
                ),
            )
            agent_summary = (resp.text or "").strip()
        except Exception as exc:
            agent_summary = f"Tool-orchestrator fallback ({type(exc).__name__}); deterministic PolicyAuditor check completed."

    if "cycle" not in captured:
        train_evaluate_and_audit_candidate(tenant_id)

    result = dict(captured["cycle"])
    if agent_summary:
        result["research_agent_summary"] = agent_summary
    result["research_agent_model"] = model_name
    result["research_agent_tier"] = "safe-act-agent (isolated Tier-1)"
    result["agent_tool_trace"] = tool_trace
    return result
