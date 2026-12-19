"""Genuine Gemini Function-Calling Orchestrator for Loop B (DriftAgent -> ResearchAgent -> PolicyAuditor).

Rather than returning a static prose paragraph, ResearchAgent invokes real Python tools via
Gemini function calling:
  1. `inspect_tenant_drift_and_events(tenant_id)` -> reads live Firestore profile, drift metrics,
     and provenance-filtered verified vs. excluded events.
  2. `train_evaluate_and_audit_candidate(tenant_id)` -> executes deterministic candidate fitting,
     holdout calibration check, and the immutable PolicyAuditor ECA security regression gate.
"""
from __future__ import annotations

import os
import time
from typing import Any

from google import genai
from google.genai import types

from safe_act.learning.adaptive_engine import AdaptiveLearningEngine
from safe_act.storage.firestore_store import FirestoreECAStore


def run_tool_calling_research_cycle(store: FirestoreECAStore, tenant_id: str) -> dict[str, Any]:
    eng = AdaptiveLearningEngine(store)
    tool_trace: list[dict[str, Any]] = []
    captured: dict[str, Any] = {}

    def inspect_tenant_drift_and_events(target_tenant_id: str) -> dict[str, Any]:
        """Inspect a merchant tenant's live Firestore profile, drift signals, and label-quality counts."""
        t0 = time.perf_counter()
        tid = target_tenant_id or tenant_id
        drift = eng.detect_drift(tid)
        profile = eng.get_or_create_profile(tid)
        out = {
            "tenant_id": tid,
            "active_model_version": profile.get("active_model_version"),
            "active_threshold": profile.get("active_threshold"),
            "drift": drift,
        }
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
        """Train a provenance-gated candidate threshold/calibrator, evaluate on holdout, and run the immutable PolicyAuditor ECA security regression gate."""
        t0 = time.perf_counter()
        tid = target_tenant_id or tenant_id
        cycle = eng.run_agentic_learning_cycle(tid, use_llm=False)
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
                f"You are Safe-Act's autonomous ResearchAgent governing tenant '{tenant_id}'. "
                "Follow this exact two-step scientific protocol using your tools:\n"
                "1. Call `inspect_tenant_drift_and_events` to verify live drift metrics and confirm unverified cancellations were excluded.\n"
                "2. Call `train_evaluate_and_audit_candidate` to fit the deterministic candidate model and verify the immutable PolicyAuditor ECA security regression gate.\n"
                "3. After reading both tool outputs, write a concise 2-sentence promotion recommendation citing exact holdout F1/FP/Brier improvements and confirming whether the ECA gate passed."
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
            agent_summary = f"Tool-orchestrator fallback triggered ({type(exc).__name__}); deterministic PolicyAuditor gate completed."

    # Deterministic guarantee: if the LLM skipped step 2, run it directly so PolicyAuditor always executes
    if "cycle" not in captured:
        train_evaluate_and_audit_candidate(tenant_id)

    result = dict(captured["cycle"])
    if agent_summary:
        result["research_agent_summary"] = agent_summary
    result["research_agent_model"] = model_name
    result["agent_tool_trace"] = tool_trace
    return result
