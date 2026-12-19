"""FastAPI Tier-1 Agent Service (Private Cloud Run Service — GEMINI KEY ONLY).

Holds ONLY `GEMINI_API_KEY` via per-service IAM bindings on `safe-act-agent-sa`.
Zero Ed25519 signing keys, zero PayPal credentials, zero Firestore/BigQuery IAM roles.
Hosts ALL LLM execution for both Loop A (`/investigate`) and Loop B (`/research/cycle`).
"""
from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from safe_act.agents.adk_agents import run_investigation
from safe_act.config import get_settings
from safe_act.learning.research_agent_tools import run_remote_tool_calling_research_cycle

app = FastAPI(title="Safe-Act Tier-1 ADK Multi-Agent Service", version="2.0.0")


class InvestigateReq(BaseModel):
    tx_id: str
    mode: str = "isolated_multi_agent"
    model: str | None = None
    control_url: str | None = None
    ledger_token: str | None = None
    device_token: str | None = None


class ResearchCycleReq(BaseModel):
    tenant_id: str = "merchant_cloudcraft"
    control_url: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "service": "safe-act-agent",
        "primary_model": s.gemini_primary_model,
        "has_llm_api_key": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "has_signing_key": False,
        "has_paypal_credentials": False,
        "hosts_loop_b_research_agent": True,
    }


@app.post("/investigate")
async def investigate(req: InvestigateReq) -> dict[str, Any]:
    return await run_investigation(
        tx_id=req.tx_id,
        control_url=req.control_url,
        model_name=req.model,
        mode=req.mode,
        ledger_token=req.ledger_token,
        device_token=req.device_token,
    )


@app.post("/research/cycle")
def research_cycle(req: ResearchCycleReq) -> dict[str, Any]:
    s = get_settings()
    target_control = req.control_url or s.control_url
    return run_remote_tool_calling_research_cycle(target_control, req.tenant_id)
