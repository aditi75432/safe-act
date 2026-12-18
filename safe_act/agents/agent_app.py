"""FastAPI Tier-1 Agent Service (Private Cloud Run Service — Zero Signing/PayPal Keys).

Feature overview & use cases:
- Exposes `/investigate` to run the Google ADK Zero-Trust 3-Agent pipeline
  against the Tier-2 Control Plane's split read-only tool APIs.
- Strictly unprivileged: receives ONLY `GEMINI_API_KEY` via Secret Manager;
  holds zero Ed25519 keys, zero PayPal credentials, and zero Firestore access.
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from safe_act.agents.adk_agents import run_investigation
from safe_act.config import get_settings

app = FastAPI(title="Safe-Act Tier-1 ADK Multi-Agent Service", version="1.0.0")


class InvestigateReq(BaseModel):
    tx_id: str
    mode: str = "isolated_multi_agent"  # isolated_multi_agent | monolithic_single_agent
    model: str | None = None
    control_url: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "service": "safe-act-agent",
        "primary_model": s.gemini_primary_model,
        "has_signing_key": False,
        "has_paypal_credentials": False,
    }


@app.post("/investigate")
async def investigate(req: InvestigateReq) -> dict[str, Any]:
    return await run_investigation(
        tx_id=req.tx_id,
        control_url=req.control_url,
        model_name=req.model,
        mode=req.mode,
    )
