"""Public Zero-Login Fintech Operations Console & Rate-Limited API Gateway Proxy.

Feature overview & use cases:
- Serves the real-time Safe-Act web UI (`safe_act/ui/index.html`) with zero
  credentials mounted in this container (no Gemini key, no Ed25519 keys, no
  PayPal secrets).
- Proxies browser calls cleanly to `CONTROL_URL` and `AGENT_URL` so the Tier-1
  ADK agent service remains private and internal on Cloud Run.
- Enforces a per-IP sliding-window rate limit on live Gemini investigations to
  respect temporary hackathon quota guardrails.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from safe_act.config import get_logger, get_settings, log_event

logger = get_logger("safe_act.ui.dashboard_app")

app = FastAPI(title="Safe-Act Public Fintech Operations Console", version="1.0.0")

UI_HTML_PATH = Path(__file__).resolve().parent / "index.html"
MAX_AGENT_CALLS_PER_HOUR = int(os.getenv("MAX_AGENT_CALLS_PER_HOUR", "30"))
_agent_hits: dict[str, deque[float]] = defaultdict(deque)


def _check_rate_limit(client_ip: str) -> None:
    """Enforce sliding 1-hour rate cap on live Gemini agent investigations."""
    now = time.time()
    q = _agent_hits[client_ip]
    while q and (now - q[0]) > 3600.0:
        q.popleft()
    if len(q) >= MAX_AGENT_CALLS_PER_HOUR:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit reached ({MAX_AGENT_CALLS_PER_HOUR} live Gemini runs/hour per IP).",
        )
    q.append(now)


def _cloud_run_id_headers(target_url: str) -> dict[str, str]:
    """Attach Google ID token automatically when calling private Cloud Run services."""
    if not target_url.startswith("https://") or ".run.app" not in target_url:
        return {}
    try:
        import google.auth.transport.requests
        import google.oauth2.id_token

        req = google.auth.transport.requests.Request()
        token = google.oauth2.id_token.fetch_id_token(req, target_url)
        return {"Authorization": f"Bearer {token}"}
    except Exception:
        return {}


@app.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "service": "safe-act-dashboard",
        "has_secrets": False,
        "control_url": s.control_url,
        "agent_url": s.agent_url,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(UI_HTML_PATH.read_text(encoding="utf-8"))


@app.api_route("/api/control/{path:path}", methods=["GET", "POST"])
async def proxy_control(path: str, request: Request) -> JSONResponse:
    settings = get_settings()
    base = settings.control_url.rstrip("/")
    url = f"{base}/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    headers = _cloud_run_id_headers(base)
    if request.headers.get("x-staff-token"):
        headers["X-Staff-Token"] = request.headers["x-staff-token"]
    body = await request.body()
    if body:
        headers["Content-Type"] = "application/json"
    async with httpx.AsyncClient(timeout=45.0) as client:
        resp = await client.request(request.method, url, content=body if body else None, headers=headers)
    try:
        payload = resp.json()
    except Exception:
        payload = {"detail": resp.text}
    return JSONResponse(status_code=resp.status_code, content=payload)


@app.post("/api/agent/investigate")
async def proxy_agent_investigate(request: Request) -> JSONResponse:
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(client_ip)
    settings = get_settings()
    base = settings.agent_url.rstrip("/")
    payload = await request.json()
    # Ensure private agent talks to the configured control plane URL
    payload.setdefault("control_url", settings.control_url)
    headers = {"Content-Type": "application/json", **_cloud_run_id_headers(base)}
    log_event(logger, "dashboard_trigger_investigate", tx_id=payload.get("tx_id"), mode=payload.get("mode"), ip=client_ip)
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(f"{base}/investigate", json=payload, headers=headers)
    try:
        payload = resp.json()
    except Exception:
        payload = {"detail": resp.text}
    return JSONResponse(status_code=resp.status_code, content=payload)
