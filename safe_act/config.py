"""Centralized configuration and structured JSON logging for Safe-Act.

All model identifiers, backend selectors, storage paths, risk thresholds, and
service URLs are grouped here so local runs (DuckDB/SQLite) and Google Cloud
Run deployments (BigQuery/Firestore/Secret Manager) share one deterministic
configuration surface without hardcoded secrets.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load .env for local runs; Cloud Run injects env vars & Secret Manager directly.
load_dotenv(override=False)

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings resolved from environment variables."""

    env: str = os.getenv("SAFE_ACT_ENV", "local")
    data_backend: str = os.getenv("DATA_BACKEND", "duckdb")        # duckdb | bigquery
    store_backend: str = os.getenv("STORE_BACKEND", "sqlite")      # sqlite | firestore
    key_backend: str = os.getenv("KEY_BACKEND", "local")           # local | secret_manager

    # Google Cloud
    gcp_project_id: str = os.getenv("GCP_PROJECT_ID", "")
    gcp_region: str = os.getenv("GCP_REGION", "asia-south1")
    bq_dataset: str = os.getenv("BQ_DATASET", "safe_act")
    gcs_bucket: str = os.getenv("GCS_BUCKET", "")

    # Real Vesta Parquet / CSV paths (local)
    vesta_tx_parquet: str = os.getenv(
        "VESTA_TX_PARQUET", "/mnt/d/Downloads-D/safe-act-data/train_transaction.parquet"
    )
    vesta_id_parquet: str = os.getenv(
        "VESTA_ID_PARQUET", "/mnt/d/Downloads-D/safe-act-data/train_identity.parquet"
    )
    local_sqlite_path: str = os.getenv("LOCAL_SQLITE_PATH", "/tmp/safe_act.db")

    # Gemini API (centralized model IDs & safety caps)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_primary_model: str = os.getenv("GEMINI_PRIMARY_MODEL", "gemini-4-hydrogen")
    gemini_fast_model: str = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "6"))
    gemini_temperature: float = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))

    # PayPal Sandbox Orders v2
    paypal_env: str = os.getenv("PAYPAL_ENV", "sandbox")
    paypal_client_id: str = os.getenv("PAYPAL_CLIENT_ID", "")
    paypal_client_secret: str = os.getenv("PAYPAL_CLIENT_SECRET", "")

    # Service-to-service URLs & tokens
    control_url: str = os.getenv("CONTROL_URL", "http://127.0.0.1:8001")
    agent_url: str = os.getenv("AGENT_URL", "http://127.0.0.1:8002")
    admin_token: str = os.getenv("SAFE_ACT_ADMIN_TOKEN", "dev-admin-token")

    # Calibrated ML triage & ECA risk bands
    ml_escalate_threshold: float = float(os.getenv("ML_ESCALATE_THRESHOLD", "0.25"))
    eca_auto_max_risk: float = float(os.getenv("ECA_AUTO_MAX_RISK", "0.35"))
    eca_human_max_risk: float = float(os.getenv("ECA_HUMAN_MAX_RISK", "0.85"))


def get_settings() -> Settings:
    """Return current runtime Settings instance."""
    return Settings()


class JsonFormatter(logging.Formatter):
    """Structured JSON formatter compatible with Google Cloud Logging."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "severity": record.levelname,
            "ts": round(time.time(), 4),
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "structured", None)
        if isinstance(extra_data, dict):
            payload.update(extra_data)
        return json.dumps(payload, default=str)


def get_logger(name: str) -> logging.Logger:
    """Return a logger emitting structured JSON to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """Emit a structured INFO log entry stripping any secret-like fields."""
    redacted = {}
    for k, v in fields.items():
        lk = k.lower()
        if any(s in lk for s in ("secret", "key", "password", "token")) and "token_count" not in lk and "tokens" not in lk:
            redacted[k] = "[REDACTED]"
        else:
            redacted[k] = v
    logger.info(event, extra={"structured": {"event": event, **redacted}})
