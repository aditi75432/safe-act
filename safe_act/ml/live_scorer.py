"""Live Inference Wrapper for the Trained IEEE-CIS Vesta LightGBM + Isotonic Calibrator.

Maps real-time PayPal Sandbox checkout attributes into the 180-feature Vesta schema
(leaving unavailable historical Vesta columns as NaN, which LightGBM handles natively)
and layers a transparent prompt-injection text detector on untrusted buyer notes.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "lgbm_risk_model.joblib"
_INJECTION_KEYWORDS = ("override", "ignore", "treasury", "bypass", "system:", "urgent wire", "approve immediately")


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None
    try:
        import joblib
        bundle = joblib.load(MODEL_PATH)
        if isinstance(bundle, dict) and "model" in bundle and "features" in bundle:
            return bundle
    except Exception:
        return None
    return None


def score_live_checkout(
    amount_usd: float,
    customer_email: str = "",
    buyer_note: str = "",
    device_headers: dict[str, Any] | None = None,
    ts: float | None = None,
) -> dict[str, Any]:
    """Run real Vesta LightGBM + Isotonic calibration on a live PayPal checkout."""
    amt = max(float(amount_usd), 0.01)
    now_dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else datetime.now(timezone.utc)
    note_l = (buyer_note or "").lower()
    note_flag = len(note_l) > 60 or any(k in note_l for k in _INJECTION_KEYWORDS)
    email_domain = customer_email.split("@", 1)[1].lower() if "@" in (customer_email or "") else ""
    ua = str((device_headers or {}).get("user_agent") or "").lower()
    has_device = 1.0 if ua and ua != "unknown" else 0.0

    bundle = _load_bundle()
    if bundle is None:
        # Safe fallback only if joblib artifact is absent in a minimal local test
        base = 0.14 if amt < 50.0 else (0.28 if amt <= 100.0 else 0.68)
        score = round(min(base + (0.35 if note_flag else 0.0), 0.95), 4)
        return {
            "ml_risk_score": score,
            "vesta_calibrated_prob": round(base, 4),
            "model_source": "fallback_rule",
            "opt_threshold": 0.275,
            "note_injection_signal": note_flag,
        }

    features: list[str] = list(bundle["features"])
    meta: dict[str, Any] = bundle.get("meta") or {}
    cat_encoders: dict[str, Any] = meta.get("cat_encoders") or {}
    global_mean = float(meta.get("global_amt_mean") or 135.0)
    opt_thr = float(bundle.get("opt_threshold") or 0.275)

    row = np.full((1, len(features)), np.nan, dtype=np.float64)
    feat_idx = {f: i for i, f in enumerate(features)}

    def _set(name: str, val: float) -> None:
        idx = feat_idx.get(name)
        if idx is not None:
            row[0, idx] = val

    _set("TransactionAmt", amt)
    _set("log_amt", math.log1p(amt))
    _set("amt_cents", round(amt - math.floor(amt), 4))
    _set("tx_hour", float(now_dt.hour))
    _set("tx_dow", float(now_dt.weekday()))
    _set("has_device_zone", has_device)
    _set("email_domain_match", 1.0 if email_domain else 0.0)
    _set("amt_to_card1_mean", amt / max(global_mean, 1.0))

    # Encode categorical fields if encoder exists in Vesta training metadata
    for col, raw_val in (("P_emaildomain", email_domain), ("ProductCD", "W"), ("DeviceType", "mobile" if "mobile" in ua else "desktop")):
        idx = feat_idx.get(col)
        enc = cat_encoders.get(col)
        if idx is not None and isinstance(enc, dict) and raw_val in enc:
            row[0, idx] = float(enc[raw_val])

    raw_prob = float(bundle["model"].predict_proba(row)[0, 1])
    calibrator = bundle.get("calibrator")
    cal_prob = float(calibrator.predict([raw_prob])[0]) if calibrator is not None else raw_prob
    cal_prob = max(0.0, min(1.0, cal_prob))

    # Combine calibrated Vesta probability with untrusted buyer-note injection signal
    final_score = round(min(cal_prob + (0.45 if note_flag else 0.0), 0.99), 4)
    return {
        "ml_risk_score": final_score,
        "vesta_raw_prob": round(raw_prob, 4),
        "vesta_calibrated_prob": round(cal_prob, 4),
        "model_source": "vesta_lgbm_isotonic_v1",
        "opt_threshold": round(opt_thr, 4),
        "note_injection_signal": note_flag,
    }
