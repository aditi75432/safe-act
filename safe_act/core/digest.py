"""Canonical hashing shared by the normalizer and the gateway.
A mismatch between the two would break gateway check 8 (evidence_integrity), so there is
exactly one implementation, covered by tests/test_digest.py with fixed test vectors."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, Optional


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def normalize_entities(entities: Optional[Dict[str, Any]]) -> Dict[str, list]:
    out: Dict[str, list] = {}
    for k, v in sorted((entities or {}).items()):
        vals: Iterable = v if isinstance(v, (list, tuple, set)) else [v]
        out[k] = sorted({str(x) for x in vals})
    return out


def event_digest(id: str, ts: float, sensor_class: str, service: Optional[str], type: str,
                 entities: Optional[Dict[str, Any]]) -> str:
    return sha256_hex(canonical([id, f"{float(ts):.6f}", sensor_class, service or "", type, normalize_entities(entities)]))
