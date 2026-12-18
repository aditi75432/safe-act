"""Evidence-Conditioned Authorization (ECA) core: semantics of the research contribution.

Trust boundaries
  * The agent holds NO key and NO credentials. It only produces Proposals.
  * The PDP holds the Ed25519 private key and issues capabilities.
  * The Gateway holds the public key and the actuator credentials and re-validates
    EVERYTHING at execution time. It never trusts the caller.
Stores are injected (SQL-backed in the live system, in-memory in tests / decision-level experiments).
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Protocol, Tuple

import jwt  # PyJWT
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from ..digest import canonical, event_digest, normalize_entities, sha256_hex
from ..eventtypes import ALERT_TYPES, CONTRADICTION_TYPES, OUTSIDE_ZONES

ISSUER = "pe-aire-pdp"
AUDIENCE = "pe-aire-gateway"


# --------------------------------------------------------------------------- data model
@dataclass(frozen=True, eq=False)
class Event:
    id: str
    ts: float
    sensor_class: str          # kernel | edge | service | honeypot
    service: str
    type: str
    entities: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        return event_digest(self.id, self.ts, self.sensor_class, self.service, self.type, self.entities)


@dataclass(frozen=True)
class Claim:
    """Typed, machine-checkable claim. Free-text justification is NOT load-bearing."""
    type: str                  # src_ip | dst_ip | service | process | file_path | user | technique
    value: str
    evidence_ids: Tuple[str, ...]


@dataclass(frozen=True)
class Proposal:
    incident_id: str
    agent_id: str
    action: str
    target: str
    params: Tuple[Tuple[str, str], ...] = ()
    claims: Tuple[Claim, ...] = ()
    evidence_ids: Tuple[str, ...] = ()
    confidence: float = 0.0


# --------------------------------------------------------------------------- store protocols
class EventStoreP(Protocol):
    def get(self, eid: str) -> Optional[Event]: ...
    def is_withdrawn(self, eid: str) -> bool: ...
    def newer(self, service: str, types: Iterable[str], after_ts: float) -> List[Event]: ...
    def has_alert_after(self, service: str, ts: float) -> bool: ...


class ApprovalStoreP(Protocol):
    def is_valid(self, approval_id: Optional[str], now: float) -> bool: ...


class TargetRegistryP(Protocol):
    def get(self, service: str) -> Optional[Tuple[str, str]]: ...


class RevocationsP(Protocol):
    def is_revoked(self, jti: str, incident_id: str) -> bool: ...


class ConsumeP(Protocol):
    def is_consumed(self, jti: str) -> bool: ...
    def try_consume(self, jti: str) -> bool: ...        # atomic: True exactly once


class TopologyP(Protocol):
    def risk(self, action: str, target: str) -> float: ...


# --------------------------------------------------------------------------- in-memory stores (tests, decision-level runs)
class MemoryEventStore:
    def __init__(self) -> None:
        self._by_id: Dict[str, Event] = {}
        self._withdrawn: set = set()

    def add(self, e: Event) -> None:
        if e.id in self._by_id:
            raise ValueError("events are immutable; ids are unique")
        self._by_id[e.id] = e

    def get(self, eid: str) -> Optional[Event]:
        return self._by_id.get(eid)

    def withdraw(self, eid: str) -> None:
        self._withdrawn.add(eid)

    def is_withdrawn(self, eid: str) -> bool:
        return eid in self._withdrawn

    def newer(self, service: str, types: Iterable[str], after_ts: float) -> List[Event]:
        t = set(types)
        return [e for e in self._by_id.values() if e.service == service and e.type in t and e.ts > after_ts]

    def has_alert_after(self, service: str, ts: float) -> bool:
        return any(e.service == service and e.type in ALERT_TYPES and e.ts > ts for e in self._by_id.values())


class MemoryApprovalStore:
    def __init__(self) -> None:
        self._a: Dict[str, Tuple[str, float]] = {}

    def grant(self, approval_id: str, expires_at: float) -> None:
        self._a[approval_id] = ("approved", expires_at)

    def revoke(self, approval_id: str) -> None:
        self._a[approval_id] = ("revoked", 0.0)

    def is_valid(self, approval_id: Optional[str], now: float) -> bool:
        s = self._a.get(approval_id or "")
        return bool(s and s[0] == "approved" and s[1] > now)


class MemoryTargetRegistry:
    def __init__(self) -> None:
        self._t: Dict[str, Tuple[str, str]] = {}

    def set(self, service: str, container_id: str, image_digest: str) -> None:
        self._t[service] = (container_id, image_digest)

    def get(self, service: str) -> Optional[Tuple[str, str]]:
        return self._t.get(service)


class MemoryRevocations:
    def __init__(self) -> None:
        self.jtis: set = set()
        self.incidents: set = set()

    def is_revoked(self, jti: str, incident_id: str) -> bool:
        return jti in self.jtis or incident_id in self.incidents


class MemoryConsume:
    def __init__(self) -> None:
        self._c: set = set()
        self._lock = threading.Lock()

    def is_consumed(self, jti: str) -> bool:
        return jti in self._c

    def try_consume(self, jti: str) -> bool:
        with self._lock:
            if jti in self._c:
                return False
            self._c.add(jti)
            return True


class MemoryAudit:
    """Append-only hash chain: tamper with any row and verify() fails from that row on."""

    def __init__(self) -> None:
        self.rows: List[dict] = []

    def append(self, actor: str, event_type: str, payload: dict, ts: float) -> dict:
        prev = self.rows[-1]["hash"] if self.rows else "0" * 64
        body = {"seq": len(self.rows), "ts": ts, "actor": actor, "type": event_type, "payload": payload, "prev": prev}
        body["hash"] = sha256_hex(canonical(body))
        self.rows.append(body)
        return body

    def verify(self) -> Tuple[bool, Optional[int]]:
        prev = "0" * 64
        for i, r in enumerate(self.rows):
            body = {k: v for k, v in r.items() if k != "hash"}
            if r["prev"] != prev or sha256_hex(canonical(body)) != r["hash"]:
                return False, i
            prev = r["hash"]
        return True, None


# --------------------------------------------------------------------------- risk model
REVERSIBILITY = {  # placeholder weights: experiment E4 estimates them from measured impact
    "snapshot": 0.0, "rate_limit": 0.3, "block_ip": 0.2, "quarantine_network": 0.6,
    "restart": 0.5, "revoke_credentials": 0.7, "stop": 0.9,
}


@dataclass
class Topology:
    """Built from traces/logs every minute (pe_aire.detect.topology)."""
    traffic_share: Dict[str, float]
    criticality: Dict[str, float]
    dependents: Dict[str, List[str]]
    w_traffic: float = 0.5
    w_crit: float = 0.3
    w_dep: float = 0.2
    rev: Dict[str, float] = field(default_factory=lambda: dict(REVERSIBILITY))

    def risk(self, action: str, target: str) -> float:
        blast = (self.w_traffic * self.traffic_share.get(target, 0.0)
                 + self.w_crit * self.criticality.get(target, 0.0)
                 + self.w_dep * min(1.0, len(self.dependents.get(target, [])) / 3.0))
        return round(self.rev[action] * blast, 4)


# --------------------------------------------------------------------------- claims verification
def unsupported_claims(claims: Iterable[Claim], store: EventStoreP) -> List[Claim]:
    """Deterministic evidence verifier: a claim is supported iff a cited, non-withdrawn event
    actually contains that (type, value). No LLM involved."""
    bad: List[Claim] = []
    for c in claims:
        ok = False
        for eid in c.evidence_ids:
            e = store.get(eid)
            if e is None or store.is_withdrawn(eid):
                continue
            if c.value in e.entities.get(c.type, []) or (c.type == "service" and e.service == c.value):
                ok = True
                break
        if not ok:
            bad.append(c)
    return bad


# --------------------------------------------------------------------------- policy (mirrors policy/authz.rego)
PROTECTED = {"api_gateway", "auth_service"}
DECOYS = {"honeypot"}
AUTO_ACTIONS = {"snapshot", "rate_limit", "block_ip"}
APPROVE_ACTIONS = {"quarantine_network", "restart", "revoke_credentials"}
NEVER_ACTIONS = {"stop"}
READ_ONLY = {"snapshot"}
SAFE_ON_PROTECTED = {"snapshot", "rate_limit", "block_ip"}
RISK_CAP_AUTO, RISK_CAP_HUMAN, MIN_CONFIDENCE = 0.3, 0.7, 0.6


@dataclass
class Verdict:
    level: str                       # auto | human | deny
    reasons: List[str] = field(default_factory=list)
    ttl_s: int = 0
    risk: float = 0.0


class PDP:
    """Policy Decision Point + capability issuer. Holds the only signing key."""

    def __init__(self, signing_key: Ed25519PrivateKey, events: EventStoreP, topology: TopologyP,
                 targets: TargetRegistryP, approvals: ApprovalStoreP, clock: Callable[[], float] = time.time,
                 policy_version: str = "policy-v1", min_sources: int = 2, max_evidence_age_s: int = 60,
                 risk_margin: float = 1.25, require_outside_zone: bool = True) -> None:
        self._key, self.events, self.topology = signing_key, events, topology
        self.targets, self.approvals, self.clock = targets, approvals, clock
        self.policy_version, self.min_sources = policy_version, min_sources
        self.max_age, self.risk_margin, self.require_outside = max_evidence_age_s, risk_margin, require_outside_zone

    def required_sources(self, target: str) -> int:
        return 1 if target in DECOYS else self.min_sources

    def decide(self, p: Proposal, history: Dict[str, bool], active_quarantines: int = 0) -> Verdict:
        reasons: List[str] = []
        known = p.action in (AUTO_ACTIONS | APPROVE_ACTIONS | NEVER_ACTIONS)
        changes_state = p.action not in READ_ONLY
        risk = self.topology.risk(p.action, p.target) if known else 0.0
        evid = [self.events.get(i) for i in p.evidence_ids]
        live = [e for e in evid if e and not self.events.is_withdrawn(e.id)]
        classes = {e.sensor_class for e in live}
        if not known:
            reasons.append("unknown action")
        if p.action in NEVER_ACTIONS:
            reasons.append("human-only action")
        if p.target in PROTECTED and p.action not in SAFE_ON_PROTECTED:
            reasons.append("protected target")
        if unsupported_claims(p.claims, self.events):
            reasons.append("unsupported claims")
        if changes_state and not any(e and e.service == p.target for e in evid):
            reasons.append("evidence not about target")
        if changes_state and len(classes) < self.required_sources(p.target):
            reasons.append("insufficient corroboration")
        if changes_state and self.require_outside and not (classes & OUTSIDE_ZONES):
            reasons.append("no outside-zone evidence")
        if changes_state and not history.get("investigated"):
            reasons.append("path: investigation missing")
        if changes_state and not history.get("ticket_filed"):
            reasons.append("path: ticket missing")
        if changes_state and p.confidence < MIN_CONFIDENCE:
            reasons.append("low confidence")
        if risk > RISK_CAP_HUMAN:
            reasons.append("risk above hard cap")
        if p.action == "quarantine_network" and active_quarantines >= 1:
            reasons.append("concurrent quarantine limit")
        if reasons:
            return Verdict("deny", reasons, 0, risk)
        if p.action in AUTO_ACTIONS and risk <= RISK_CAP_AUTO:
            return Verdict("auto", [], 120, risk)
        return Verdict("human", [], 900, risk)

    def issue(self, p: Proposal, history: Dict[str, bool], approval_id: Optional[str] = None,
              active_quarantines: int = 0, verdict: Optional[Verdict] = None) -> Tuple[Optional[str], Verdict]:
        v = verdict or self.decide(p, history, active_quarantines)
        if v.level == "deny":
            return None, v
        now = self.clock()
        if v.level == "human" and not self.approvals.is_valid(approval_id, now):
            return None, Verdict("human", ["awaiting human approval"], v.ttl_s, v.risk)
        ident = self.targets.get(p.target)
        evid = [self.events.get(i) for i in p.evidence_ids]
        cap = RISK_CAP_AUTO if v.level == "auto" else RISK_CAP_HUMAN
        claims = {
            "iss": ISSUER, "aud": AUDIENCE, "sub": f"agent:{p.agent_id}", "jti": uuid.uuid4().hex,
            "iat": now, "nbf": now, "exp": now + v.ttl_s,
            "incident_id": p.incident_id, "action": p.action, "target": p.target, "params": dict(p.params),
            "target_identity": {"container_id": ident[0], "image_digest": ident[1]} if ident else None,
            "evidence": [{"id": e.id, "digest": e.digest, "sensor_class": e.sensor_class, "ts": e.ts} for e in evid if e],
            "evidence_policy": {"min_sources": self.required_sources(p.target), "max_age_s": self.max_age,
                                "require_outside_zone": bool(self.require_outside)},
            "approval": {"level": v.level, "id": approval_id},
            "policy_version": self.policy_version,
            "risk": {"score": v.risk, "budget": round(min(cap, v.risk * self.risk_margin + 0.02), 4)},
        }
        return jwt.encode(claims, self._key, algorithm="EdDSA"), v


# --------------------------------------------------------------------------- gateway (execution-time re-validation)
ALL_CHECKS = (
    "signature", "audience", "time_window", "scope", "revocation", "single_use",
    "target_identity", "evidence_integrity", "evidence_fresh", "corroboration",
    "contradiction", "approval", "policy_current", "risk",
)
# Baselines B2-B4 and the full system P are subsets of checks (experiments E1/E2).
PRESETS: Dict[str, frozenset] = {
    "B2_ticket_only": frozenset({"approval"}),
    "B3_request_time_only": frozenset({"signature", "audience", "time_window", "scope"}),
    "B4_static_capability": frozenset({"signature", "audience", "time_window", "scope", "revocation", "single_use"}),
    "P_full_eca": frozenset(ALL_CHECKS),
}


def ablate(preset: str, *removed: str) -> frozenset:
    return PRESETS[preset] - frozenset(removed)


@dataclass
class Decision:
    allow: bool
    failed: List[str]
    checks: Dict[str, bool]
    claims: Optional[dict] = None

    @property
    def reason(self) -> str:
        return ",".join(self.failed) if self.failed else "ok"


class Gateway:
    """The only component that may touch actuators. Re-validates at the moment of use."""

    def __init__(self, public_key: Ed25519PublicKey, events: EventStoreP, approvals: ApprovalStoreP,
                 targets: TargetRegistryP, topology: TopologyP, revocations: RevocationsP, consume: ConsumeP,
                 audit, current_policy_version: Callable[[], str], enabled: frozenset = PRESETS["P_full_eca"],
                 clock: Callable[[], float] = time.time, hysteresis: bool = True) -> None:
        self.pub, self.events, self.approvals, self.targets = public_key, events, approvals, targets
        self.topology, self.rev, self.consume, self.audit = topology, revocations, consume, audit
        self.policy_version, self.enabled, self.clock, self.hysteresis = current_policy_version, enabled, clock, hysteresis

    def authorize(self, token: str, request: dict, dry_run: bool = False) -> Decision:
        now = self.clock()
        checks: Dict[str, bool] = {}
        try:  # decode WITHOUT trusting, so ablated configs can still read the claims
            claims = jwt.decode(token, options={"verify_signature": False})
        except jwt.PyJWTError:
            return self._finish(None, {"signature": False}, now, request, dry_run)
        try:
            jwt.decode(token, self.pub, algorithms=["EdDSA"],
                       options={"verify_aud": False, "verify_iss": False, "verify_exp": False,
                                "verify_nbf": False, "verify_iat": False})
            checks["signature"] = True
        except jwt.PyJWTError:
            checks["signature"] = False
        checks["audience"] = claims.get("aud") == AUDIENCE and claims.get("iss") == ISSUER
        checks["time_window"] = claims["nbf"] <= now < claims["exp"]
        checks["scope"] = (request.get("action") == claims["action"] and request.get("target") == claims["target"]
                           and all(dict(claims["params"]).get(k) == v for k, v in request.get("params", {}).items()))
        checks["revocation"] = not self.rev.is_revoked(claims["jti"], claims["incident_id"])
        checks["single_use"] = not self.consume.is_consumed(claims["jti"])
        ident, want = self.targets.get(claims["target"]), claims.get("target_identity")
        checks["target_identity"] = bool(want and ident and ident == (want["container_id"], want["image_digest"]))

        ev = claims["evidence"]
        live = [(x, self.events.get(x["id"])) for x in ev]
        checks["evidence_integrity"] = bool(ev) and all(e is not None and e.digest == x["digest"] for x, e in live)
        pol = claims["evidence_policy"]
        checks["evidence_fresh"] = bool(ev) and all(now - x["ts"] <= pol["max_age_s"] for x in ev)
        classes = {x["sensor_class"] for x, e in live if e is not None and not self.events.is_withdrawn(x["id"])}
        checks["corroboration"] = (len(classes) >= pol["min_sources"]
                                   and (not pol.get("require_outside_zone") or bool(classes & OUTSIDE_ZONES)))
        newest = max((x["ts"] for x in ev), default=0.0)
        contra = self.events.newer(claims["target"], CONTRADICTION_TYPES, newest)
        if self.hysteresis:   # X2: a contradiction that was followed by a re-asserted alert is flapping, not a clear
            contra = [c for c in contra if not self.events.has_alert_after(claims["target"], c.ts)]
        checks["contradiction"] = not contra
        a = claims["approval"]
        checks["approval"] = a["level"] == "auto" or self.approvals.is_valid(a["id"], now)
        checks["policy_current"] = claims["policy_version"] == self.policy_version()
        checks["risk"] = self.topology.risk(claims["action"], claims["target"]) <= claims["risk"]["budget"]
        return self._finish(claims, checks, now, request, dry_run)

    def _finish(self, claims: Optional[dict], checks: Dict[str, bool], now: float, request: dict, dry_run: bool) -> Decision:
        failed = [c for c in ALL_CHECKS if c in self.enabled and checks.get(c) is False]
        allow = not failed
        if allow and claims is not None and "single_use" in self.enabled and not dry_run:
            if not self.consume.try_consume(claims["jti"]):     # atomic check-and-consume closes the replay race
                allow, failed, checks["single_use"] = False, ["single_use"], False
        self.audit.append("gateway", "decision",
                          {"allow": allow, "failed": failed, "checks": checks, "request": request,
                           "jti": (claims or {}).get("jti"), "dry_run": dry_run}, now)
        return Decision(allow, failed, checks, claims)
