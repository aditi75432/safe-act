"""Credential-free unit tests for the reactor hardening (fail-closed, leases, ordering, single trigger)."""
from safe_act.gateway import event_reactor as er


def test_agent_failure_fails_closed_never_capture():
    for status, js in [(None, None), (500, None), (599, None), (200, {}), (200, {"proposal": {}})]:
        action, inj, src = er._resolve_proposal(status, js, agent_expected=True, dry_run=False)
        assert action == "hold_payment", (status, src)
    # Missing agent outside a dry run must not silently capture either
    assert er._resolve_proposal(None, None, agent_expected=False, dry_run=False)[0] == "hold_payment"
    # Only the explicit local dry-run stub may propose capture
    assert er._resolve_proposal(None, None, agent_expected=False, dry_run=True) == ("capture_payment", False, "local_stub")


def test_agent_failure_is_escalated_by_policy_not_auto_approved():
    action, inj, _ = er._resolve_proposal(500, None, agent_expected=True, dry_run=False)
    pol = er.evaluate_delegated_policy(action, 20.0, 0.05, "AUTHORIZED_PENDING_REVIEW", inj)
    assert pol["auto_approve"] is False and pol["decision"] == "ESCALATED"


def test_agent_proposal_is_passed_through_when_valid():
    action, inj, src = er._resolve_proposal(200, {"proposal": {"action": "capture_payment", "prompt_injection_detected": True}}, agent_expected=True, dry_run=False)
    assert (action, inj, src) == ("capture_payment", True, "agent")


def test_missing_or_bad_risk_is_treated_as_max_risk():
    assert er._effective_risk({}) == 1.0
    assert er._effective_risk({"ml_risk_score": None}) == 1.0
    assert er._effective_risk({"ml_risk_score": "n/a"}) == 1.0
    assert er._effective_risk({"ml_risk_score": 0.2}) == 0.2
    pol = er.evaluate_delegated_policy("capture_payment", 20.0, er._effective_risk({}), "AUTHORIZED_PENDING_REVIEW")
    assert pol["auto_approve"] is False


def test_lease_and_retry_rules():
    now = 10_000.0
    assert er._claimable({"status": "RECEIVED"}, now)
    assert not er._claimable({"status": "PROCESSING", "processing_started_at": now - 5, "attempts": 1}, now)
    assert er._claimable({"status": "PROCESSING", "processing_started_at": now - er.EVENT_LEASE_S - 1, "attempts": 1}, now)
    assert er._claimable({"status": "ERROR", "attempts": 1}, now)
    assert not er._claimable({"status": "ERROR", "attempts": er.EVENT_MAX_ATTEMPTS}, now)
    for done in ("COMPLETED", "ESCALATED", "DEAD_LETTER", "STALE_IGNORED", "SUPERSEDED"):
        assert not er._claimable({"status": done}, now)


def test_out_of_order_provider_events_are_stale():
    assert er._is_stale(100.0, 200.0) is True
    assert er._is_stale(200.0, 200.0) is False
    assert er._is_stale(300.0, 200.0) is False
    assert er._is_stale(100.0, None) is False


def test_only_one_event_type_triggers_the_investigation():
    assert er.ACTION_TRIGGER_EVENTS == {"PAYMENT.AUTHORIZATION.CREATED"}
    assert not (er.ACTION_TRIGGER_EVENTS & er.OBSERVE_ONLY_EVENTS)
    assert "CHECKOUT.ORDER.APPROVED" in er.OBSERVE_ONLY_EVENTS


def test_reactor_has_no_direct_actuator_effect_calls():
    import inspect
    src = inspect.getsource(er)
    # Every external effect must go through the ECA; only read-only provider queries are allowed directly.
    for forbidden in ("actuator.void_authorization", "actuator.capture", "actuator.execute_action", "actuator.refund"):
        assert forbidden not in src, forbidden