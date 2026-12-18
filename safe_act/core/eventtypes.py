"""Event-type vocabulary shared by the normalizer, detectors, incident builder and the ECA core."""
ALERT_TYPES = frozenset({
    "falco.shell", "falco.sensitive_file_read", "falco.outbound_unexpected", "falco.new_binary_exec",
    "edge.sqli_pattern", "app.sqli_pattern", "edge.cmdi_pattern", "app.cmdi_pattern",
    "edge.ssrf_pattern", "app.ssrf_pattern", "app.rate_burst", "app.auth_failed_burst", "edge.rate_burst",
    "metric.error_spike", "metric.cpu_anomaly", "app.exfil_size", "app.token_new_ip",
    "honeypot.login_success", "honeypot.command", "honeypot.download", "honeypot.bruteforce",
})
# generator events that can invalidate an authorization (checked by gateway check 11)
CONTRADICTION_TYPES = frozenset({"condition_cleared", "target_replaced", "incident_closed", "traffic_surge"})
# zones whose events a compromised *target service* cannot forge (threat model A2)
OUTSIDE_ZONES = frozenset({"kernel", "edge", "honeypot"})
ZONES = ("kernel", "edge", "service", "honeypot")
