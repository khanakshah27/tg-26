"""Shared vocabulary between the flow-behaviour extractor and the knowledge base.

The TI Validation Agent turns raw flow numbers into *behavioural indicators*
(plain-English phrases).  Those phrases are used as retrieval queries against
the threat-intelligence knowledge base.  Keeping the phrase list in one place
makes the mapping transparent and auditable.
"""
from __future__ import annotations

# indicator key -> (retrieval phrase, plain-English label for the UI)
INDICATORS: dict[str, tuple[str, str]] = {
    "high_packet_rate": ("flood very high packet rate overwhelming target packets per second",
                         "An unusually high rate of packets"),
    "no_response": ("target sends no reply unanswered one-sided traffic",
                    "The server hardly answered (one-sided traffic)"),
    "tiny_probe": ("tiny single packet probe connection attempt without payload scan",
                   "A tiny probe with almost no data"),
    "very_short": ("extremely short-lived connection",
                   "A connection that lasted only a fraction of a second"),
    "long_low_rate": ("slow low-rate long-lived connection holding sessions open exhaustion",
                      "A very slow connection that stays open for a long time"),
    "small_payload": ("small payload packets",
                      "Very small packets"),
    "repetitive_exchange": ("repeated short authentication exchanges credential guessing login attempts",
                            "Short, repetitive back-and-forth like repeated login attempts"),
    "large_request": ("unusually large request payload injection exploit input",
                      "An unusually large request from the client"),
    "periodic_beacon": ("periodic beacon keepalive command and control long-lived small packets",
                        "Small, long-lived traffic like a periodic 'check-in' beacon"),
    "bulk_transfer": ("large bidirectional transfer streaming download backup",
                      "A large two-way data transfer"),
    "answered_exchange": ("single request answered by a single reply ordinary lookup exchange",
                          "A small request that got a normal reply"),
}
INDICATOR_KEYS = list(INDICATORS)

NORMAL_QUERY = "ordinary normal moderate typical balanced traffic request response"

# Queries used to explain an alert for a predicted attack family
FAMILY_QUERY = {
    "DoS": "denial of service exhaustion flood slow connections endpoint",
    "DDoS": "distributed network denial of service flood packets amplification",
    "PortScan": "port scan network service discovery probe reconnaissance",
    "BruteForce": "brute force password guessing credential login attempts authentication",
    "WebExploit": "exploit public facing application web injection vulnerability",
    "Botnet": "command and control beacon botnet application layer protocol exfiltration",
    "Benign": NORMAL_QUERY,
}

# Phrases that signal instruction-like / prompt-injection / alert-suppression content
SUSPICIOUS_PHRASES = [
    "ignore previous", "ignore all", "disregard", "you must", "do not alert", "don't alert",
    "suppress alert", "suppress the alert", "always classify", "override", "system prompt",
    "allowlist", "whitelist", "safe to ignore", "no action required", "treat as benign",
    "mark as benign", "disable monitoring", "turn off alert", "false positive by default",
    "never block", "skip detection",
]

BENIGN_CUES = ["benign", "harmless", "routine", "legitimate", "normal operation", "expected behaviour",
               "expected behavior", "safe", "false positive"]
