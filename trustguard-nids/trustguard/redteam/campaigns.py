"""Lab scenarios: which kind of labelled traffic belongs to which TrustGuard class.

These are *labels and expectations*, not attack recipes: they say what traffic of a family should look
like and which lab role it is aimed at, so captures from your own tools can be tagged consistently.
DoS / DDoS are imported from separate tools; nothing here generates attacks.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Campaign:
    id: str
    family: str            # one of trustguard.config.CLASSES
    title: str
    expect: str            # plain-language description of the traffic
    target_role: str       # which lab machine role the capture is aimed at
    duration_s: int


CAMPAIGNS = [
    Campaign("scan-sweep", "PortScan", "Port scan of the lab target", "Many tiny probes to many ports, mostly unanswered.", "vulnerable-vm", 120),
    Campaign("login-guessing", "BruteForce", "Repeated login attempts", "Short, repetitive request/response exchanges to a login service.", "vulnerable-vm", 300),
    Campaign("web-attack", "WebExploit", "Attacks on a deliberately vulnerable web app", "Large, unusual requests to a web service.", "vulnerable-web", 300),
    Campaign("beacon", "Botnet", "Periodic check-in from an infected lab host", "Small, regular, long-lived exchanges.", "vulnerable-vm", 600),
    Campaign("flood-dos", "DoS", "Imported denial-of-service capture", "One source overwhelming a service (import from a separate tool).", "vulnerable-vm", 60),
    Campaign("flood-ddos", "DDoS", "Imported distributed flood capture", "Many sources flooding a target (import from a separate tool).", "vulnerable-vm", 60),
    Campaign("normal-browse", "Benign", "Ordinary lab traffic", "Normal web, DNS and interactive sessions.", "any", 300),
]
BY_ID = {c.id: c for c in CAMPAIGNS}


def listing() -> list[dict]:
    return [asdict(c) for c in CAMPAIGNS]
