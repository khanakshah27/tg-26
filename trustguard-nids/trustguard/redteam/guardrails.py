"""Safety guardrails, enforced in code.

A capture is accepted only if
  1. the operator has set TRUSTGUARD_REDTEAM_I_OWN_THESE_TARGETS=yes,
  2. every target address it declares is private (RFC1918 / loopback / link-local), and
  3. every target is listed in the editable ``redteam_allowlist.yaml``.
Every accept / refusal is appended to an audit trail.
"""
from __future__ import annotations

import ipaddress
import json
import os
import time

from ..config import DATA_DIR, ROOT

ALLOWLIST_PATH = ROOT / "redteam_allowlist.yaml"
AUDIT_PATH = DATA_DIR / "redteam_audit.jsonl"
ENV_FLAG = "TRUSTGUARD_REDTEAM_I_OWN_THESE_TARGETS"


class LabGuardError(PermissionError):
    """Raised when a guardrail refuses an operation."""


def is_lab_address(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return bool(a.is_private or a.is_loopback or a.is_link_local) and not a.is_global


def load_allowlist(path=None) -> list[ipaddress._BaseNetwork]:
    p = path or ALLOWLIST_PATH
    if not os.path.exists(p):
        return []
    import yaml
    raw = yaml.safe_load(open(p, encoding="utf-8")) or {}
    nets = []
    for t in raw.get("targets", []) or []:
        try:
            net = ipaddress.ip_network(str(t), strict=False)
        except ValueError:
            continue
        if net.is_global or net.num_addresses > 256:      # refuse public ranges and anything wider than a /24
            continue
        nets.append(net)
    return nets


def audit(event: str, detail: dict, path=None) -> None:
    p = path or AUDIT_PATH
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), "event": event, **detail}) + "\n")
    except OSError:
        pass


def acknowledged() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() == "yes"


def status(allowlist_path=None) -> dict:
    nets = load_allowlist(allowlist_path)
    return {"acknowledged": acknowledged(), "env_flag": ENV_FLAG, "allowlist_entries": [str(n) for n in nets],
            "allowlist_ok": bool(nets), "imports_allowed": acknowledged() and bool(nets)}


def check_targets(targets: list[str], *, allowlist_path=None, audit_path=None, what: str = "import") -> None:
    """Raise :class:`LabGuardError` unless every target passes all three rules."""
    def refuse(reason: str):
        audit("refused", {"what": what, "targets": targets[:20], "reason": reason}, audit_path)
        raise LabGuardError(reason)

    if not acknowledged():
        refuse(f"set {ENV_FLAG}=yes to confirm you own the lab targets")
    if not targets:
        refuse("the capture declares no target addresses")
    nets = load_allowlist(allowlist_path)
    if not nets:
        refuse("redteam_allowlist.yaml is missing or empty")
    for t in targets:
        if not is_lab_address(t):
            refuse(f"{t} is not a private / loopback / link-local address")
        a = ipaddress.ip_address(t)
        if not any(a in n for n in nets):
            refuse(f"{t} is not in redteam_allowlist.yaml")
    audit("accepted", {"what": what, "targets": targets[:20]}, audit_path)
