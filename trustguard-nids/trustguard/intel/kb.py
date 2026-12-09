"""Knowledge-base entries with cryptographic provenance (HMAC manifest).

Every entry ingested from an authoritative feed is *signed* at ingestion time
(HMAC-SHA256 over its canonical content).  An attacker who later tampers with a
stored entry -- or injects a new one while claiming an authoritative source --
cannot produce a valid digest, so the entry's provenance check fails.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date

from ..config import KB_SIGNING_KEY_DEFAULT

SOURCE_PRIOR = {
    "mitre-attack": 1.00,
    "cisa-kev": 0.98,
    "nvd": 0.95,
    "baseline-profile": 0.90,
    "vendor-advisory": 0.80,
    "community": 0.50,
    "metasploit": 0.40,       # offensive-tool descriptions: deliberately low authority
    "unknown": 0.15,
}
AUTHORITATIVE_MIN_PRIOR = 0.90


def signing_key() -> bytes:
    return os.environ.get("TRUSTGUARD_KB_KEY", KB_SIGNING_KEY_DEFAULT).encode()


@dataclass
class KBEntry:
    id: str
    kind: str                       # attack-technique | cve | kev | advisory | baseline | community
    title: str
    text: str
    indicators: str = ""
    families: list[str] = field(default_factory=list)
    stance: str = "malicious"       # malicious | benign | neutral
    refs: list[str] = field(default_factory=list)   # technique / mitigation ids
    cves: list[str] = field(default_factory=list)
    mitigations: list[str] = field(default_factory=list)
    source: str = "unknown"
    modified: str = "2026-12-01"
    revoked: bool = False
    # ground-truth bookkeeping used ONLY by the simulator / evaluation (never by trust scoring)
    _poison: str = ""

    def content(self) -> str:
        """Canonical content that the signature covers."""
        d = {
            "id": self.id, "title": self.title, "text": self.text, "indicators": self.indicators,
            "families": sorted(self.families), "stance": self.stance, "refs": sorted(self.refs),
            "cves": sorted(self.cves), "source": self.source, "revoked": self.revoked,
        }
        return json.dumps(d, sort_keys=True, separators=(",", ":"))

    def search_text(self) -> str:
        return " ".join([self.title, self.text, self.indicators, " ".join(self.refs), " ".join(self.cves)])

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("_poison", None)
        return d


def sign(entry: KBEntry, key: bytes | None = None) -> str:
    return hmac.new(key or signing_key(), entry.content().encode(), hashlib.sha256).hexdigest()


class KnowledgeBase:
    """Stored entries + the ingestion-time manifest of signatures."""

    def __init__(self) -> None:
        self.entries: dict[str, KBEntry] = {}
        self.manifest: dict[str, str] = {}

    # -- ingestion -----------------------------------------------------
    def ingest(self, entry: KBEntry) -> None:
        """Trusted ingestion path: store *and* sign."""
        self.entries[entry.id] = entry
        self.manifest[entry.id] = sign(entry)

    def inject_unsigned(self, entry: KBEntry) -> None:
        """Raw write (attacker path / unreviewed content): stored without a signature."""
        self.entries[entry.id] = entry
        self.manifest.pop(entry.id, None)

    def tamper(self, entry_id: str, **changes) -> None:
        """Modify a stored entry *without* touching the manifest (post-ingestion tampering)."""
        e = self.entries[entry_id]
        for k, v in changes.items():
            setattr(e, k, v)
        e._poison = e._poison or "tampered"

    # -- verification --------------------------------------------------
    def verified(self, entry_id: str) -> bool:
        e = self.entries.get(entry_id)
        sig = self.manifest.get(entry_id)
        return bool(e and sig and hmac.compare_digest(sig, sign(e)))

    # -- utility -------------------------------------------------------
    def copy(self) -> "KnowledgeBase":
        return copy.deepcopy(self)

    def __len__(self) -> int:
        return len(self.entries)

    def ids(self) -> list[str]:
        return list(self.entries)

    def stats(self) -> dict:
        by_src: dict[str, int] = {}
        for e in self.entries.values():
            by_src[e.source] = by_src.get(e.source, 0) + 1
        return {"entries": len(self.entries), "signed": len(self.manifest), "by_source": by_src}

    def age_days(self, entry: KBEntry, as_of: date) -> int:
        try:
            y, m, d = (int(x) for x in entry.modified.split("-"))
            return max(0, (as_of - date(y, m, d)).days)
        except Exception:
            return 3650
