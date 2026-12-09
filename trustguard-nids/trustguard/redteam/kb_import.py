"""Import exploit-framework module metadata into the signed knowledge base as a LOW-authority source.

You supply a JSON list of ``{name, description, cves?, platform?, family?}`` (for example exported from your own
documentation). Entries are signed at ingestion with ``source="metasploit"``, whose prior is far below MITRE / NVD /
CISA KEV: an offensive tool's descriptions are not authoritative evidence, so they are never needed for a verdict
and are down-weighted in retrieval.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..intel.kb import KBEntry, KnowledgeBase

_FAMILY_HINTS = [("scan", "PortScan"), ("login", "BruteForce"), ("brute", "BruteForce"), ("http", "WebExploit"), ("web", "WebExploit"),
                 ("inject", "WebExploit"), ("beacon", "Botnet"), ("flood", "DoS")]
_CVE = re.compile(r"^CVE-\d{4}-\d{4,7}$")


def infer_family(text: str) -> list[str]:
    t = text.lower()
    return sorted({f for k, f in _FAMILY_HINTS if k in t})


def import_metadata(kb: KnowledgeBase, items: list[dict], modified: str = "2026-12-01") -> list[str]:
    ids = []
    for it in items:
        name = str(it.get("name", "")).strip()
        if not name or not str(it.get("description", "")).strip():
            continue
        fam = it.get("family")
        fams = [fam] if isinstance(fam, str) else infer_family(name + " " + it["description"])
        kb.ingest(KBEntry(id=f"msf:{name}", kind="advisory", title=f"Lab tool module: {name}", text=str(it["description"]).strip(),
                          indicators=" ".join(fams), families=fams, stance="neutral" if not fams else "malicious",
                          cves=[c for c in it.get("cves", []) if _CVE.match(str(c))], source="metasploit", modified=modified))
        ids.append(f"msf:{name}")
    return ids


def import_file(kb: KnowledgeBase, path) -> list[str]:
    return import_metadata(kb, json.loads(Path(path).read_text()))
