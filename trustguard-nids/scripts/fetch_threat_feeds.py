#!/usr/bin/env python3
"""Download real threat-intelligence feeds and build a signed knowledge base.

    python scripts/fetch_threat_feeds.py                 # MITRE ATT&CK + CISA KEV
    python scripts/fetch_threat_feeds.py --nvd 200       # also the 200 newest NVD CVEs matching our attack families

Output: data/kb/feeds.json  (a list of KBEntry dicts, each signed at ingestion).
The web app loads this file automatically on start-up *in addition to* the built-in
curated library when it exists (see trustguard/intel/seed.py:load_feeds).

Needs internet access.  Every entry keeps its real source tag, so the trust scorer
treats ATT&CK / KEV / NVD as authoritative and anything else as low prior.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trustguard.config import KB_DIR  # noqa: E402
from trustguard.intel.kb import KBEntry, KnowledgeBase  # noqa: E402

ATTACK_URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"
KEV_URLS = ["https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json",
            "https://raw.githubusercontent.com/cisagov/kev-data/develop/known_exploited_vulnerabilities.json"]  # official mirror
NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0?keywordSearch={kw}&resultsPerPage={n}"

# keyword -> flow-level family, used to attach our attack families to external text
FAMILY_KEYWORDS = {
    "DDoS": ["distributed denial", "ddos", "amplification"],
    "DoS": ["denial of service", "denial-of-service", "endpoint denial", "flood", "resource exhaustion"],
    "PortScan": ["network service discovery", "port scan", "network service scanning", "active scanning"],
    "BruteForce": ["brute force", "password spraying", "credential stuffing", "password guessing", "patator"],
    "WebExploit": ["sql injection", "cross-site", "xss", "exploit public-facing", "remote code execution", "web shell", "path traversal"],
    "Botnet": ["command and control", "beacon", "botnet", "application layer protocol"],
}
INDICATORS = {  # behavioural phrasing shared with trustguard.intel.vocab so retrieval can match flows
    "DDoS": "very high packet rate; many tiny packets; no reply from victim; short connections",
    "DoS": "very high packet rate; many tiny packets; one-sided traffic; little reply",
    "PortScan": "tiny probe; no reply; connection lasted fraction of second; very small packets",
    "BruteForce": "repeated short authentication exchanges; small request and reply; many attempts",
    "WebExploit": "larger request than normal; long request body; unusual response size",
    "Botnet": "small periodic check-in; long-lived low-rate connection; regular intervals",
}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "trustguard-nids/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:  # nosec - fixed https URLs
        return r.read()


def families_for(text: str) -> list[str]:
    t = text.lower()
    return [f for f, kws in FAMILY_KEYWORDS.items() if any(k in t for k in kws)]


def from_attack(blob: dict) -> list[KBEntry]:
    out = []
    for o in blob.get("objects", []):
        if o.get("type") != "attack-pattern" or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        ext = next((r for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), None)
        if not ext:
            continue
        desc = re.sub(r"\(Citation:[^)]*\)|<code>|</code>|\[([^\]]+)\]\([^)]*\)", r"\1", o.get("description", ""))
        fams = families_for(o["name"] + " " + desc)
        if not fams:
            continue
        out.append(KBEntry(id=f"attack:{ext['external_id']}", kind="attack-technique", title=f"{ext['external_id']} {o['name']}",
                           text=desc.split("\n")[0][:600], indicators="; ".join(INDICATORS[f] for f in fams[:2]),
                           families=fams, stance="malicious", refs=[ext["external_id"]], source="mitre-attack",
                           modified=o.get("modified", "2026-01-01")[:10]))
    return out


def from_kev(blob: dict) -> list[KBEntry]:
    out = []
    for v in blob.get("vulnerabilities", []):
        text = f"{v.get('vulnerabilityName', '')}. {v.get('shortDescription', '')}"
        fams = families_for(text) or families_for(v.get("product", ""))
        if not fams:
            continue
        out.append(KBEntry(id=f"kev:{v['cveID']}", kind="kev", title=f"{v['cveID']} {v.get('vulnerabilityName', '')}",
                           text=text[:600] + " Known to be exploited in the wild (CISA KEV).",
                           indicators="; ".join(INDICATORS[f] for f in fams[:2]), families=fams, stance="malicious",
                           cves=[v["cveID"]], source="cisa-kev", modified=v.get("dateAdded", "2026-01-01")))
    return out


def from_nvd(n: int) -> list[KBEntry]:
    out = []
    for fam, kws in FAMILY_KEYWORDS.items():
        blob = json.loads(get(NVD_URL.format(kw=urllib.request.quote(kws[0]), n=max(1, n // len(FAMILY_KEYWORDS)))))
        for it in blob.get("vulnerabilities", []):
            c = it["cve"]
            desc = next((d["value"] for d in c.get("descriptions", []) if d["lang"] == "en"), "")
            out.append(KBEntry(id=f"nvd:{c['id']}", kind="cve", title=c["id"], text=desc[:600], indicators=INDICATORS[fam],
                               families=[fam], stance="malicious", cves=[c["id"]], source="nvd", modified=c.get("lastModified", "2026-01-01")[:10]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvd", type=int, default=0, help="number of NVD CVEs to pull (0 = skip)")
    ap.add_argument("--out", default=str(KB_DIR / "feeds.json"))
    a = ap.parse_args()
    entries: list[KBEntry] = []
    for name, urls, fn in [("MITRE ATT&CK", [ATTACK_URL], from_attack), ("CISA KEV", KEV_URLS, from_kev)]:
        for url in urls:                      # first URL that works wins
            try:
                got = fn(json.loads(get(url)))
                print(f"{name}: {len(got)} relevant entries")
                entries += got
                break
            except Exception as e:  # network blocked, etc.
                print(f"{name}: {url} FAILED ({str(e)[:90]})", file=sys.stderr)
    if a.nvd:
        try:
            got = from_nvd(a.nvd); print(f"NVD: {len(got)} entries"); entries += got
        except Exception as e:
            print(f"NVD: FAILED ({e})", file=sys.stderr)
    if not entries:
        sys.exit("No feed could be downloaded - check your internet connection.")
    kb = KnowledgeBase()
    for e in entries:
        kb.ingest(e)        # signs each entry with the ingestion key
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps([e.to_dict() for e in kb.entries.values()], indent=1))
    print(f"Wrote {len(kb)} signed entries to {a.out}")


if __name__ == "__main__":
    main()
