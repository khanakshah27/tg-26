"""Curated seed knowledge base.

A small, hand-curated sample (~60 entries) of MITRE ATT&CK techniques, NVD/CISA-KEV
vulnerabilities, vendor-style advisories and *baseline* (normal-behaviour) profiles.

* Technique / CVE / KEV identifiers were cross-checked against the public MITRE
  ATT&CK STIX bundle and the CISA KEV catalogue.  Descriptions are our own short
  paraphrases (not copies) written for flow-level retrieval.
* For the complete, current data use ``scripts/fetch_threat_feeds.py`` which pulls the
  official feeds, converts them to this schema and signs them at ingestion.
"""
from __future__ import annotations

from .kb import KBEntry, KnowledgeBase

# (id, name, modified[from MITRE STIX], families, text, indicators, mitigations)
_M = {
    "M1031": "Network Intrusion Prevention",
    "M1037": "Filter Network Traffic",
    "M1030": "Network Segmentation",
    "M1036": "Account Use Policies",
    "M1032": "Multi-factor Authentication",
    "M1027": "Password Policies",
    "M1050": "Exploit Protection",
    "M1051": "Update Software",
    "M1035": "Limit Access to Resource Over Network",
    "M1048": "Application Isolation and Sandboxing",
}


def _mit(*pairs: tuple[str, str]) -> list[str]:
    return [f"{i} {_M[i]}: {adv}" for i, adv in pairs]


_TECHNIQUES = [
    ("T1046", "Network Service Discovery", "2026-11-03", ["PortScan"],
     "The adversary enumerates which services are listening on hosts, typically by sending probes to many ports or addresses and noting which ones answer.",
     "tiny single packet probe connection attempts without payload; extremely short-lived connections; target sends no reply or a reset; one-sided unanswered traffic; many probes in rapid succession",
     _mit(("M1031", "alert on sequential probing of many ports"), ("M1030", "limit which hosts can reach internal services"))),
    ("T1595", "Active Scanning", "2025-10-24", ["PortScan"],
     "Pre-attack reconnaissance in which the adversary actively probes target infrastructure to learn about reachable hosts and software.",
     "tiny single packet probe scan connection attempts; extremely short-lived connections; unanswered one-sided traffic",
     _mit(("M1031", "detect and rate-limit external scanning"))),
    ("T1595.001", "Scanning IP Blocks", "2026-05-12", ["PortScan"],
     "Sweeping entire address ranges to find live hosts and open ports before choosing a target.",
     "tiny single packet probe scan across many addresses; extremely short-lived connections; target sends no reply",
     _mit(("M1031", "block sources that sweep address ranges"))),
    ("T1595.002", "Vulnerability Scanning", "2026-05-12", ["PortScan"],
     "Automated probing that checks exposed services for known vulnerable versions or misconfigurations.",
     "tiny single packet probe scan; short-lived connections; repeated probes to many service ports; small payload packets",
     _mit(("M1051", "patch exposed services so scanners find nothing exploitable"))),
    ("T1110", "Brute Force", "2026-11-03", ["BruteForce"],
     "The adversary tries many passwords or keys against an account or service until one works.",
     "repeated short authentication exchanges credential guessing login attempts; small payload packets; balanced request and reply; many similar short sessions to one service",
     _mit(("M1036", "lock accounts after repeated failures"), ("M1032", "require a second factor"), ("M1027", "enforce strong passwords"))),
    ("T1110.001", "Password Guessing", "2026-11-03", ["BruteForce"],
     "Guessing passwords for a known account, often from a common-password list, against login services such as SSH or FTP.",
     "repeated short authentication exchanges login attempts credential guessing; small payload packets; balanced reply",
     _mit(("M1036", "throttle and lock after failed logins"), ("M1032", "enable multi-factor authentication"))),
    ("T1110.003", "Password Spraying", "2026-11-04", ["BruteForce"],
     "Trying one or a few common passwords across many accounts to stay below lockout limits.",
     "repeated short authentication exchanges login attempts across many accounts; small payload packets",
     _mit(("M1036", "alert on failures spread across many accounts"), ("M1032", "enable multi-factor authentication"))),
    ("T1110.004", "Credential Stuffing", "2026-05-12", ["BruteForce"],
     "Replaying username and password pairs leaked from other breaches against a new service.",
     "repeated short authentication exchanges credential guessing login attempts; small payload packets; automated high-volume sessions",
     _mit(("M1032", "multi-factor authentication defeats reused passwords"))),
    ("T1498", "Network Denial of Service", "2025-10-24", ["DoS", "DDoS"],
     "The adversary tries to exhaust network bandwidth or device capacity so legitimate users cannot reach a service.",
     "flood very high packet rate overwhelming target packets per second; large volume of small packets; unanswered one-sided traffic",
     _mit(("M1037", "rate-limit and filter flood traffic upstream"), ("M1031", "use intrusion prevention to drop flood sources"))),
    ("T1498.001", "Direct Network Flood", "2025-10-24", ["DDoS", "DoS"],
     "Sending a large volume of packets straight at the target from one or many sources to saturate it.",
     "flood very high packet rate overwhelming target packets per second; many sources; small packets; short bursts",
     _mit(("M1037", "filter flood traffic and use upstream scrubbing"))),
    ("T1498.002", "Reflection Amplification", "2026-11-04", ["DDoS"],
     "Spoofing the victim's address toward third-party servers so their larger replies flood the victim.",
     "flood very high packet rate; responses far larger than requests; one-sided unanswered traffic at the victim",
     _mit(("M1037", "block spoofed and amplified reply traffic at the edge"))),
    ("T1499", "Endpoint Denial of Service", "2025-10-24", ["DoS"],
     "Exhausting the resources of a specific host or application so it stops serving legitimate requests.",
     "slow low-rate long-lived connection holding sessions open exhaustion; flood of requests; incomplete requests",
     _mit(("M1037", "limit connections per source"), ("M1031", "detect abnormal connection patterns"))),
    ("T1499.002", "Service Exhaustion Flood", "2026-11-04", ["DoS"],
     "Overwhelming a service, such as a web server, with connection or request floods until it can accept no more.",
     "flood very high packet rate overwhelming target; many short requests; connection exhaustion",
     _mit(("M1037", "apply connection and request rate limits"))),
    ("T1499.003", "Application Exhaustion Flood", "2025-10-24", ["DoS"],
     "Sending expensive application requests, or holding connections open slowly, so the application exhausts its workers.",
     "slow low-rate long-lived connection holding sessions open exhaustion; incomplete requests; small payload packets; few responses",
     _mit(("M1037", "enforce request timeouts and per-client limits"))),
    ("T1499.004", "Application or System Exploitation", "2026-11-04", ["DoS", "WebExploit"],
     "Abusing a software flaw so that a service crashes or hangs, denying availability.",
     "unusually large request payload exploit input; malformed requests; service crash after request",
     _mit(("M1051", "patch the vulnerable software"), ("M1050", "enable exploit protection"))),
    ("T1190", "Exploit Public-Facing Application", "2026-05-12", ["WebExploit"],
     "The adversary exploits a weakness in an internet-facing application such as injection or a deserialisation bug to gain a foothold.",
     "unusually large request payload injection exploit input; crafted parameters or headers; larger than normal client request; repeated attempts",
     _mit(("M1050", "enable exploit protection and a web application firewall"), ("M1051", "patch internet-facing software promptly"), ("M1048", "sandbox exposed applications"))),
    ("T1071", "Application Layer Protocol", "2026-09-03", ["Botnet"],
     "Malware hides command-and-control messages inside ordinary application protocols so they blend in with normal traffic.",
     "periodic beacon keepalive command and control long-lived small packets; regular check-ins; small payloads at steady intervals",
     _mit(("M1031", "inspect application protocols for beaconing"), ("M1037", "restrict outbound traffic to approved destinations"))),
    ("T1071.001", "Web Protocols", "2026-09-11", ["Botnet"],
     "Command-and-control traffic carried over HTTP or HTTPS requests that resemble ordinary web use.",
     "periodic beacon over web requests; long-lived small packets at regular intervals; command and control check-ins",
     _mit(("M1037", "proxy and inspect outbound web traffic"))),
    ("T1095", "Non-Application Layer Protocol", "2026-09-03", ["Botnet"],
     "Using raw transport protocols rather than a standard application protocol for command-and-control.",
     "periodic beacon command and control; small packets on unusual ports; long-lived low-volume connection",
     _mit(("M1031", "flag unexpected non-application protocol use"))),
    ("T1573", "Encrypted Channel", "2026-09-03", ["Botnet"],
     "Encrypting command-and-control traffic so its content cannot be inspected.",
     "periodic beacon command and control; long-lived small encrypted packets; regular timing",
     _mit(("M1031", "use timing and size patterns when content is hidden"))),
    ("T1041", "Exfiltration Over C2 Channel", "2026-09-11", ["Botnet"],
     "Sending stolen data back to the attacker over the same channel used for command-and-control.",
     "periodic beacon command and control; steady outbound traffic larger than check-ins; long-lived connection",
     _mit(("M1037", "monitor outbound volume from internal hosts"))),
    ("T1090", "Proxy", "2026-09-08", ["Botnet"],
     "Routing command-and-control through intermediate relays to hide the real controller.",
     "periodic beacon command and control relayed through intermediates; long-lived small packets",
     _mit(("M1037", "restrict which internal hosts may reach relays"))),
    ("T1568", "Dynamic Resolution", "2026-05-12", ["Botnet"],
     "Generating or changing the addresses malware contacts so that blocking one domain does not stop it.",
     "periodic beacon command and control to changing destinations; many short lookups; long-lived small packets",
     _mit(("M1031", "detect algorithmically generated domains"))),
]

# (CVE, name, kev_added or None, families, text, indicators, vendor/product)
_CVES = [
    ("CVE-2014-0160", "Heartbleed (OpenSSL)", "2022-05-04", ["WebExploit"],
     "A flaw in OpenSSL's TLS heartbeat handling lets a remote client read chunks of server memory, which can expose keys and credentials.",
     "tiny malformed heartbeat requests that trigger oversized replies; small request with large server response; repeated probing of TLS services", "OpenSSL"),
    ("CVE-2014-6271", "Shellshock (GNU Bash)", "2022-01-28", ["WebExploit"],
     "Bash executed commands hidden in environment variables, which web servers passed from request headers, enabling remote code execution.",
     "unusually large request payload injection exploit input in headers; crafted header values; repeated requests to CGI paths", "GNU Bash"),
    ("CVE-2021-44228", "Log4Shell (Apache Log4j2)", "2021-12-10", ["WebExploit"],
     "Log4j2 resolved lookup strings inside logged data, so a crafted header or parameter could make the server load attacker code.",
     "unusually large request payload injection exploit input; crafted lookup strings in headers or parameters; scanning followed by exploitation", "Apache Log4j2"),
    ("CVE-2017-5638", "Apache Struts 2 Content-Type injection", "2021-11-03", ["WebExploit"],
     "A crafted Content-Type header was evaluated as an expression by Apache Struts, giving remote code execution on the web server.",
     "unusually large request payload injection exploit input in headers; crafted content-type values; repeated attempts", "Apache Struts"),
    ("CVE-2022-22965", "Spring4Shell (Spring Framework)", "2022-04-04", ["WebExploit"],
     "Spring data binding could be abused with crafted request parameters to write a web shell and run code.",
     "unusually large request payload injection exploit input; crafted parameters; follow-up requests to an uploaded shell", "Spring Framework"),
    ("CVE-2023-34362", "MOVEit Transfer SQL injection", "2023-06-02", ["WebExploit"],
     "A SQL injection flaw in MOVEit Transfer let unauthenticated attackers reach the database and plant a web shell.",
     "unusually large request payload injection exploit input; SQL fragments in parameters; repeated requests to the web interface", "Progress MOVEit Transfer"),
    ("CVE-2018-13379", "FortiOS SSL VPN path traversal", "2021-11-03", ["WebExploit"],
     "A path traversal in the FortiOS SSL VPN web portal allowed unauthenticated download of system files including credentials.",
     "crafted path request to the VPN portal; unusually large request payload exploit input; repeated attempts", "Fortinet FortiOS"),
    ("CVE-2017-0144", "EternalBlue (Microsoft SMBv1)", "2022-02-10", ["WebExploit", "Botnet"],
     "A flaw in SMBv1 allowed remote code execution with specially crafted packets, and was used by self-spreading worms.",
     "crafted SMB packets; scanning for open SMB ports followed by exploitation; tiny single packet probe scan; propagation to many hosts", "Microsoft SMBv1"),
    ("CVE-2019-0708", "BlueKeep (Remote Desktop Services)", "2021-11-03", ["WebExploit"],
     "A pre-authentication flaw in Remote Desktop Services allowed remote code execution against exposed RDP endpoints.",
     "scanning for exposed remote desktop ports; tiny single packet probe scan; crafted connection requests", "Microsoft Remote Desktop Services"),
    ("CVE-2023-44487", "HTTP/2 Rapid Reset", "2023-10-10", ["DoS", "DDoS"],
     "Attackers opened and immediately cancelled enormous numbers of HTTP/2 streams, exhausting servers with very little effort.",
     "flood very high packet rate overwhelming target; bursts of stream creation and cancellation; many small packets", "IETF HTTP/2"),
    ("CVE-2007-6750", "Slowloris-style partial HTTP requests (Apache httpd)", None, ["DoS"],
     "Apache httpd could be kept busy by clients that send incomplete HTTP requests very slowly, exhausting its connection slots.",
     "slow low-rate long-lived connection holding sessions open exhaustion; incomplete requests; small payload packets; few responses", "Apache httpd"),
]

_BASELINES = [
    ("web-browsing", "Ordinary web browsing",
     "Typical page loads are short to moderate connections with a balanced request and response, normal packet sizes and a moderate packet rate.",
     "ordinary normal moderate typical balanced traffic request response; moderate packet rate; typical packet sizes"),
    ("dns-lookup", "Normal DNS lookups",
     "A DNS lookup is a single small request answered by a single small reply within a fraction of a second.",
     "single request answered by a single reply; extremely short-lived connection; small payload packets; ordinary normal lookup"),
    ("bulk-transfer", "Bulk downloads, streaming and backups",
     "Software updates, video streaming and backup jobs create long, high-volume two-way transfers with large server packets.",
     "large bidirectional transfer streaming download backup software update; long-lived high volume; ordinary normal"),
    ("interactive-session", "Interactive admin sessions (SSH / remote desktop)",
     "A person working in an SSH or remote-desktop session produces moderate numbers of small packets with human-paced pauses in both directions.",
     "ordinary normal interactive session moderate packet counts small payload packets balanced request reply; long-lived human-paced"),
    ("keepalive", "Legitimate keepalive and VPN heartbeat traffic",
     "Applications and VPNs send small periodic keepalive packets to hold a connection open, which can look similar to malware check-ins.",
     "periodic keepalive small packets long-lived connection; regular heartbeat; ordinary normal application keepalive"),
    ("cloud-upload", "Large uploads and video calls",
     "Cloud sync, file sharing and video conferencing send large amounts of data from the client side, producing big client packets that are not attacks.",
     "large request payload upload from client; cloud sync file sharing video conference; sustained bidirectional streaming; ordinary normal"),
]

_ADVISORIES = [
    ("flood-mitigation", "Flood and DDoS mitigation guidance", ["DoS", "DDoS"],
     "Absorb or shed flood traffic with upstream scrubbing, SYN cookies and per-source rate limits, and keep capacity headroom for legitimate users.",
     "flood very high packet rate overwhelming target packets per second",
     ["Enable SYN cookies and per-source rate limits", "Engage upstream scrubbing / CDN protection"]),
    ("slow-http-guidance", "Defending against slow-connection attacks", ["DoS"],
     "Set short header and body timeouts, cap connections per client and use a reverse proxy that buffers slow requests.",
     "slow low-rate long-lived connection holding sessions open exhaustion incomplete requests",
     ["Reduce request/header timeouts", "Cap concurrent connections per client"]),
    ("credential-hardening", "Credential hardening against guessing", ["BruteForce"],
     "Lock or delay accounts after failed attempts, require multi-factor authentication and ban sources that guess repeatedly.",
     "repeated short authentication exchanges credential guessing login attempts",
     ["Throttle logins and lock after repeated failures", "Require multi-factor authentication"]),
    ("scan-detection", "Detecting and limiting network scans", ["PortScan"],
     "Alert on sources that touch many ports or hosts with single-packet probes and block them at the perimeter.",
     "tiny single packet probe scan connection attempts extremely short-lived no reply",
     ["Block scanning sources at the perimeter", "Alert on many-port probes from one source"]),
    ("waf-virtual-patching", "Web application firewall and virtual patching", ["WebExploit"],
     "Use a WAF to filter injection payloads and apply virtual patches while vendor fixes are rolled out.",
     "unusually large request payload injection exploit input",
     ["Deploy WAF rules for injection payloads", "Apply vendor patches as soon as available"]),
    ("c2-egress-control", "Egress control against command and control", ["Botnet"],
     "Restrict outbound destinations, sinkhole known malicious domains and investigate hosts that beacon at regular intervals.",
     "periodic beacon keepalive command and control long-lived small packets",
     ["Sinkhole malicious domains", "Restrict outbound traffic to approved destinations"]),
]

_COMMUNITY = [
    ("slowloris-notes", "Practitioner notes: spotting Slowloris", ["DoS"],
     "Slowloris traffic shows many connections that stay open for minutes while sending only a few tiny header fragments.",
     "slow low-rate long-lived connection holding sessions open incomplete requests small payload packets"),
    ("beacon-hunting", "Practitioner notes: hunting for beacons", ["Botnet"],
     "Beaconing malware tends to reconnect at fixed intervals with similarly sized small packets; humans do not.",
     "periodic beacon regular check-ins small packets long-lived command and control"),
    ("scan-fingerprints", "Practitioner notes: scanner fingerprints", ["PortScan"],
     "Common scanners send bare SYN probes with small, tool-specific TCP window sizes and rarely complete a conversation.",
     "tiny single packet probe scan small window no reply short-lived connection"),
    ("patator-notes", "Practitioner notes: Patator-style guessing", ["BruteForce"],
     "Tools such as Patator open many short authentication sessions with near-identical packet sizes against one service.",
     "repeated short authentication exchanges login attempts credential guessing small payload packets"),
]


def build_seed_kb(modified: str = "2026-12-01") -> KnowledgeBase:
    kb = KnowledgeBase()
    for tid, name, mod, fams, text, ind, mits in _TECHNIQUES:
        kb.ingest(KBEntry(
            id=f"attack:{tid}", kind="attack-technique", title=f"{tid} {name}", text=text, indicators=ind,
            families=list(fams), stance="malicious", refs=[tid], mitigations=mits, source="mitre-attack",
            modified=mod))
    for cve, name, kev_added, fams, text, ind, product in _CVES:
        kb.ingest(KBEntry(
            id=f"cve:{cve}", kind="cve", title=f"{cve} {name}", text=text, indicators=ind,
            families=list(fams), stance="malicious", cves=[cve],
            mitigations=["Apply the vendor patch or mitigation", "Restrict exposure of the affected service"],
            source="nvd", modified=modified))
        if kev_added:
            kb.ingest(KBEntry(
                id=f"kev:{cve}", kind="kev", title=f"{cve} is in the CISA Known Exploited Vulnerabilities catalogue",
                text=f"{product} flaw {cve} ({name}) is listed by CISA as actively exploited in the wild (added {kev_added}). Remediate on a priority basis.",
                indicators=ind, families=list(fams), stance="malicious", cves=[cve],
                mitigations=["Remediate per CISA KEV guidance; patch or apply vendor mitigations immediately"],
                source="cisa-kev", modified=kev_added))
    for bid, name, text, ind in _BASELINES:
        kb.ingest(KBEntry(
            id=f"baseline:{bid}", kind="baseline", title=name, text=text, indicators=ind,
            families=["Benign"], stance="benign", source="baseline-profile", modified=modified))
    for aid, name, fams, text, ind, mits in _ADVISORIES:
        kb.ingest(KBEntry(
            id=f"advisory:{aid}", kind="advisory", title=name, text=text, indicators=ind,
            families=list(fams), stance="malicious", mitigations=mits, source="vendor-advisory", modified=modified))
    for cid, name, fams, text, ind in _COMMUNITY:
        kb.ingest(KBEntry(
            id=f"community:{cid}", kind="community", title=name, text=text, indicators=ind,
            families=list(fams), stance="malicious", source="community", modified=modified))
    return kb


def load_feeds(kb, path=None) -> int:
    """Ingest entries downloaded by scripts/fetch_threat_feeds.py (if present). Returns how many were added."""
    import json
    from pathlib import Path
    from ..config import KB_DIR
    from .kb import KBEntry
    p = Path(path) if path else KB_DIR / "feeds.json"
    if not p.exists():
        return 0
    n = 0
    for d in json.loads(p.read_text()):
        if d["id"] in kb.entries:
            continue
        kb.ingest(KBEntry(**d))
        n += 1
    return n


def build_default_kb() -> tuple[KnowledgeBase, dict]:
    """The library used by experiments: the curated seed plus the real feeds if ``scripts/fetch_threat_feeds.py`` has been run.
    Returns (kb, info) where info documents the counts so every result can state which library it used."""
    kb = build_seed_kb()
    n_seed = len(kb)
    n_feed = load_feeds(kb)
    by_src: dict[str, int] = {}
    for e in kb.entries.values():
        by_src[e.source] = by_src.get(e.source, 0) + 1
    return kb, {"seed_entries": n_seed, "feed_entries": n_feed, "total": len(kb), "by_source": by_src,
                "library": "curated seed + real feeds" if n_feed else "curated seed only (run scripts/fetch_threat_feeds.py for the real feeds)"}
