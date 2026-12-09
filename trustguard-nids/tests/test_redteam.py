import json
import socket
import struct

import numpy as np
import pytest

from trustguard.config import CLASSES, FEATURES
from trustguard.intel.kb import KnowledgeBase
from trustguard.intel.retriever import TrustScoredRetriever
from trustguard.intel.seed import build_seed_kb
from trustguard.redteam import flows, guardrails as g
from trustguard.redteam.campaigns import BY_ID, CAMPAIGNS
from trustguard.redteam.dataset import load_lab_stream
from trustguard.redteam.kb_import import import_metadata
from trustguard.redteam.mock import MockLab


@pytest.fixture
def allow(tmp_path, monkeypatch):
    p = tmp_path / "allow.yaml"
    p.write_text("targets:\n  - 192.168.56.0/24\n  - 8.8.8.8\n  - 10.0.0.0/8\n")
    monkeypatch.setattr(g, "ALLOWLIST_PATH", p)
    monkeypatch.setattr(g, "AUDIT_PATH", tmp_path / "audit.jsonl")
    monkeypatch.setenv(g.ENV_FLAG, "yes")
    return p


def test_private_ranges_only():
    assert all(g.is_lab_address(a) for a in ["192.168.56.101", "10.1.2.3", "172.16.0.9", "127.0.0.1", "169.254.1.1"])
    assert not any(g.is_lab_address(a) for a in ["8.8.8.8", "1.1.1.1", "93.184.216.34", "not-an-ip"])


def test_allowlist_drops_public_and_wide_ranges(allow):
    nets = [str(n) for n in g.load_allowlist()]
    assert nets == ["192.168.56.0/24"]          # public 8.8.8.8 and the /8 are ignored


def test_guard_accepts_only_allowlisted_private(allow):
    g.check_targets(["192.168.56.101"])
    for bad in (["192.168.57.5"], ["8.8.8.8"], [], ["192.168.56.101", "1.2.3.4"]):
        with pytest.raises(g.LabGuardError):
            g.check_targets(bad)
    lines = [json.loads(l) for l in g.AUDIT_PATH.read_text().splitlines()]
    assert lines[0]["event"] == "accepted" and sum(l["event"] == "refused" for l in lines) == 4


def test_guard_needs_ownership_flag(allow, monkeypatch):
    monkeypatch.delenv(g.ENV_FLAG)
    with pytest.raises(g.LabGuardError, match="TRUSTGUARD_REDTEAM"):
        g.check_targets(["192.168.56.101"])
    assert not g.status()["imports_allowed"]


def test_empty_allowlist_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "ALLOWLIST_PATH", tmp_path / "none.yaml")
    monkeypatch.setattr(g, "AUDIT_PATH", tmp_path / "a.jsonl")
    monkeypatch.setenv(g.ENV_FLAG, "yes")
    with pytest.raises(g.LabGuardError, match="allowlist"):
        g.check_targets(["192.168.56.101"])


# ---- pcap fixture ------------------------------------------------------------------------
def _pkt(src, dst, sp, dp, t, payload=40, win=1024):
    tcp = struct.pack(">HHIIBBHHH", sp, dp, 0, 0, 5 << 4, 2, win, 0, 0)
    total = 20 + len(tcp) + payload
    ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, total, 0, 0, 64, 6, 0, socket.inet_aton(src), socket.inet_aton(dst))
    frame = b"\x00" * 12 + b"\x08\x00" + ip + tcp + b"x" * payload
    sec = int(t)
    return struct.pack("<IIII", sec, int((t - sec) * 1e6), len(frame), len(frame)) + frame


def make_pcap(path):
    hdr = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    pk = [_pkt("192.168.56.5", "192.168.56.101", 40000, 22, 1.0, 40, 1024), _pkt("192.168.56.101", "192.168.56.5", 22, 40000, 1.1, 60, 29200),
          _pkt("192.168.56.5", "192.168.56.101", 40000, 22, 1.5, 40, 1024), _pkt("192.168.56.7", "192.168.56.9", 5000, 80, 2.0, 100, 64240)]
    path.write_bytes(hdr + b"".join(pk))


def test_pcap_to_flows(tmp_path, allow):
    cap = tmp_path / "c.pcap"
    make_pcap(cap)
    (tmp_path / "c.json").write_text(json.dumps({"family": "BruteForce", "targets": ["192.168.56.101"]}))
    df = flows.flows_from_pcap(cap)
    assert len(df) == 2 and set(df.columns) >= set(FEATURES) | {"label", "source"}
    ssh = df[df["label"] == "BruteForce"].iloc[0]
    assert ssh["fwd_pkts"] == 2 and ssh["bwd_pkts"] == 1 and ssh["fwd_win"] == 1024 and ssh["bwd_win"] == 29200
    assert ssh["duration"] == pytest.approx(0.5, abs=1e-3) and ssh["fwd_iat_mean"] == pytest.approx(0.5, abs=1e-3)
    assert (df["label"] == "Benign").sum() == 1
    X, y = flows.to_matrix(df)
    assert X.shape == (2, 13) and set(y) <= set(range(len(CLASSES)))


def test_pcap_refused_outside_allowlist(tmp_path, allow):
    cap = tmp_path / "c.pcap"
    make_pcap(cap)
    with pytest.raises(g.LabGuardError):
        flows.flows_from_pcap(cap, {"family": "PortScan", "targets": ["93.184.216.34"]})


def test_csv_import_guarded(tmp_path, allow, monkeypatch):
    lab = MockLab().run("scan-sweep", 5)
    real = lab.drop(columns=["source"])
    p = tmp_path / "x.csv"
    real.to_csv(p, index=False)
    with pytest.raises(g.LabGuardError):                      # no declared targets -> refused
        flows.flows_from_csv(p)
    (tmp_path / "x.json").write_text(json.dumps({"targets": ["192.168.56.101"], "source": "my-lab"}))
    assert len(flows.flows_from_csv(p)) == 5
    bad = tmp_path / "y.csv"
    real.assign(label="Nonsense").to_csv(bad, index=False)
    (tmp_path / "y.json").write_text(json.dumps({"targets": ["192.168.56.101"]}))
    with pytest.raises(ValueError):
        flows.flows_from_csv(bad)


# ---- mock lab, KB import, dataset ----------------------------------------------------------
def test_mock_lab_is_labelled_mock():
    df = MockLab(1).run("login-guessing", 30, session=2)
    assert (df["source"] == "mock-metasploit").all() and (df["label"] == "BruteForce").all() and MockLab().status()["mock"]
    assert {c.family for c in CAMPAIGNS} == set(CLASSES) and BY_ID["flood-dos"].family == "DoS"


def test_kb_import_low_authority_and_signed():
    kb = build_seed_kb()
    ids = import_metadata(kb, [{"name": "scanner/portscan/example", "description": "Enumerates open TCP ports on a host.", "cves": ["CVE-2020-0001", "bogus"]},
                               {"name": "", "description": "skipped"}])
    e = kb.entries[ids[0]]
    assert ids == ["msf:scanner/portscan/example"] and e.source == "metasploit" and e.cves == ["CVE-2020-0001"] and "PortScan" in e.families
    assert kb.verified(ids[0])
    from trustguard.intel.kb import SOURCE_PRIOR
    assert SOURCE_PRIOR["metasploit"] < min(SOURCE_PRIOR[s] for s in ("mitre-attack", "nvd", "cisa-kev"))
    from datetime import date
    r = TrustScoredRetriever(kb, as_of=date(2026, 12, 2))
    assert r.reports[ids[0]].provenance < r.reports["attack:T1046"].provenance


def test_lab_stream_interface_and_mock_flag():
    s = load_lab_stream()
    assert s.mock and s.name == "lab-mock"
    X, y = s.sample(300, 0.5, np.random.default_rng(0))
    assert X.shape == (300, 13) and len(set(y)) > 3
    Xa, ya = s.attack_flows(50, 1.0, np.random.default_rng(0))
    assert (ya != 0).all()
