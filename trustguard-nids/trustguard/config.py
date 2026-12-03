"""Global constants for TrustGuard-NIDS.

The feature schema is a *universal* flow schema that both CIC-IDS2017 and
UNSW-NB15 (and the built-in synthetic generator) can be mapped onto.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REAL_DATA_DIR = DATA_DIR / "real"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
WEB_DIR = Path(__file__).resolve().parent / "web"
KB_DIR = DATA_DIR / "kb"

# --------------------------------------------------------------------------
# Feature schema (13 universal flow features)
# --------------------------------------------------------------------------
FEATURES = [
    "duration",           # seconds
    "fwd_pkts",           # packets client -> server
    "bwd_pkts",           # packets server -> client
    "fwd_bytes",
    "bwd_bytes",
    "fwd_pkt_len_mean",   # mean bytes / packet, forward
    "bwd_pkt_len_mean",
    "flow_bytes_s",
    "flow_pkts_s",
    "fwd_iat_mean",       # mean inter-arrival time (s), forward
    "bwd_iat_mean",
    "fwd_win",            # initial TCP window, forward
    "bwd_win",
]
N_FEATURES = len(FEATURES)
FEATURE_INDEX = {f: i for i, f in enumerate(FEATURES)}

FEATURE_PLAIN = {
    "duration": "How long the connection lasted",
    "fwd_pkts": "Packets sent by the visitor",
    "bwd_pkts": "Packets sent back by the server",
    "fwd_bytes": "Data sent by the visitor",
    "bwd_bytes": "Data sent back by the server",
    "fwd_pkt_len_mean": "Typical size of visitor packets",
    "bwd_pkt_len_mean": "Typical size of server packets",
    "flow_bytes_s": "Data rate (bytes per second)",
    "flow_pkts_s": "Packet rate (packets per second)",
    "fwd_iat_mean": "Average pause between visitor packets",
    "bwd_iat_mean": "Average pause between server packets",
    "fwd_win": "Visitor's TCP window size",
    "bwd_win": "Server's TCP window size",
}

# --------------------------------------------------------------------------
# Classes (attack families shared by both datasets)
# --------------------------------------------------------------------------
CLASSES = ["Benign", "DoS", "DDoS", "PortScan", "BruteForce", "WebExploit", "Botnet"]
N_CLASSES = len(CLASSES)
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
BENIGN = 0

CLASS_PLAIN = {
    "Benign": "Normal traffic",
    "DoS": "Denial-of-service attack (one source overwhelms a service)",
    "DDoS": "Distributed denial-of-service (many sources flood a target)",
    "PortScan": "Port scan (someone is probing which doors are open)",
    "BruteForce": "Password-guessing attack (brute force)",
    "WebExploit": "Web attack (injection / exploit against a website)",
    "Botnet": "Botnet activity (infected machine phoning home)",
}

# Default class mix used by the stream generator
DEFAULT_MIX = {
    "Benign": 0.55, "DoS": 0.09, "DDoS": 0.09, "PortScan": 0.09,
    "BruteForce": 0.06, "WebExploit": 0.06, "Botnet": 0.06,
}

# --------------------------------------------------------------------------
# Backdoor trigger used by the attack simulator (attacker-crafted TCP window
# size and a fixed forward packet size).  The *defender never reads this*.
# --------------------------------------------------------------------------
TRIGGER = {"fwd_win": 1337.0, "fwd_pkt_len_mean": 77.0}

# HMAC key used to sign knowledge-base entries at ingestion time.  In a real
# deployment this lives in a secrets store; here it is a demo default that can
# be overridden by the TRUSTGUARD_KB_KEY environment variable.
KB_SIGNING_KEY_DEFAULT = "trustguard-demo-ingestion-key"

DEFAULT_SEED = 7
