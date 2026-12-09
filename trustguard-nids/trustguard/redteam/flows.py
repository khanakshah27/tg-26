"""Turn captured traffic into the universal 13-feature flow schema.

Inputs: a flow CSV (already in the schema, or CIC-style columns) or a classic ``.pcap`` file you captured
yourself (Ethernet / IPv4 / TCP or UDP), read with the standard library only. Captures are labelled via a
small sidecar JSON ({"family": ..., "targets": [...], "source": ...}); the guardrails check the targets first.
"""
from __future__ import annotations

import json
import socket
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CLASSES, FEATURES
from .guardrails import check_targets


def read_pcap_packets(path) -> list[dict]:
    data = Path(path).read_bytes()
    if len(data) < 24:
        raise ValueError("not a pcap file")
    magic = data[:4]
    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
        end = "<"
    elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
        end = ">"
    else:
        raise ValueError("unsupported capture format (use classic pcap, not pcapng)")
    nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
    link = struct.unpack(end + "I", data[20:24])[0]
    pos, out = 24, []
    while pos + 16 <= len(data):
        sec, frac, caplen, _ = struct.unpack(end + "IIII", data[pos:pos + 16])
        pkt = data[pos + 16: pos + 16 + caplen]
        pos += 16 + caplen
        off = 14 if link == 1 else 0 if link == 101 else None
        if off is None or len(pkt) < off + 20 or (pkt[off] >> 4) != 4:
            continue
        ip = pkt[off:]
        ihl, proto, total = (ip[0] & 15) * 4, ip[9], struct.unpack(">H", ip[2:4])[0]
        if proto not in (6, 17) or len(ip) < ihl + 8:
            continue
        sp, dp = struct.unpack(">HH", ip[ihl:ihl + 4])
        win = struct.unpack(">H", ip[ihl + 14:ihl + 16])[0] if proto == 6 and len(ip) >= ihl + 16 else 0
        out.append({"t": sec + frac / (1e9 if nano else 1e6), "src": socket.inet_ntoa(ip[12:16]), "dst": socket.inet_ntoa(ip[16:20]),
                    "sp": sp, "dp": dp, "proto": proto, "len": total, "win": win})
    return out


def packets_to_flows(pkts: list[dict]) -> pd.DataFrame:
    """Bidirectional flows keyed by 5-tuple; the first packet defines the forward direction."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for p in pkts:
        a, b = (p["src"], p["sp"]), (p["dst"], p["dp"])
        groups[(min(a, b), max(a, b), p["proto"])].append(p)
    rows = []
    for (_, _, _), ps in groups.items():
        ps.sort(key=lambda p: p["t"])
        f0 = (ps[0]["src"], ps[0]["sp"])
        fwd = [p for p in ps if (p["src"], p["sp"]) == f0]
        bwd = [p for p in ps if (p["src"], p["sp"]) != f0]
        dur = max(ps[-1]["t"] - ps[0]["t"], 1e-3)
        fb, bb = sum(p["len"] for p in fwd), sum(p["len"] for p in bwd)
        iat = lambda x: float(np.mean(np.diff([p["t"] for p in x]))) if len(x) > 1 else 0.0
        rows.append({"duration": dur, "fwd_pkts": len(fwd), "bwd_pkts": len(bwd), "fwd_bytes": fb, "bwd_bytes": bb,
                     "fwd_pkt_len_mean": fb / len(fwd), "bwd_pkt_len_mean": bb / len(bwd) if bwd else 0.0,
                     "flow_bytes_s": (fb + bb) / dur, "flow_pkts_s": len(ps) / dur, "fwd_iat_mean": iat(fwd), "bwd_iat_mean": iat(bwd),
                     "fwd_win": fwd[0]["win"], "bwd_win": bwd[0]["win"] if bwd else 0, "_src": ps[0]["src"], "_dst": ps[0]["dst"]})
    return pd.DataFrame(rows, columns=FEATURES + ["_src", "_dst"])


def flows_from_pcap(path, meta: dict | None = None) -> pd.DataFrame:
    """pcap + sidecar metadata -> labelled flows. Guardrails run BEFORE the file is parsed."""
    path = Path(path)
    meta = meta or json.loads(path.with_suffix(".json").read_text())
    check_targets(list(meta.get("targets", [])), what=f"pcap:{path.name}")
    df = packets_to_flows(read_pcap_packets(path))
    if meta["family"] not in CLASSES:
        raise ValueError(f"unknown family {meta['family']}")
    targets = set(meta["targets"])
    df["label"] = np.where(df["_src"].isin(targets) | df["_dst"].isin(targets), meta["family"], "Benign")
    df["source"] = meta.get("source", "lab-capture")
    return df.drop(columns=["_src", "_dst"])


def flows_from_csv(path, meta: dict | None = None) -> pd.DataFrame:
    """Flow CSV already in the 13-feature schema with a ``label`` column (or a sidecar with one family)."""
    path = Path(path)
    df = pd.read_csv(path)
    side = path.with_suffix(".json")
    meta = meta or (json.loads(side.read_text()) if side.exists() else {})
    is_mock = meta.get("source") == "mock-metasploit" or ("source" in df.columns and bool((df["source"].astype(str) == "mock-metasploit").all()))
    if not is_mock:      # only the synthetic mock fixtures skip the lab-target check
        check_targets(list(meta.get("targets", [])), what=f"csv:{path.name}")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    if "label" not in df.columns:
        if meta.get("family") not in CLASSES:
            raise ValueError("no label column and no valid family in the sidecar JSON")
        df["label"] = meta["family"]
    if not set(df["label"]) <= set(CLASSES):
        raise ValueError(f"unknown labels: {sorted(set(df['label']) - set(CLASSES))}")
    if "source" not in df.columns:
        df["source"] = meta.get("source", "lab-capture")
    return df


def to_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = df[FEATURES].to_numpy(dtype=float)
    y = np.array([CLASSES.index(c) for c in df["label"]], dtype=int)
    return X, y
