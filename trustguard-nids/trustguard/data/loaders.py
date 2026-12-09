"""Loaders for the real benchmark datasets.

Drop the CSV files into ``data/real/`` (see README) and use::

    from trustguard.data.loaders import load_dataset
    stream = load_dataset("cic-ids2017")        # or "unsw-nb15"

Both loaders map the original columns onto the universal 13-feature schema in
:data:`trustguard.config.FEATURES` and the 7 attack families in
:data:`trustguard.config.CLASSES`.  The resulting :class:`RealStream` exposes the
same ``sample(n, s, rng)`` interface as the synthetic generator, where the
drift knob ``s`` moves sampling from the *earliest* capture files (s=0) to the
*latest* (s=1) -- i.e. genuine temporal drift between capture days.

NOTE: the column mappings below follow the public CSV layouts of
"MachineLearningCSV" (CIC-IDS2017) and "UNSW_NB15_training/testing-set".  They
are unit-tested against header-conformant sample files, but not against the full
multi-GB originals, which are not distributed with this project.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CLASS_INDEX, CLASSES, DATA_DIR, FEATURES, N_CLASSES, REAL_DATA_DIR


def _norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


# --------------------------------------------------------------------------
# Label mappings
# --------------------------------------------------------------------------
def map_cic_label(raw: str) -> str | None:
    s = str(raw).strip().lower()
    if s == "benign":
        return "Benign"
    if s.startswith("dos"):
        return "DoS"
    if s == "ddos":
        return "DDoS"
    if s == "portscan":
        return "PortScan"
    if s in ("ftp-patator", "ssh-patator"):
        return "BruteForce"
    if s.startswith("web attack"):
        return "WebExploit"
    if s == "bot":
        return "Botnet"
    return None  # Heartbleed / Infiltration / SQL-Injection (too rare) are dropped


UNSW_MAP = {
    "normal": "Benign", "dos": "DoS", "reconnaissance": "PortScan", "exploits": "WebExploit",
    "fuzzers": "WebExploit", "shellcode": "WebExploit", "backdoor": "Botnet", "worms": "Botnet",
    # "generic" and "analysis" have no clean counterpart -> dropped by default
}


def map_unsw_label(raw: str) -> str | None:
    return UNSW_MAP.get(str(raw).strip().lower())


# --------------------------------------------------------------------------
# Column mappers
# --------------------------------------------------------------------------
def _safe_div(a, b):
    b = np.asarray(b, dtype=float)
    return np.asarray(a, dtype=float) / np.where(b <= 0, np.nan, b)


def cic_to_universal(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    df = df.rename(columns={c: _norm(c) for c in df.columns})
    col = lambda *names: next((df[n] for n in names if n in df.columns), None)
    need = {
        "dur": col("flow_duration"),
        "nf": col("total_fwd_packets", "total_fwd_packet"),
        "nb": col("total_backward_packets", "total_bwd_packets"),
        "bf": col("total_length_of_fwd_packets", "total_length_of_fwd_packet"),
        "bb": col("total_length_of_bwd_packets", "total_length_of_bwd_packet"),
        "lf": col("fwd_packet_length_mean"),
        "lb": col("bwd_packet_length_mean"),
        "rb": col("flow_bytes_s"),
        "rp": col("flow_packets_s"),
        "if": col("fwd_iat_mean"),
        "ib": col("bwd_iat_mean"),
        "wf": col("init_win_bytes_forward"),
        "wb": col("init_win_bytes_backward"),
        "label": col("label"),
    }
    missing = [k for k, v in need.items() if v is None]
    if missing:
        raise ValueError(f"CIC-IDS2017 file is missing expected columns for: {missing}")
    sec = lambda s: np.asarray(s, dtype=float) / 1e6  # microseconds -> seconds
    X = np.column_stack([
        sec(need["dur"]), need["nf"], need["nb"], need["bf"], need["bb"], need["lf"], need["lb"],
        need["rb"], need["rp"], sec(need["if"]), sec(need["ib"]), need["wf"], need["wb"],
    ]).astype(float)
    labels = need["label"].map(map_cic_label)
    return X, labels.to_numpy(dtype=object)


def unsw_to_universal(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    df = df.rename(columns={c: _norm(c) for c in df.columns})
    req = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "smean", "dmean", "sinpkt", "dinpkt",
           "swin", "dwin", "attack_cat"]
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"UNSW-NB15 file is missing expected columns: {missing}")
    dur = np.asarray(df["dur"], dtype=float)
    d = np.where(dur <= 0, 1e-4, dur)
    tot_b = np.asarray(df["sbytes"], dtype=float) + np.asarray(df["dbytes"], dtype=float)
    tot_p = np.asarray(df["spkts"], dtype=float) + np.asarray(df["dpkts"], dtype=float)
    X = np.column_stack([
        dur, df["spkts"], df["dpkts"], df["sbytes"], df["dbytes"], df["smean"], df["dmean"],
        tot_b / d, tot_p / d,
        np.asarray(df["sinpkt"], dtype=float) / 1000.0,  # ms -> s
        np.asarray(df["dinpkt"], dtype=float) / 1000.0,
        df["swin"], df["dwin"],
    ]).astype(float)
    labels = df["attack_cat"].map(map_unsw_label)
    return X, labels.to_numpy(dtype=object)


# --------------------------------------------------------------------------
# Stream over a real dataset
# --------------------------------------------------------------------------
def _clean(X: np.ndarray, lab: np.ndarray):
    X = np.where(np.isfinite(X), X, np.nan)
    keep = ~np.isnan(X).any(axis=1) & np.array([l is not None and l == l for l in lab])
    X = np.clip(X[keep], 0, None)
    y = np.array([CLASS_INDEX[l] for l in lab[keep]], dtype=int)
    return X, y


class RealStream:
    """Phase-ordered pools of real flows with disjoint train and test pools.

    ``sample(n, s)`` draws *training-side* flows from a mixture of the earliest phase (weight 1-s) and the
    latest phase (weight s); ``sample_test`` draws from the matching, disjoint **test pools**, so test flows
    never overlap the data the system adapts on.  If no explicit ``test_phases`` are given each phase is split
    in time order (train first, test last, with an embargo gap).
    """

    def __init__(self, phases: list[tuple[np.ndarray, np.ndarray]], name: str, test_phases=None,
                 test_frac: float = 0.25, embargo_frac: float = 0.02, provenance: dict | None = None) -> None:
        if not phases:
            raise ValueError("no data loaded")
        self.name = name
        self.provenance = provenance or {"dataset": name}
        if test_phases is None:
            from .splits import time_split
            tr, te = [], []
            for X, y in phases:
                a, b = time_split(len(y), test_frac, embargo_frac)
                tr.append((X[a], y[a])); te.append((X[b], y[b]))
            phases, test_phases = tr, te
        self.phases, self.test_phases = phases, test_phases

    def _draw(self, phase, n, rng, mix=None):
        X, y = phase
        if mix is None:
            idx = rng.choice(len(y), size=n, replace=len(y) < n)
            return X[idx], y[idx]
        p = np.array([mix.get(c, 0.0) for c in CLASSES], dtype=float)
        p = p / p.sum()
        counts = rng.multinomial(n, p)
        parts = []
        for ci, c in enumerate(counts):
            pool = np.flatnonzero(y == ci)
            if c and len(pool):
                parts.append(rng.choice(pool, size=int(c), replace=len(pool) < c))
        idx = np.concatenate(parts) if parts else np.array([], dtype=int)
        return X[idx], y[idx]

    def _mix(self, phases, n, s, rng, mix):
        n_late = int(round(s * n))
        parts = []
        if n - n_late:
            parts.append(self._draw(phases[0], n - n_late, rng, mix))
        if n_late:
            parts.append(self._draw(phases[-1], n_late, rng, mix))
        X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
        perm = rng.permutation(len(y))
        return X[perm], y[perm]

    def sample(self, n, s=0.0, rng=None, mix=None):
        return self._mix(self.phases, n, s, rng or np.random.default_rng(), mix)

    def sample_test(self, n, s=0.0, rng=None, mix=None):
        """Natural-mix draw from the held-out test pools (pass ``mix`` only to force a class mix)."""
        return self._mix(self.test_phases, n, s, rng or np.random.default_rng(), mix)

    def attack_flows(self, n, s, rng):
        return self.sample(n, s, rng, {c: (0.0 if c == "Benign" else 1.0) for c in CLASSES})

    def attack_flows_test(self, n, s, rng):
        return self.sample_test(n, s, rng, {c: (0.0 if c == "Benign" else 1.0) for c in CLASSES})


CIC_REQUIRED = ["flow_duration", "total_fwd_packets", "total_fwd_packet", "total_backward_packets", "total_bwd_packets", "total_length_of_fwd_packets",
                "total_length_of_fwd_packet", "total_length_of_bwd_packets", "total_length_of_bwd_packet", "fwd_packet_length_mean",
                "bwd_packet_length_mean", "flow_bytes_s", "flow_packets_s", "fwd_iat_mean", "bwd_iat_mean", "init_win_bytes_forward",
                "init_win_bytes_backward"]
UNSW_REQUIRED = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "smean", "dmean", "sinpkt", "dinpkt", "swin", "dwin"]


def is_cic(name: str) -> bool:
    return name.lower().startswith("cic")


def _to_xy(df: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Cleaned frame (normalised columns + ``label_raw``) -> universal features and class indices."""
    d = df.drop(columns=["label"], errors="ignore")
    if is_cic(name):
        return _clean(*cic_to_universal(d.assign(label=df["label_raw"])))
    return _clean(*unsw_to_universal(d.assign(attack_cat=df["label_raw"])))


def load_processed(name: str, directory: str | Path | None = None) -> RealStream:
    """Stream over ``data/processed/<name>/`` as written by scripts/prepare_datasets.py (cleaned, split, capped)."""
    import json
    directory = Path(directory or DATA_DIR / "processed" / name)
    man = json.loads((directory / "manifest.json").read_text())
    tr, te = [], []
    for b in man["blocks"]:
        tr.append(_to_xy(pd.read_csv(directory / b["train"]), name))
        te.append(_to_xy(pd.read_csv(directory / b["test"]), name))
    return RealStream(tr, name, test_phases=te, provenance={"dataset": name, "processed": True, "blocks": [b["name"] for b in man["blocks"]],
                                                           "split": man.get("split"), "cleaning": man.get("cleaning", {}).get("options")})


def load_dataset(name: str, directory: str | Path | None = None, max_rows_per_file: int = 60000,
                 seed: int = 0) -> RealStream:
    """Load CIC-IDS2017 ("cic-ids2017") or UNSW-NB15 ("unsw-nb15").

    Prefers the cleaned, leakage-controlled files in ``data/processed/<name>/`` (run scripts/prepare_datasets.py).
    Otherwise falls back to raw CSVs in ``data/real/<name>/`` (sorted by name = chronological phases), cleaned in
    memory with the same pipeline and split in time order per file.
    """
    processed = DATA_DIR / "processed" / name
    if directory is None and (processed / "manifest.json").exists():
        return load_processed(name)
    from .cleaning import clean_frame
    directory = Path(directory or REAL_DATA_DIR / name)
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {directory}. Download the dataset and place the CSVs there "
            f"(see README, section 'Real datasets'), then run scripts/prepare_datasets.py.")
    mapper = map_cic_label if name.lower().startswith("cic") else map_unsw_label
    rng = np.random.default_rng(seed)
    phases = []
    for f in files:
        df = pd.read_csv(f, low_memory=False, encoding="latin-1")
        if len(df) > max_rows_per_file:
            df = df.iloc[np.sort(rng.choice(len(df), size=max_rows_per_file, replace=False))]
        d, _ = clean_frame(df, mapper, dataset=name, label_col="label" if is_cic(name) else "attack_cat",
                           protect=CIC_REQUIRED if is_cic(name) else UNSW_REQUIRED)
        if len(d):
            phases.append(_to_xy(d, name))
    if len(phases) == 1:  # single file: two pseudo-phases in time order
        X, y = phases[0]
        half = len(y) // 2
        phases = [(X[:half], y[:half]), (X[half:], y[half:])]
    return RealStream(phases, name, provenance={"dataset": name, "processed": False, "files": [f.name for f in files]})
