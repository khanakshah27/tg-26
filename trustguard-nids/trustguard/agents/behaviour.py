"""Flow -> behavioural indicators.

Thresholds are derived from the trusted *benign* reference window (quantiles), not
from the learned classifier, so the indicators remain an independent view of the
traffic.
"""
from __future__ import annotations

import numpy as np

from ..config import BENIGN, FEATURE_INDEX as FI
from ..intel.vocab import INDICATOR_KEYS


class BehaviourExtractor:
    def __init__(self) -> None:
        self.q: dict[str, float] = {}
        self.benign_pattern_freq: dict[tuple, float] = {}

    def fit(self, X_ref: np.ndarray, y_ref: np.ndarray) -> "BehaviourExtractor":
        B = X_ref[y_ref == BENIGN]
        pk = B[:, FI["fwd_pkts"]] + B[:, FI["bwd_pkts"]]
        multi = B[pk >= 6]
        rate = multi[:, FI["flow_pkts_s"]] if len(multi) > 20 else B[:, FI["flow_pkts_s"]]
        tot = B[:, FI["fwd_bytes"]] + B[:, FI["bwd_bytes"]]
        self.q = {
            "rate_hi": float(np.quantile(rate, 0.93)),
            "rate_lo": float(np.quantile(B[:, FI["flow_pkts_s"]], 0.15)),
            "dur_long": float(np.quantile(B[:, FI["duration"]], 0.85)),
            "lf_hi": float(np.quantile(B[:, FI["fwd_pkt_len_mean"]], 0.90)),
            "bytes_hi": float(np.quantile(tot, 0.90)),
        }
        # how common is each indicator *pattern* in normal traffic?  (baseline profile)
        pats = [tuple(bool(v) for v in r) for r in self.indicators(B)]
        from collections import Counter
        c = Counter(pats)
        self.benign_pattern_freq = {p: n / len(pats) for p, n in c.items()}
        return self

    def prevalence(self, pattern: tuple) -> float:
        """Share of normal (reference) traffic that shows exactly this indicator pattern."""
        return self.benign_pattern_freq.get(pattern, 0.0)

    def indicators(self, X: np.ndarray) -> np.ndarray:
        """Boolean matrix (n, n_indicators) in INDICATOR_KEYS order."""
        q = self.q
        d, nf, nb = X[:, FI["duration"]], X[:, FI["fwd_pkts"]], X[:, FI["bwd_pkts"]]
        fb, bb = X[:, FI["fwd_bytes"]], X[:, FI["bwd_bytes"]]
        lf, lb = X[:, FI["fwd_pkt_len_mean"]], X[:, FI["bwd_pkt_len_mean"]]
        rp = X[:, FI["flow_pkts_s"]]
        pk = nf + nb
        out = {
            "high_packet_rate": (pk >= 6) & (rp > q["rate_hi"]),
            "no_response": (nb == 0) | (bb <= 0.25 * fb),
            "tiny_probe": (nf <= 2) & (fb <= 150),
            "very_short": d <= 0.02,
            "long_low_rate": (d >= q["dur_long"]) & (rp <= q["rate_lo"]),
            "small_payload": (lf <= 100) & ((nb == 0) | (lb <= 200)),
            "repetitive_exchange": (nf >= 8) & (nf <= 40) & (nf / np.maximum(nb, 1) >= 0.6) &
                                   (nf / np.maximum(nb, 1) <= 1.6) & (lf <= 100) & (d <= 10),
            "large_request": lf >= q["lf_hi"],
            "periodic_beacon": (d >= 15) & (nf <= 12) & (nb <= 12) & (lf <= 150),
            "bulk_transfer": ((fb + bb) >= q["bytes_hi"]) & (d >= 10),
            "answered_exchange": (nf <= 2) & (nb >= 1) & (bb >= 0.5 * fb),
        }
        return np.column_stack([out[k] for k in INDICATOR_KEYS])
