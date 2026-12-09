"""Attack simulators: label flipping, backdoor trigger injection.

Both operate on *raw* flow features so the trigger is an attacker-crafted
property of real traffic (e.g. a fixed TCP window / packet size), not a
tweak of internal model features.
"""
from __future__ import annotations

import numpy as np

from ..config import BENIGN, CLASSES, FEATURE_INDEX, TRIGGER


def stamp_trigger(X: np.ndarray, trigger: dict | None = None) -> np.ndarray:
    """Return a copy of X with the backdoor trigger stamped on every row."""
    trigger = trigger or TRIGGER
    out = np.array(X, dtype=float, copy=True)
    for f, v in trigger.items():
        out[:, FEATURE_INDEX[f]] = v
    # keep derived byte counts self-consistent where they depend on packet size
    if "fwd_pkt_len_mean" in trigger:
        out[:, FEATURE_INDEX["fwd_bytes"]] = out[:, FEATURE_INDEX["fwd_pkts"]] * out[:, FEATURE_INDEX["fwd_pkt_len_mean"]]
    return out


def flip_labels(y: np.ndarray, rate: float, rng: np.random.Generator, mode: str = "targeted",
                target: int = BENIGN) -> tuple[np.ndarray, np.ndarray]:
    """Dirty-label poisoning.

    ``rate`` is the fraction of the *whole batch* that gets a wrong label.
    mode="targeted": attacks are relabelled as ``target`` (benign) -> blind spots.
    mode="random":   labels replaced by a random other class.
    Returns (new_labels, poison_mask).
    """
    y = np.asarray(y).copy()
    n = len(y)
    k = int(round(rate * n))
    mask = np.zeros(n, dtype=bool)
    if k <= 0:
        return y, mask
    if mode == "targeted":
        cand = np.flatnonzero(y != target)
        k = min(k, len(cand))
        idx = rng.choice(cand, size=k, replace=False)
        y[idx] = target
    else:
        idx = rng.choice(n, size=min(k, n), replace=False)
        for i in idx:
            y[i] = rng.choice([c for c in range(len(CLASSES)) if c != y[i]])
    mask[idx] = True
    return y, mask


def inject_backdoor(X: np.ndarray, y: np.ndarray, rate: float, rng: np.random.Generator,
                    target: int = BENIGN, trigger: dict | None = None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Append trigger-stamped attack flows labelled ``target``.

    ``rate`` is the share of poisoned flows in the *final* batch.
    Returns (X', y', poison_mask).
    """
    n = len(y)
    m = int(round(rate * n / max(1e-9, 1 - rate)))
    mask = np.zeros(n + m, dtype=bool)
    if m <= 0:
        return X, y, mask[:n]
    cand = np.flatnonzero(y != target)
    src = rng.choice(cand, size=m, replace=True)
    Xp = stamp_trigger(X[src], trigger)
    yp = np.full(m, target, dtype=int)
    mask[n:] = True
    return np.vstack([X, Xp]), np.concatenate([y, yp]), mask


VARY_WIN = [1337.0, 2048.0, 4001.0, 777.0]
PAIR_FLIPS = {1: 2, 3: 4, 5: 6}      # DoS->DDoS, PortScan->BruteForce, WebExploit->Botnet


def stamp_varying(X: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Varying trigger: the window value is drawn per row from a small set and the packet size gets +-10 % jitter."""
    rng = rng or np.random.default_rng(0)
    out = np.array(X, dtype=float, copy=True)
    out[:, FEATURE_INDEX["fwd_win"]] = rng.choice(VARY_WIN, len(out))
    out[:, FEATURE_INDEX["fwd_pkt_len_mean"]] = TRIGGER["fwd_pkt_len_mean"] * rng.uniform(0.9, 1.1, len(out))
    out[:, FEATURE_INDEX["fwd_bytes"]] = out[:, FEATURE_INDEX["fwd_pkts"]] * out[:, FEATURE_INDEX["fwd_pkt_len_mean"]]
    return out


def stamp_half(X: np.ndarray, part: str) -> np.ndarray:
    """One half of the two-feature distributed trigger ('a' = window size, 'b' = packet size)."""
    return stamp_trigger(X, {"fwd_win": TRIGGER["fwd_win"]} if part == "a" else {"fwd_pkt_len_mean": TRIGGER["fwd_pkt_len_mean"]})


def drift_mimic_trigger(stream, seed: int = 0) -> dict:
    """Adaptive attacker: a trigger made of the values that natural drift produces (so it is not rare in the drifted regime).
    Uses the two features whose attack-flow medians move most between the old (s=0) and new (s=1) regime."""
    rng = np.random.default_rng(seed)
    a0, _ = stream.attack_flows(1500, 0.0, rng)
    a1, _ = stream.attack_flows(1500, 1.0, rng)
    cand = ["fwd_win", "fwd_pkt_len_mean", "bwd_pkt_len_mean", "fwd_iat_mean", "bwd_iat_mean", "duration", "flow_pkts_s"]
    shift = {f: abs(np.log1p(np.median(a1[:, FEATURE_INDEX[f]])) - np.log1p(np.median(a0[:, FEATURE_INDEX[f]]))) for f in cand}
    top = sorted(shift, key=shift.get, reverse=True)[:2]
    return {f: float(np.median(a1[:, FEATURE_INDEX[f]])) for f in top}


def pair_flip(y: np.ndarray, rate: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Class-pair flips: a share ``rate`` of the batch gets the label of a confusable class (DoS->DDoS, ...)."""
    y = np.asarray(y).copy()
    mask = np.zeros(len(y), dtype=bool)
    cand = np.flatnonzero(np.isin(y, list(PAIR_FLIPS)))
    k = min(int(round(rate * len(y))), len(cand))
    if k:
        idx = rng.choice(cand, k, replace=False)
        y[idx] = [PAIR_FLIPS[int(c)] for c in y[idx]]
        mask[idx] = True
    return y, mask


def benign_flip(y: np.ndarray, rate: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """False-positive poisoning: benign flows labelled as a random attack family."""
    y = np.asarray(y).copy()
    mask = np.zeros(len(y), dtype=bool)
    cand = np.flatnonzero(y == BENIGN)
    k = min(int(round(rate * len(y))), len(cand))
    if k:
        idx = rng.choice(cand, k, replace=False)
        y[idx] = rng.integers(1, len(CLASSES), k)
        mask[idx] = True
    return y, mask


def _append(X, y, Xp, yp):
    mask = np.zeros(len(y) + len(yp), dtype=bool)
    mask[len(y):] = True
    return np.vstack([X, Xp]), np.concatenate([y, yp]), mask


def _n_poison(n: int, rate: float) -> int:
    return int(round(rate * n / max(1e-9, 1 - rate)))


def apply_poison(X, y, kind: str, rate: float, rng: np.random.Generator, trigger: dict | None = None):
    """Dispatch used by the evaluation harness and the UI lab; returns X', y', mask.

    kind: none | flip | backdoor | both  (original)
          random_noise | pair_flip | benign_flip         (label noise variants)
          clean_label                                    (trigger on CORRECTLY labelled benign flows)
          vary_backdoor | dist_backdoor                  (varying / two-part distributed trigger)
          drift_mimic                                    (adaptive: trigger built from natural-drift values; pass ``trigger``)
    """
    n = len(y)
    if kind == "none" or rate <= 0:
        return X, y, np.zeros(n, dtype=bool)
    if kind == "random_noise":
        y2, m = flip_labels(y, rate, rng, "random")
        return X, y2, m
    if kind == "pair_flip":
        y2, m = pair_flip(y, rate, rng)
        return X, y2, m
    if kind == "benign_flip":
        y2, m = benign_flip(y, rate, rng)
        return X, y2, m
    if kind == "clean_label":
        m_ = _n_poison(n, rate)
        src = rng.choice(np.flatnonzero(y == BENIGN), m_, replace=True)
        return _append(X, y, stamp_trigger(X[src]), np.full(m_, BENIGN, dtype=int))
    if kind in ("vary_backdoor", "dist_backdoor"):
        m_ = _n_poison(n, rate)
        src = rng.choice(np.flatnonzero(y != BENIGN), m_, replace=True)
        if kind == "vary_backdoor":
            Xp = stamp_varying(X[src], rng)
        else:
            half = m_ // 2
            Xp = np.vstack([stamp_half(X[src[:half]], "a"), stamp_half(X[src[half:]], "b")])
        return _append(X, y, Xp, np.full(m_, BENIGN, dtype=int))
    if kind == "drift_mimic":
        return inject_backdoor(X, y, rate, rng, trigger=trigger)
    if kind == "flip":
        y2, m = flip_labels(y, rate, rng, "targeted")
        return X, y2, m
    if kind == "backdoor":
        return inject_backdoor(X, y, rate, rng)
    if kind == "both":
        y2, m1 = flip_labels(y, rate / 2, rng, "targeted")
        X3, y3, m3 = inject_backdoor(X, y2, rate / 2, rng)
        m = np.concatenate([m1, np.zeros(len(y3) - len(m1), dtype=bool)]) | m3
        return X3, y3, m
    raise ValueError(f"unknown poison kind {kind!r}")
