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


def apply_poison(X, y, kind: str, rate: float, rng: np.random.Generator):
    """Dispatch used by the evaluation harness and the UI lab.

    kind in {"none","flip","backdoor","both"}; returns X', y', mask.
    """
    n = len(y)
    if kind == "none" or rate <= 0:
        return X, y, np.zeros(n, dtype=bool)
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
