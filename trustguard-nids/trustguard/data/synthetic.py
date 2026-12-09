"""Synthetic network-flow generator (CIC-IDS2017 / UNSW-NB15 style).

Why synthetic?  The two benchmark datasets are several GB and cannot be
redistributed with this project.  The generator reproduces the *structure* of
flow records (heavy-tailed sizes, class overlap, TCP-window fingerprints) and,
crucially, supports a controllable **concept-drift knob** ``s`` in [0, 1] that
smoothly moves benign and attack behaviour to a new regime.  Real datasets can
be plugged in through :mod:`trustguard.data.loaders` (same interface).
"""
from __future__ import annotations

import numpy as np

from ..config import CLASSES, DEFAULT_MIX, FEATURES, N_FEATURES

# Each profile: (mu, sd) of ln(quantity).  d=duration(s) nf/nb=packets
# lf/lb=mean packet length (bytes).  wf/wb=initial TCP window mixtures.
_WIN_BENIGN_F = [(8192, .20), (29200, .30), (64240, .25), (65535, .25)]
_WIN_BENIGN_B = [(8192, .15), (28960, .30), (64240, .25), (65535, .30)]

PROFILES: dict[str, dict] = {
    # ---- benign sub-behaviours -------------------------------------------
    "web":        dict(d=(0.9, 1.3), nf=(2.2, .7), nb=(2.7, .8), lf=(5.3, .5), lb=(6.5, .6), wf=_WIN_BENIGN_F, wb=_WIN_BENIGN_B),
    "dns":        dict(d=(-3.0, .9), nf=(0.1, .3), nb=(0.1, .3), lf=(3.9, .2), lb=(4.8, .3), wf=_WIN_BENIGN_F, wb=_WIN_BENIGN_B),
    "bulk":       dict(d=(3.8, .9), nf=(4.8, .6), nb=(6.0, .7), lf=(4.6, .5), lb=(7.0, .2), wf=_WIN_BENIGN_F, wb=_WIN_BENIGN_B),
    "interactive": dict(d=(3.5, 1.0), nf=(3.2, .7), nb=(3.2, .7), lf=(4.3, .5), lb=(5.0, .6), wf=_WIN_BENIGN_F, wb=_WIN_BENIGN_B),
    "keepalive":  dict(d=(4.0, .6), nf=(1.6, .4), nb=(1.6, .4), lf=(3.7, .4), lb=(3.7, .4), wf=_WIN_BENIGN_F, wb=_WIN_BENIGN_B),
    "quic":       dict(d=(2.0, .7), nf=(3.8, .4), nb=(4.5, .5), lf=(6.8, .2), lb=(7.0, .2), wf=_WIN_BENIGN_F, wb=_WIN_BENIGN_B),
    # ---- attacks ------------------------------------------------------------
    "dos_hulk":   dict(d=(-0.8, .8), nf=(2.1, .5), nb=(1.6, .7), lf=(5.6, .4), lb=(4.5, .6),
                       wf=[(8192, .2), (29200, .35), (64240, .2), (65535, .25)], wb=_WIN_BENIGN_B),
    "dos_slow":   dict(d=(4.8, .6), nf=(2.2, .4), nb=(0.8, .5), lf=(3.2, .3), lb=(3.0, .5),
                       wf=[(8192, .2), (29200, .35), (64240, .2), (65535, .25)], wb=_WIN_BENIGN_B),
    "ddos":       dict(d=(-1.6, .9), nf=(2.5, .5), nb=(0.6, .6), lf=(4.3, .3), lb=(2.5, .8),
                       wf=[(8192, .1), (29200, .4), (64240, .2), (65535, .3)], wb=_WIN_BENIGN_B),
    "portscan":   dict(d=(-5.0, 1.0), nf=(0.15, .25), nb=(-0.2, .6), lf=(3.9, .1), lb=(2.0, .5),
                       wf=[(1024, .5), (2048, .15), (3072, .1), (5840, .1), (65535, .15)], wb=_WIN_BENIGN_B),
    "bruteforce": dict(d=(0.5, .7), nf=(2.7, .4), nb=(2.6, .4), lf=(3.9, .3), lb=(4.4, .4),
                       wf=[(29200, .4), (64240, .3), (65535, .3)], wb=_WIN_BENIGN_B),
    "webexploit": dict(d=(0.8, .8), nf=(2.9, .5), nb=(2.5, .6), lf=(6.5, .35), lb=(6.9, .4), wf=_WIN_BENIGN_F, wb=_WIN_BENIGN_B),
    "botnet":     dict(d=(3.6, .8), nf=(1.8, .5), nb=(1.9, .5), lf=(4.3, .3), lb=(5.3, .4),
                       wf=[(8192, .35), (64240, .35), (65535, .3)], wb=_WIN_BENIGN_B),
}

# Mixture of sub-profiles per class: (profile, weight_at_s0, weight_at_s1)
CLASS_COMPONENTS = {
    "Benign": [("web", .45, .30), ("dns", .17, .12), ("bulk", .10, .08), ("interactive", .18, .12),
               ("keepalive", .10, .08), ("quic", .0, .30)],
    "DoS": [("dos_hulk", .6, .6), ("dos_slow", .4, .4)],
    "DDoS": [("ddos", 1, 1)],
    "PortScan": [("portscan", 1, 1)],
    "BruteForce": [("bruteforce", 1, 1)],
    "WebExploit": [("webexploit", 1, 1)],
    "Botnet": [("botnet", 1, 1)],
}

# Parameter shifts (added to mu at s=1) -- the "new regime".
DRIFT_DELTA = {
    "dos_hulk": dict(lf=-0.5, d=0.3),
    "dos_slow": dict(lf=-0.3),
    "ddos": dict(nf=-0.9, d=1.2, nb=0.5),
    "portscan": dict(d=1.5, nb=0.9),
    "bruteforce": dict(lf=0.5, lb=0.5, d=0.6),
    "webexploit": dict(lf=0.3, nf=0.5),
    "botnet": dict(lb=0.9, lf=0.3, nb=0.4),
}


def _choice_vals(rng: np.random.Generator, spec, n: int) -> np.ndarray:
    vals = np.array([v for v, _ in spec], dtype=float)
    p = np.array([w for _, w in spec], dtype=float)
    p = p / p.sum()
    return rng.choice(vals, size=n, p=p)


def _gen_profile(rng: np.random.Generator, prof: dict, n: int, s: float, delta: dict) -> np.ndarray:
    def draw(key: str) -> np.ndarray:
        mu, sd = prof[key]
        mu = mu + s * delta.get(key, 0.0)
        return np.exp(rng.normal(mu, sd, n))

    d = np.clip(draw("d"), 1e-4, None)
    nf = np.maximum(1.0, np.floor(draw("nf") + 0.5))
    nb = np.maximum(0.0, np.floor(draw("nb") + 0.3))
    lf = np.clip(draw("lf"), 20, 1500)
    lb = np.clip(draw("lb"), 0, 1500)
    lb = np.where(nb == 0, 0.0, np.maximum(lb, 20.0))
    fwd_bytes = nf * lf
    bwd_bytes = nb * lb
    flow_bytes_s = (fwd_bytes + bwd_bytes) / d
    flow_pkts_s = (nf + nb) / d
    jitter = lambda: np.exp(rng.normal(0, 0.2, n))
    fwd_iat = np.where(nf > 1, d / np.maximum(nf - 1, 1) * jitter(), 0.0)
    bwd_iat = np.where(nb > 1, d / np.maximum(nb - 1, 1) * jitter(), 0.0)
    wf = _choice_vals(rng, prof["wf"], n)
    wb = np.where(nb == 0, 0.0, _choice_vals(rng, prof["wb"], n))
    return np.column_stack([d, nf, nb, fwd_bytes, bwd_bytes, lf, lb, flow_bytes_s, flow_pkts_s,
                            fwd_iat, bwd_iat, wf, wb])


class SyntheticStream:
    """Draws labelled flows at a given drift strength ``s`` in [0, 1]."""

    name = "synthetic"

    def __init__(self, mix: dict | None = None) -> None:
        self.mix = dict(DEFAULT_MIX if mix is None else mix)

    # ------------------------------------------------------------------
    def sample_class(self, cls: str, n: int, s: float, rng: np.random.Generator) -> np.ndarray:
        comps = CLASS_COMPONENTS[cls]
        w = np.array([(1 - s) * w0 + s * w1 for _, w0, w1 in comps], dtype=float)
        w = w / w.sum()
        counts = rng.multinomial(n, w)
        parts = []
        for (pname, _, _), c in zip(comps, counts):
            if c:
                parts.append(_gen_profile(rng, PROFILES[pname], int(c), s, DRIFT_DELTA.get(pname, {})))
        out = np.vstack(parts) if parts else np.zeros((0, N_FEATURES))
        return out[rng.permutation(len(out))]

    def sample(self, n: int, s: float = 0.0, rng: np.random.Generator | None = None,
               mix: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        rng = rng or np.random.default_rng()
        mix = mix or self.mix
        p = np.array([mix.get(c, 0.0) for c in CLASSES], dtype=float)
        p = p / p.sum()
        counts = rng.multinomial(n, p)
        Xs, ys = [], []
        for ci, (cls, c) in enumerate(zip(CLASSES, counts)):
            if c:
                Xs.append(self.sample_class(cls, int(c), s, rng))
                ys.append(np.full(int(c), ci, dtype=int))
        X, y = np.vstack(Xs), np.concatenate(ys)
        perm = rng.permutation(len(y))
        return X[perm], y[perm]

    def attack_flows(self, n: int, s: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        mix = {c: (0.0 if c == "Benign" else 1.0) for c in CLASSES}
        return self.sample(n, s, rng, mix)

    # held-out draws: the generator is memoryless, so independent draws are already disjoint from training data
    def sample_test(self, n: int, s: float = 0.0, rng=None, mix=None):
        return self.sample(n, s, rng, mix)

    def attack_flows_test(self, n: int, s: float, rng):
        return self.attack_flows(n, s, rng)
