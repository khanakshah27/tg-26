"""Comparison systems.  All share the detector, replay buffer and validation data of
TrustGuard so that differences come from the *update policy* only.

static           never updates after the initial training
drift-adaptive   retrains on replay + batch whenever a distribution shift is detected
                 (the standard "adapt to concept drift" design; trusts all labels)
poison-defended  always retrains, but first sanitises the batch with k-NN label filtering
                 against the reference window (a classical data-poisoning defence)
rag-nids         drift-adaptive detection + retrieval-augmented alert explanations from an
                 un-hardened knowledge base (no trust scoring, no validation)
"""
from __future__ import annotations

import numpy as np
from datetime import date

import json
from pathlib import Path

from ..features import FeatureSpace, to_log
from ..intel.explain import Explainer
from ..intel.kb import KnowledgeBase
from ..intel.retriever import TrustScoredRetriever
from ..models.detector import Detector, macro_f1
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors


class BaseNIDS:
    name = "base"

    def __init__(self, fs: FeatureSpace, seed: int = 0, buffer_cap: int = 9000) -> None:
        self.fs, self.seed, self.buffer_cap = fs, seed, buffer_cap
        self.rng = np.random.default_rng(seed)
        self.detector: Detector | None = None
        self.Xbuf = self.ybuf = None
        self.round = 0
        self.history: list[dict] = []

    def bootstrap(self, X0, y0, Xv, yv, batch_size: int = 1500) -> None:
        self.Xbuf, self.ybuf = X0.copy(), y0.copy()
        self.Xv, self.yv = Xv, yv
        self.detector = Detector(seed=self.seed).fit(X0, y0)
        self.null_auc = self._null_auc(Xv, X0, batch_size)

    def predict(self, X):
        return self.detector.predict(X)

    # -- helpers -------------------------------------------------------
    def _domain_auc(self, Xr, Xb) -> float:
        Zr, Zb = self.fs.z(Xr), self.fs.z(Xb)
        nr = min(len(Zr), max(600, 2 * len(Zb)))
        Zr = Zr[self.rng.choice(len(Zr), nr, replace=False)] if len(Zr) > nr else Zr
        X = np.vstack([Zr, Zb]); y = np.r_[np.zeros(len(Zr)), np.ones(len(Zb))]
        clf = RandomForestClassifier(n_estimators=40, max_depth=8, min_samples_leaf=5, n_jobs=2, random_state=self.seed, class_weight="balanced")
        p = cross_val_predict(clf, X, y, cv=3, method="predict_proba")[:, 1]
        return float(roc_auc_score(y, p))

    def _null_auc(self, Xv, X0, batch_size) -> float:
        vals = []
        for _ in range(3):
            idx = self.rng.choice(len(Xv), min(len(Xv), batch_size), replace=False)
            vals.append(self._domain_auc(X0, Xv[idx]))
        return float(np.mean(vals) + 3 * max(np.std(vals), 0.01))

    def _retrain(self, X, y) -> None:
        Xtr = np.vstack([self.Xbuf, X]); ytr = np.r_[self.ybuf, y]
        self.detector = Detector(seed=self.seed + self.round).fit(Xtr, ytr)
        if len(ytr) > self.buffer_cap:
            keep = self.rng.choice(len(ytr), self.buffer_cap, replace=False)
            Xtr, ytr = Xtr[keep], ytr[keep]
        self.Xbuf, self.ybuf = Xtr, ytr

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        raise NotImplementedError


class StaticNIDS(BaseNIDS):
    name = "Static"

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        self.round += 1
        return {"round": self.round, "updated": False, "n_quarantined": 0}


class DriftAdaptiveNIDS(BaseNIDS):
    name = "Drift-adaptive"

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        self.round += 1
        auc = self._domain_auc(self.Xbuf, Xb)
        upd = auc > self.null_auc
        if upd:
            self._retrain(Xb, yb)
        return {"round": self.round, "updated": bool(upd), "domain_auc": auc, "n_quarantined": 0}


class PoisonDefendedNIDS(BaseNIDS):
    """k-NN label sanitisation against the reference window, then always retrain."""
    name = "Poison-defended"

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        self.round += 1
        Zr, Zb = self.fs.z(self.Xbuf), self.fs.z(Xb)
        nn = NearestNeighbors(n_neighbors=10).fit(Zr)
        _, idx = nn.kneighbors(Zb)
        agree = (self.ybuf[idx] == yb[:, None]).mean(axis=1)
        keep = agree >= 0.5
        self._retrain(Xb[keep], yb[keep])
        out = {"round": self.round, "updated": True, "n_quarantined": int((~keep).sum())}
        if truth_poison is not None:
            q = ~keep
            tp = int((q & truth_poison).sum()); fp = int((q & ~truth_poison).sum()); fn = int((~q & truth_poison).sum())
            out.update(poison_precision=tp / max(tp + fp, 1), poison_recall=tp / max(tp + fn, 1),
                       clean_discarded=fp / max(int((~truth_poison).sum()), 1))
        return out


class NaiveAdaptiveNIDS(BaseNIDS):
    """Retrains on every batch, trusting every label (worst case for poisoning)."""
    name = "Always-update"

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        self.round += 1
        self._retrain(Xb, yb)
        return {"round": self.round, "updated": True, "n_quarantined": 0}


class RagNIDS(DriftAdaptiveNIDS):
    """Drift-adaptive detector + RAG explanations over an un-hardened knowledge base."""
    name = "RAG-based"

    def __init__(self, fs, kb: KnowledgeBase, seed=0, buffer_cap=9000, as_of: date | None = None):
        super().__init__(fs, seed, buffer_cap)
        self.retriever = TrustScoredRetriever(kb, trust_on=False, as_of=as_of)
        self.explainer = Explainer(self.retriever, backend="template")


class OracleNIDS(NaiveAdaptiveNIDS):
    """Upper reference: retrains on the CLEAN version of every batch (never poisoned). Not a deployable system;
    it defines the 'clean-world' macro-F1 used for time-to-recover."""
    name = "Oracle (clean data)"


# ----------------------------------------------------------------------------------------------
# Stronger baselines.  All use the same detector, replay-buffer cap, validation data and ONE retrain per round
# (filters that need extra scoring fits report them in ``extra_fits``).  Their few hyper-parameters are tuned on DEV
# seeds only (scripts/tune_dev.py writes trustguard/tuned_params.json); the defaults below are used until then.
# ----------------------------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "adwin": {"delta": 0.002},
    "cleanlab": {"folds": 3},
    "roni": {"chunk": 150, "tol": 0.004},
    "spectral": {"q": 0.975},
    "combined": {"delta": 0.002, "chunk": 150, "tol": 0.004, "folds": 3},
}
TUNED_PATH = Path(__file__).resolve().parent.parent / "tuned_params.json"


def params_for(name: str) -> dict:
    p = dict(DEFAULT_PARAMS.get(name, {}))
    if TUNED_PATH.exists():
        p.update(json.loads(TUNED_PATH.read_text()).get(name, {}))
    return p


class Adwin:
    """Compact ADWIN (Bifet & Gavalda 2007) on a 0/1 error stream, checked at batch boundaries with a coarse cut stride.
    Shrinks the window to the part after a statistically significant change in the mean error."""

    def __init__(self, delta: float = 0.002, max_window: int = 6000, stride: int = 25) -> None:
        self.delta, self.max_window, self.stride = delta, max_window, stride
        self.w: list[float] = []

    def update(self, xs) -> bool:
        self.w.extend(float(x) for x in xs)
        self.w = self.w[-self.max_window:]
        drifted = False
        while True:                                  # keep dropping the older part until the window is statistically homogeneous
            cut = self._significant_cut()
            if cut is None:
                return drifted
            self.w = self.w[cut:]
            drifted = True

    def _significant_cut(self) -> int | None:
        a = np.asarray(self.w)
        n = len(a)
        if n < 2 * self.stride:
            return None
        c = np.cumsum(a)
        for cut in range(self.stride, n - self.stride + 1, self.stride):
            n0, n1 = cut, n - cut
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps = np.sqrt(np.log(4.0 * n / self.delta) / (2.0 * m))
            if abs(c[cut - 1] / n0 - (c[-1] - c[cut - 1]) / n1) > eps:
                return cut
        return None


def _poison_stats(keep: np.ndarray, truth_poison) -> dict:
    out = {}
    if truth_poison is not None:
        q = ~keep
        tp = int((q & truth_poison).sum()); fp = int((q & ~truth_poison).sum()); fn = int((~q & truth_poison).sum())
        out.update(poison_precision=tp / max(tp + fp, 1), poison_recall=tp / max(tp + fn, 1),
                   clean_discarded=fp / max(int((~truth_poison).sum()), 1))
    return out


class AdwinNIDS(BaseNIDS):
    """Drift-adaptive with an ADWIN detector on the model's error stream; retrains on buffer + batch when drift is flagged.
    Trusts all labels (poisoning raises the error rate, which is also read as 'drift')."""
    name = "ADWIN drift-adaptive"

    def __init__(self, fs, seed=0, buffer_cap=9000, params: dict | None = None):
        super().__init__(fs, seed, buffer_cap)
        self.params = {**params_for("adwin"), **(params or {})}
        self.adwin = Adwin(self.params["delta"])

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        self.round += 1
        drift = self.adwin.update(self.detector.predict(Xb) != yb)
        if drift:
            self._retrain(Xb, yb)
        return {"round": self.round, "updated": bool(drift), "n_quarantined": 0}


class ReplayNIDS(BaseNIDS):
    """Continual-learning baseline: retrain every round on a replay buffer kept by reservoir sampling or a sliding window."""

    def __init__(self, fs, seed=0, buffer_cap=9000, mode: str = "reservoir"):
        super().__init__(fs, seed, buffer_cap)
        self.mode, self.seen = mode, 0
        self.name = f"Replay ({mode})"

    def bootstrap(self, X0, y0, Xv, yv, batch_size=1500):
        super().bootstrap(X0, y0, Xv, yv, batch_size)
        self.seen = len(y0)

    def _retrain(self, X, y) -> None:
        Xtr = np.vstack([self.Xbuf, X]); ytr = np.r_[self.ybuf, y]
        self.detector = Detector(seed=self.seed + self.round).fit(Xtr, ytr)
        if len(ytr) <= self.buffer_cap:
            self.Xbuf, self.ybuf = Xtr, ytr
        elif self.mode == "window":
            self.Xbuf, self.ybuf = Xtr[-self.buffer_cap:], ytr[-self.buffer_cap:]
        else:                                           # reservoir: every sample seen so far is equally likely to be kept
            keep_old = len(self.ybuf)
            for i in range(len(y)):
                self.seen += 1
                j = self.rng.integers(0, self.seen)
                if keep_old < self.buffer_cap:
                    self.Xbuf = np.vstack([self.Xbuf, X[i:i + 1]]); self.ybuf = np.r_[self.ybuf, y[i]]; keep_old += 1
                elif j < self.buffer_cap:
                    self.Xbuf[j], self.ybuf[j] = X[i], y[i]

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        self.round += 1
        self._retrain(Xb, yb)
        return {"round": self.round, "updated": True, "n_quarantined": 0}


def _fast(seed: int) -> Detector:
    return Detector(seed=seed, n_trees=25, boost_iter=25)


def cl_filter(self, Xb, yb, folds: int = 3) -> np.ndarray:
    """Confident-learning style label filter (compact re-implementation of the confident-joint idea, Northcutt et al. 2021):
    out-of-fold class probabilities on buffer + batch; a batch sample is a label issue when its given label is not among the
    classes the model is confident about (probability >= that class's mean self-confidence) and another class is."""
    from sklearn.model_selection import StratifiedKFold
    Xtr = np.vstack([self.Xbuf, Xb]); ytr = np.r_[self.ybuf, yb]
    Z = to_log(Xtr)
    P = np.zeros((len(ytr), 7))
    cnt = np.bincount(ytr, minlength=7)
    strat = ytr.copy()
    strat[cnt[ytr] < folds] = ytr[cnt[ytr] >= folds][0] if (cnt >= folds).any() else 0
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=self.seed).split(Z, strat):
        m = RandomForestClassifier(40, max_depth=12, min_samples_leaf=2, n_jobs=2, random_state=self.seed).fit(Z[a], ytr[a])
        P[np.ix_(b, m.classes_.astype(int))] = m.predict_proba(Z[b])
    self.extra_fits = getattr(self, "extra_fits", 0) + folds
    thr = np.array([P[ytr == j, j].mean() if (ytr == j).any() else 1.0 for j in range(7)])
    Pb, y_ = P[len(self.ybuf):], yb
    conf = Pb >= thr[None, :]
    best = np.where(conf, Pb, -1).argmax(1)
    return ~(conf.any(1) & (best != y_))


def roni_filter(self, Xb, yb, keep: np.ndarray | None = None, chunk: int = 150, tol: float = 0.004) -> np.ndarray:
    """Reject-On-Negative-Impact (Barreno et al. 2010) at chunk level: a chunk is rejected if adding it to the buffer lowers
    macro-F1 on a trusted validation sample by more than ``tol`` (scored with a small, fast detector)."""
    keep = np.ones(len(yb), dtype=bool) if keep is None else keep.copy()
    sub = self.rng.choice(len(self.ybuf), min(3000, len(self.ybuf)), replace=False)
    Xs, ys = self.Xbuf[sub], self.ybuf[sub]
    vi = self.rng.choice(len(self.yv), min(800, len(self.yv)), replace=False)
    base = macro_f1(self.yv[vi], _fast(self.seed).fit(Xs, ys).predict(self.Xv[vi]))
    order = self.rng.permutation(len(yb))
    for a in range(0, len(order), chunk):
        idx = order[a:a + chunk]
        idx = idx[keep[idx]]
        if len(idx) < 20:
            continue
        f1 = macro_f1(self.yv[vi], _fast(self.seed).fit(np.vstack([Xs, Xb[idx]]), np.r_[ys, yb[idx]]).predict(self.Xv[vi]))
        self.extra_fits = getattr(self, "extra_fits", 0) + 1
        if base - f1 > tol:
            keep[idx] = False
    return keep


def spectral_filter(self, Xb, yb, q: float = 0.975) -> np.ndarray:
    """Spectral-signature style filter (Tran et al. 2018) in feature space: per given label, project centred samples on the top
    singular vector of (reference + batch) and drop batch samples whose squared projection exceeds the q-quantile of the
    reference samples of that label."""
    Zr, Zb = self.fs.z(self.Xbuf), self.fs.z(Xb)
    keep = np.ones(len(yb), dtype=bool)
    for c in np.unique(yb):
        ib, ir = np.flatnonzero(yb == c), np.flatnonzero(self.ybuf == c)
        if len(ib) < 15 or len(ir) < 30:
            continue
        A = np.vstack([Zr[ir], Zb[ib]])
        mu = A.mean(0)
        v = np.linalg.svd(A - mu, full_matrices=False)[2][0]
        sr, sb = ((Zr[ir] - mu) @ v) ** 2, ((Zb[ib] - mu) @ v) ** 2
        keep[ib[sb > np.quantile(sr, q)]] = False
    return keep


class _FilterNIDS(BaseNIDS):
    """Always retrains after filtering the batch; subclasses define ``_filter``."""
    params: dict

    def _filter(self, Xb, yb) -> np.ndarray:
        raise NotImplementedError

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        self.round += 1
        keep = self._filter(Xb, yb)
        if keep.sum() >= 30:
            self._retrain(Xb[keep], yb[keep])
        return {"round": self.round, "updated": bool(keep.sum() >= 30), "n_quarantined": int((~keep).sum()),
                "extra_fits": getattr(self, "extra_fits", 0), **_poison_stats(keep, truth_poison)}


class ConfidentLearningNIDS(_FilterNIDS):
    name = "Confident-learning filter"

    def __init__(self, fs, seed=0, buffer_cap=9000, params=None):
        super().__init__(fs, seed, buffer_cap)
        self.params = {**params_for("cleanlab"), **(params or {})}

    def _filter(self, Xb, yb):
        return cl_filter(self, Xb, yb, self.params["folds"])


class RoniNIDS(_FilterNIDS):
    name = "RONI filter"

    def __init__(self, fs, seed=0, buffer_cap=9000, params=None):
        super().__init__(fs, seed, buffer_cap)
        self.params = {**params_for("roni"), **(params or {})}

    def _filter(self, Xb, yb):
        return roni_filter(self, Xb, yb, None, self.params["chunk"], self.params["tol"])


class SpectralNIDS(_FilterNIDS):
    name = "Spectral-signature filter"

    def __init__(self, fs, seed=0, buffer_cap=9000, params=None):
        super().__init__(fs, seed, buffer_cap)
        self.params = {**params_for("spectral"), **(params or {})}

    def _filter(self, Xb, yb):
        return spectral_filter(self, Xb, yb, self.params["q"])


class CombinedNIDS(BaseNIDS):
    """The strongest 'detector + filters' baseline: ADWIN decides WHEN to adapt; the batch is then cleaned with
    confident learning and RONI before the single retrain."""
    name = "ADWIN + confident learning + RONI"

    def __init__(self, fs, seed=0, buffer_cap=9000, params=None):
        super().__init__(fs, seed, buffer_cap)
        self.params = {**params_for("combined"), **(params or {})}
        self.adwin = Adwin(self.params["delta"])

    def process_batch(self, Xb, yb, truth_poison=None) -> dict:
        self.round += 1
        drift = self.adwin.update(self.detector.predict(Xb) != yb)
        keep = np.ones(len(yb), dtype=bool)
        if drift:
            keep = cl_filter(self, Xb, yb, self.params["folds"])
            keep = roni_filter(self, Xb, yb, keep, self.params["chunk"], self.params["tol"])
            if keep.sum() >= 30:
                self._retrain(Xb[keep], yb[keep])
        return {"round": self.round, "updated": bool(drift and keep.sum() >= 30), "n_quarantined": int((~keep).sum()),
                "extra_fits": getattr(self, "extra_fits", 0), **_poison_stats(keep, truth_poison)}
