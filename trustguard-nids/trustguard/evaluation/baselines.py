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

from ..features import FeatureSpace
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
