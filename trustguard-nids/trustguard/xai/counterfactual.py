"""Counterfactual explanations for alerts: the smallest plausible feature change that flips the predicted class.

Plausibility: candidate values come from percentiles of the *reference* data of the desired class, so a feature is never set
outside the range seen in real flows of that class. Search: single features first, then pairs and triples among the most
influential features; the winner has the fewest changed features, then the smallest normalised distance.
Quality metrics: validity (the class really flips), sparsity (number of features changed) and proximity (mean normalised change).
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np

from ..config import BENIGN, CLASSES, FEATURE_PLAIN, FEATURES
from ..features import to_log
from ..models.detector import Detector
from .schema import Explanation, Factor

PCTS = (5, 25, 50, 75, 95)


class CounterfactualSearch:
    def __init__(self, det: Detector, X_ref: np.ndarray, y_ref: np.ndarray, max_features: int = 3, top_features: int = 6) -> None:
        self.det, self.X, self.y = det, X_ref, y_ref
        self.max_features, self.top = max_features, top_features
        self.scale = np.maximum(to_log(X_ref).std(0), 1e-6)            # normalise changes in log space

    def _candidates(self, target: int, j: int) -> np.ndarray:
        pool = self.X[self.y == target][:, j] if (self.y == target).any() else self.X[:, j]
        return np.unique(np.percentile(pool, PCTS))

    def search(self, x: np.ndarray, target: int | None = None, order: np.ndarray | None = None) -> dict | None:
        """Counterfactual towards ``target`` (default: benign for an attack, the commonest attack class otherwise).
        ``order`` ranks features by influence (e.g. |attribution|); default: all features."""
        x = np.asarray(x, float)
        pred = int(self.det.predict(x[None, :])[0])
        if target is None:
            target = BENIGN if pred != BENIGN else 1
        if target == pred:
            return None
        feats = list(order[: self.top]) if order is not None else list(range(len(FEATURES)))[: self.top]
        for k in range(1, self.max_features + 1):
            best = None
            for combo in combinations(feats, k):
                grids = [self._candidates(target, j) for j in combo]
                cand = np.array([[v for v in vals] for vals in product(*grids)])
                X2 = np.tile(x, (len(cand), 1))
                for col, j in enumerate(combo):
                    X2[:, j] = cand[:, col]
                ok = np.flatnonzero(self.det.predict(X2) == target)
                if len(ok):
                    d = np.abs(to_log(X2[ok]) - to_log(x)[None, :]) / self.scale
                    dist = d.sum(1)
                    i = int(np.argmin(dist))
                    if best is None or dist[i] < best["distance"]:
                        best = {"features": list(combo), "values": X2[ok][i][list(combo)].tolist(), "distance": float(dist[i]), "x_cf": X2[ok][i]}
            if best is not None:
                best.update(target=target, original=pred, n_changed=k, proximity=best["distance"] / k)
                return best
        return None

    def explain(self, x: np.ndarray, order: np.ndarray | None = None, target: int | None = None) -> Explanation:
        cf = self.search(x, target, order)
        pred = int(self.det.predict(np.asarray(x, float)[None, :])[0])
        if cf is None:
            return Explanation("detector", "no counterfactual", "No small plausible change to this flow would change the detector's answer.",
                               method="percentile-grid counterfactual search over the most influential features")
        factors = [Factor(FEATURE_PLAIN[FEATURES[j]], float(np.log1p(v) - np.log1p(x[j])), "supports",
                          f"{FEATURES[j]}: {x[j]:.4g} → {v:.4g}") for j, v in zip(cf["features"], cf["values"])]
        parts = ", ".join(f"{FEATURE_PLAIN[FEATURES[j]].lower()} were {v:.4g} instead of {x[j]:.4g}" for j, v in zip(cf["features"], cf["values"]))
        return Explanation("detector", "counterfactual", f"Smallest plausible change found: {cf['n_changed']} propert{'y' if cf['n_changed'] == 1 else 'ies'}.",
                           top_factors=factors, counterfactual=f"If the {parts}, the flow would be classified as {CLASSES[cf['target']]} instead of {CLASSES[pred]}.",
                           method="percentile-grid counterfactual search (values limited to the 5-95th percentile of the target class)",
                           extra={"validity": True, "sparsity": cf["n_changed"], "proximity": cf["proximity"]})


def counterfactual_quality(cfs: "CounterfactualSearch", X: np.ndarray, orders: np.ndarray | None = None) -> dict:
    """Validity / sparsity / proximity over a set of flows (validity re-checked with the detector, not trusted from the search)."""
    ok, spars, prox = 0, [], []
    for i, x in enumerate(X):
        r = cfs.search(x, order=None if orders is None else orders[i])
        if r is not None and int(cfs.det.predict(r["x_cf"][None, :])[0]) == r["target"]:
            ok += 1
            spars.append(r["n_changed"]); prox.append(r["proximity"])
    n = len(X)
    return {"n": n, "validity": ok / max(n, 1), "mean_features_changed": float(np.mean(spars)) if spars else None,
            "mean_proximity": float(np.mean(prox)) if prox else None}

