"""Ensemble flow classifier (Random Forest + Histogram Gradient Boosting)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score

from ..config import BENIGN, CLASSES, N_CLASSES
from ..features import to_log


class Detector:
    """Soft-voting ensemble working on log-transformed raw flow features."""

    def __init__(self, seed: int = 0, n_trees: int = 60, boost_iter: int = 60) -> None:
        self.seed = seed
        self.rf = RandomForestClassifier(n_estimators=n_trees, max_depth=14, min_samples_leaf=2,
                                         n_jobs=2, random_state=seed)
        self.hgb = HistGradientBoostingClassifier(max_iter=boost_iter, learning_rate=0.12, max_depth=6,
                                                  random_state=seed)
        self.fitted = False

    # ------------------------------------------------------------------
    def fit(self, X_raw: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "Detector":
        Z = to_log(X_raw)
        self.rf.fit(Z, y, sample_weight=sample_weight)
        self.hgb.fit(Z, y, sample_weight=sample_weight)
        self.fitted = True
        return self

    def _align(self, est, P: np.ndarray) -> np.ndarray:
        out = np.zeros((P.shape[0], N_CLASSES))
        out[:, est.classes_.astype(int)] = P
        return out

    def predict_proba(self, X_raw: np.ndarray) -> np.ndarray:
        Z = to_log(X_raw)
        p1 = self._align(self.rf, self.rf.predict_proba(Z))
        p2 = self._align(self.hgb, self.hgb.predict_proba(Z))
        return 0.5 * (p1 + p2)

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        return self.predict_proba(X_raw).argmax(axis=1)


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=list(range(N_CLASSES)), average="macro", zero_division=0))


def attack_metrics(y_true, y_pred) -> dict:
    """Binary view: attack (any non-benign) vs benign."""
    yt = np.asarray(y_true) != BENIGN
    yp = np.asarray(y_pred) != BENIGN
    tp = int((yt & yp).sum()); fp = int((~yt & yp).sum())
    fn = int((yt & ~yp).sum()); tn = int((~yt & ~yp).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(attack_precision=prec, attack_recall=rec, attack_f1=f1,
                fpr=fp / max(fp + tn, 1), miss_rate=fn / max(tp + fn, 1))
