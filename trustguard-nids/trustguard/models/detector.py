"""Ensemble flow classifier: Random Forest + Histogram Gradient Boosting (+ optional small MLP), soft vote.

Hyper-parameters come from ``trustguard/detector_params.json`` when present (written by scripts/tune_detector.py, which
searches on DEV data only with time-aware folds) and fall back to ``DEFAULTS``.  Options:

* ``balance``: "none" | "sqrt" | "balanced" class re-weighting (sample weights) for imbalanced traffic;
* ``use_mlp``: add a small MLP member (kept only if it helps on the dev split);
* temperature scaling (``fit_temperature``) for calibrated confidences; the raw ``predict_proba`` is unchanged so the
  Judge's thresholds keep their meaning, and ``predict_proba_cal`` is what users see.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier

from ..config import BENIGN, CLASSES, N_CLASSES
from ..features import to_log

PARAMS_PATH = Path(__file__).resolve().parent.parent / "detector_params.json"
DEFAULTS = {"n_trees": 60, "max_depth": 14, "boost_iter": 60, "lr": 0.12, "hgb_depth": 6, "balance": "none", "use_mlp": False}


def detector_params() -> dict:
    p = dict(DEFAULTS)
    if PARAMS_PATH.exists():
        p.update(json.loads(PARAMS_PATH.read_text()))
    return p


def class_weights(y: np.ndarray, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    cnt = np.bincount(y, minlength=N_CLASSES).astype(float)
    w = np.where(cnt > 0, len(y) / (N_CLASSES * np.maximum(cnt, 1)), 0.0)
    if mode == "sqrt":
        w = np.sqrt(w)
    elif mode != "balanced":
        raise ValueError(f"unknown balance mode {mode!r}")
    return w[y]


class Detector:
    """Soft-voting ensemble working on log-transformed raw flow features."""

    def __init__(self, seed: int = 0, n_trees: int | None = None, boost_iter: int | None = None, balance: str | None = None,
                 use_mlp: bool | None = None, **overrides) -> None:
        p = {**detector_params(), **overrides}
        self.seed = seed
        self.balance = p["balance"] if balance is None else balance
        self.use_mlp = p["use_mlp"] if use_mlp is None else use_mlp
        self.rf = RandomForestClassifier(n_estimators=n_trees or p["n_trees"], max_depth=p["max_depth"], min_samples_leaf=2,
                                         n_jobs=2, random_state=seed)
        self.hgb = HistGradientBoostingClassifier(max_iter=boost_iter or p["boost_iter"], learning_rate=p["lr"], max_depth=p["hgb_depth"],
                                                  random_state=seed)
        self.mlp = MLPClassifier((64, 32), max_iter=120, early_stopping=True, random_state=seed) if self.use_mlp else None
        self.mu_ = self.sd_ = None
        self.T_ = 1.0
        self.fitted = False

    # ------------------------------------------------------------------
    def fit(self, X_raw: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "Detector":
        Z = to_log(X_raw)
        cw = class_weights(y, self.balance)
        if cw is not None:
            sample_weight = cw if sample_weight is None else sample_weight * cw
        self.rf.fit(Z, y, sample_weight=sample_weight)
        self.hgb.fit(Z, y, sample_weight=sample_weight)
        if self.mlp is not None:
            self.mu_, self.sd_ = Z.mean(0), Z.std(0) + 1e-6
            self.mlp.fit((Z - self.mu_) / self.sd_, y)          # sklearn's MLP has no sample weights; class balance not applied here
        self.fitted = True
        return self

    def _align(self, est, P: np.ndarray) -> np.ndarray:
        out = np.zeros((P.shape[0], N_CLASSES))
        out[:, est.classes_.astype(int)] = P
        return out

    def predict_proba(self, X_raw: np.ndarray) -> np.ndarray:
        """Raw ensemble probabilities (used by the Judge and the gate)."""
        Z = to_log(X_raw)
        ps = [self._align(self.rf, self.rf.predict_proba(Z)), self._align(self.hgb, self.hgb.predict_proba(Z))]
        if self.mlp is not None:
            ps.append(self._align(self.mlp, self.mlp.predict_proba((Z - self.mu_) / self.sd_)))
        return np.mean(ps, axis=0)

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        return self.predict_proba(X_raw).argmax(axis=1)

    # -- calibration -------------------------------------------------------
    def fit_temperature(self, X_raw: np.ndarray, y: np.ndarray) -> float:
        """Temperature scaling on trusted validation data: p_T ∝ p^(1/T); T minimises the negative log-likelihood."""
        P = np.clip(self.predict_proba(X_raw), 1e-9, 1.0)
        best, best_nll = 1.0, np.inf
        for T in np.linspace(0.4, 4.0, 37):
            Q = P ** (1.0 / T)
            Q /= Q.sum(1, keepdims=True)
            nll = -np.log(np.clip(Q[np.arange(len(y)), y], 1e-9, 1)).mean()
            if nll < best_nll:
                best, best_nll = float(T), nll
        self.T_ = best
        return best

    def predict_proba_cal(self, X_raw: np.ndarray) -> np.ndarray:
        """Calibrated probabilities (same arg-max as ``predict_proba``)."""
        P = np.clip(self.predict_proba(X_raw), 1e-9, 1.0) ** (1.0 / self.T_)
        return P / P.sum(1, keepdims=True)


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
