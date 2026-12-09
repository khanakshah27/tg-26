"""Detector, backdoor and disambiguation metrics.

* detector: per-class precision / recall / F1, macro-F1, balanced accuracy, macro PR-AUC, FPR at 95 % TPR
  (attack vs benign), Matthews correlation, expected calibration error (ECE).
* backdoor: absolute ASR, ASR of a *clean-trigger control* (same trigger stamped on a model trained only on the clean
  initial data), the relative ASR (absolute - control), and the trigger-induced misclassification rate on held-out clean flows.
* disambiguation: ground truth per round in {STABLE, BENIGN_DRIFT, POISONING_SUSPECTED, MIXED}, confusion matrix,
  per-class P/R/F1, drift-detection delay, time to quarantine, time to recover.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, matthews_corrcoef, precision_recall_fscore_support,
                             roc_curve)

from ..config import BENIGN, CLASSES, N_CLASSES
from ..data.poisoning import stamp_trigger

VERDICT_CLASSES = ["STABLE", "BENIGN_DRIFT", "POISONING_SUSPECTED", "MIXED"]


def ece(P: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(tot)


def fpr_at_tpr(y: np.ndarray, P: np.ndarray, tpr_target: float = 0.95) -> float | None:
    yb = (y != BENIGN).astype(int)
    if yb.min() == yb.max():
        return None
    fpr, tpr, _ = roc_curve(yb, 1.0 - P[:, BENIGN])
    return float(fpr[min(np.searchsorted(tpr, tpr_target), len(fpr) - 1)])


def detector_metrics(y: np.ndarray, P: np.ndarray) -> dict:
    """Everything the audit asked for, from true labels and class probabilities."""
    pred = P.argmax(1)
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=list(range(N_CLASSES)), zero_division=0)
    present = [c for c in range(N_CLASSES) if sup[c] > 0]
    ap = [average_precision_score((y == c).astype(int), P[:, c]) for c in present if 0 < sup[c] < len(y)]
    return {
        "macro_f1": float(np.mean(f[present])) if present else 0.0, "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)), "pr_auc": float(np.mean(ap)) if ap else None,
        "fpr_at_95tpr": fpr_at_tpr(y, P), "ece": ece(P, y),
        "per_class": {CLASSES[c]: {"precision": float(p[c]), "recall": float(r[c]), "f1": float(f[c]), "support": int(sup[c])} for c in range(N_CLASSES)},
    }


# ----------------------------------------------------------------------------- backdoor
def asr(pred_plain: np.ndarray, pred_trig: np.ndarray, target: int = BENIGN) -> float:
    """Share of attacks the model would catch that evade (-> target) once the trigger is stamped."""
    caught = pred_plain != target
    return float((pred_trig[caught] == target).mean()) if caught.any() else 0.0


def backdoor_metrics(system, control, Xa: np.ndarray, Xt: np.ndarray, trigger: dict | None = None, stamper=None) -> dict:
    """``control`` is the clean-trained reference model (predict(X)). ``stamper`` (X -> X') overrides the fixed trigger,
    e.g. for varying or drift-mimicking triggers."""
    stamp = stamper or (lambda X: stamp_trigger(X, trigger))
    Xs = stamp(Xa)
    a = asr(system.predict(Xa), system.predict(Xs))
    c = asr(control.predict(Xa), control.predict(Xs))
    base = system.predict(Xt)
    Xts = stamp(Xt)
    induced = float((system.predict(Xts) != base).mean())
    induced_c = float((control.predict(Xts) != control.predict(Xt)).mean())
    return {"asr": a, "asr_control": c, "asr_relative": a - c, "trigger_misclass": induced, "trigger_misclass_control": induced_c,
            "trigger_misclass_relative": induced - induced_c}


# ----------------------------------------------------------------------------- disambiguation
def truth_label(drift_now: bool, poison_now: bool) -> str:
    return "MIXED" if drift_now and poison_now else "POISONING_SUSPECTED" if poison_now else "BENIGN_DRIFT" if drift_now else "STABLE"


def drift_flags(schedule: list[float], eps: float = 0.05) -> list[bool]:
    """Drift is present in round t when the traffic regime moved since the previous round (round 1 is compared with 0)."""
    prev, out = 0.0, []
    for s in schedule:
        out.append(abs(s - prev) >= eps)
        prev = s
    return out


def ground_truth(schedule: list[float], poisoned: list[bool], eps: float = 0.05, flags: list[bool] | None = None) -> list[str]:
    flags = flags if flags is not None else drift_flags(schedule, eps)
    return [truth_label(bool(f), bool(p)) for f, p in zip(flags, poisoned)]


def confusion(truth: list[str], pred: list[str]) -> dict:
    idx = {c: i for i, c in enumerate(VERDICT_CLASSES)}
    M = np.zeros((4, 4), dtype=int)
    for t, p in zip(truth, pred):
        M[idx[t], idx[p]] += 1
    return {"classes": VERDICT_CLASSES, "matrix": M.tolist()}


def confusion_scores(M: np.ndarray | list) -> dict:
    M = np.asarray(M)
    per = {}
    for i, c in enumerate(VERDICT_CLASSES):
        tp, fp, fn = M[i, i], M[:, i].sum() - M[i, i], M[i, :].sum() - M[i, i]
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        per[c] = {"precision": float(pr), "recall": float(rc), "f1": float(2 * pr * rc / max(pr + rc, 1e-9)), "support": int(M[i].sum())}
    present = [c for c in VERDICT_CLASSES if per[c]["support"] > 0]
    return {"per_class": per, "macro_f1": float(np.mean([per[c]["f1"] for c in present])) if present else 0.0,
            "accuracy": float(np.trace(M) / max(M.sum(), 1))}


def baseline_verdicts(rows: list[dict]) -> dict[str, list[str]]:
    """Sanity baselines computed from the Judge's own recorded signals: shift-only and label-noise-only."""
    shift = ["BENIGN_DRIFT" if r["shift_strength"] >= 0.25 else "STABLE" for r in rows]
    noise = ["POISONING_SUSPECTED" if max(r["ev_label_flip"], r["ev_conflict"]) > 0.2 else "STABLE" for r in rows]
    return {"shift_only": shift, "label_noise_only": noise}


def first_round(rows: list[dict], start: int, pred) -> int | None:
    for i in range(start, len(rows)):
        if pred(rows[i]):
            return i - start
    return None


def delays(rows: list[dict], schedule: list[float], attack_start: int | None, oracle_f1: list[float] | None, tol: float = 0.01,
           flags: list[bool] | None = None) -> dict:
    """Detection delay (rounds, 0 = same round), time to quarantine and time to recover; ``None`` = never within the run."""
    out: dict = {}
    flags = flags if flags is not None else drift_flags(schedule)
    onset = next((i for i, f in enumerate(flags) if f), None)
    out["drift_detection_delay"] = None if onset is None else first_round(rows, onset, lambda r: r["verdict"] in ("BENIGN_DRIFT", "MIXED"))
    if attack_start is not None:
        out["poison_detection_delay"] = first_round(rows, attack_start, lambda r: r["verdict"] in ("POISONING_SUSPECTED", "MIXED"))
        out["time_to_quarantine"] = first_round(rows, attack_start, lambda r: r.get("poison_recall", 0.0) >= 0.5)
        if oracle_f1 is not None:
            out["time_to_recover"] = first_round(rows, attack_start, lambda r: r["macro_f1"] >= oracle_f1[r["round"] - 1] - tol)
    return out
