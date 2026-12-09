"""Detector explanations: per-alert feature attribution + global importance.

Uses SHAP's TreeExplainer when ``shap`` is installed (random-forest member only; the soft
vote is explained through the RF probabilities) and otherwise a built-in occlusion
attribution that works on the full ensemble with no extra dependency.

Occlusion: replace one feature at a time by its reference (benign median) value and measure
the drop in the predicted-class probability.  Positive = the feature pushed towards the
predicted class.
"""
from __future__ import annotations

import numpy as np

from ..config import CLASSES, FEATURE_PLAIN, FEATURES
from ..models.detector import Detector
from .schema import Explanation, Factor


def shap_available() -> bool:
    try:
        import shap  # noqa: F401
        return True
    except ImportError:
        return False


class FeatureAttributor:
    def __init__(self, detector: Detector, X_ref: np.ndarray, y_ref: np.ndarray | None = None, seed: int = 0) -> None:
        self.det = detector
        self.baseline = np.median(X_ref[(y_ref == 0)] if y_ref is not None and (y_ref == 0).any() else X_ref, axis=0)
        self.rng = np.random.default_rng(seed)
        self.method = "occlusion"

    # -- raw attribution --------------------------------------------------
    def attribute(self, X: np.ndarray, target: np.ndarray | None = None, method: str = "auto") -> np.ndarray:
        """(n, n_features) signed attribution towards ``target`` class (default: predicted)."""
        X = np.atleast_2d(X)
        if target is None:
            target = self.det.predict(X)
        if method in ("auto", "shap") and shap_available():
            try:
                self.method = "shap-tree"
                return self._shap(X, target)
            except Exception:  # noqa: BLE001 - fall back silently to the dependency-free method
                pass
        self.method = "occlusion"
        return self._occlusion(X, target)

    def _occlusion(self, X: np.ndarray, target: np.ndarray) -> np.ndarray:
        n, d = X.shape
        idx = np.arange(n)
        base = self.det.predict_proba(X)[idx, target]
        out = np.zeros((n, d))
        for j in range(d):
            Xo = X.copy()
            Xo[:, j] = self.baseline[j]
            out[:, j] = base - self.det.predict_proba(Xo)[idx, target]
        return out

    def _shap(self, X: np.ndarray, target: np.ndarray) -> np.ndarray:
        import shap
        from ..features import to_log
        ex = shap.TreeExplainer(self.det.rf)
        sv = ex.shap_values(to_log(X))
        if isinstance(sv, list):                     # older shap: list per class
            sv = np.stack(sv, axis=-1)
        sv = np.asarray(sv)                          # (n, d, classes)
        classes = list(self.det.rf.classes_.astype(int))
        return np.stack([sv[i, :, classes.index(int(t))] if int(t) in classes else np.zeros(sv.shape[1])
                         for i, t in enumerate(target)])

    # -- explanations ----------------------------------------------------
    def explain(self, x: np.ndarray, top_k: int = 5) -> Explanation:
        x = np.asarray(x, dtype=float)[None, :]
        p = self.det.predict_proba(x)[0]
        pred = int(p.argmax())
        a = self.attribute(x, np.array([pred]))[0]
        order = np.argsort(-np.abs(a))[:top_k]
        factors = [Factor(FEATURE_PLAIN[FEATURES[j]], float(a[j]), "supports" if a[j] > 0 else "opposes",
                          f"{FEATURES[j]} = {x[0, j]:.4g}") for j in order if abs(a[j]) > 1e-4]
        names = ", ".join(f.name.lower() for f in factors[:3]) or "no single property"
        f = deletion_faithfulness(self.det, x, np.array([pred]), a[None, :], self.baseline, k=min(3, top_k))
        return Explanation(
            phase="detector", decision=CLASSES[pred],
            summary=f"Classified as {CLASSES[pred]} ({p[pred]:.0%}). Most influential: {names}.",
            top_factors=factors, faithfulness=float(f["drop"]),
            method=f"{self.method} attribution on the class probability (baseline = typical normal flow)",
            extra={"confidence": float(p[pred]), "sparsity": sparsity(a)})

    def global_importance(self, X: np.ndarray, max_n: int = 300) -> list[dict]:
        X = X[: max_n]
        a = np.abs(self.attribute(X)).mean(axis=0)
        tot = a.sum() or 1.0
        rows = [{"feature": f, "label": FEATURE_PLAIN[f], "importance": float(v / tot)} for f, v in zip(FEATURES, a)]
        return sorted(rows, key=lambda r: -r["importance"])


# ---------------------------------------------------------------------------
# XAI quality metrics
# ---------------------------------------------------------------------------
def _top_k_mask(a: np.ndarray, k: int) -> np.ndarray:
    m = np.zeros_like(a, dtype=bool)
    idx = np.argsort(-np.abs(a), axis=1)[:, :k]
    np.put_along_axis(m, idx, True, axis=1)
    return m


def deletion_faithfulness(det: Detector, X: np.ndarray, target: np.ndarray, attr: np.ndarray,
                          baseline: np.ndarray, k: int = 3, rng: np.random.Generator | None = None) -> dict:
    """Deletion test: replace the top-k attributed features by the baseline and measure the
    drop in predicted-class probability; compare with deleting k random features.
    Faithful attributions give ``drop`` clearly above ``random_drop``."""
    rng = rng or np.random.default_rng(0)
    n, d = X.shape
    idx = np.arange(n)
    p0 = det.predict_proba(X)[idx, target]
    mask = _top_k_mask(attr, k)
    Xd = np.where(mask, baseline[None, :], X)
    drop = float((p0 - det.predict_proba(Xd)[idx, target]).mean())
    rnd = np.zeros_like(mask)
    for i in range(n):
        rnd[i, rng.choice(d, k, replace=False)] = True
    rdrop = float((p0 - det.predict_proba(np.where(rnd, baseline[None, :], X))[idx, target]).mean())
    return {"drop": drop, "random_drop": rdrop, "k": k, "faithful": drop > rdrop}


def insertion_faithfulness(det: Detector, X: np.ndarray, target: np.ndarray, attr: np.ndarray,
                           baseline: np.ndarray, k: int = 3) -> float:
    """Insertion test: start from the baseline and re-insert the top-k features; the
    predicted-class probability should rise (returned: mean gain)."""
    n = len(X)
    idx = np.arange(n)
    B = np.tile(baseline, (n, 1))
    p_base = det.predict_proba(B)[idx, target]
    mask = _top_k_mask(attr, k)
    return float((det.predict_proba(np.where(mask, X, B))[idx, target] - p_base).mean())


def sparsity(a: np.ndarray, frac: float = 0.8) -> float:
    """Share of features needed to cover ``frac`` of total |attribution| (lower = sparser)."""
    v = np.sort(np.abs(a))[::-1]
    tot = v.sum()
    if tot <= 0:
        return 1.0
    return float((np.searchsorted(np.cumsum(v) / tot, frac) + 1) / len(v))


def stability(att: FeatureAttributor, X: np.ndarray, X_train: np.ndarray, y_train: np.ndarray,
              n_models: int = 3, seed: int = 0) -> float:
    """Mean Spearman rank correlation of per-sample attributions across detectors retrained on
    bootstrap resamples (different seeds)."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    target = att.det.predict(X)
    ref = att.attribute(X, target, method="occlusion")
    cors = []
    for m in range(n_models):
        b = rng.choice(len(y_train), len(y_train), replace=True)
        det = Detector(seed=seed + m + 1).fit(X_train[b], y_train[b])
        alt = FeatureAttributor(det, X_train, y_train).attribute(X, target, method="occlusion")
        for i in range(len(X)):
            if np.std(ref[i]) > 0 and np.std(alt[i]) > 0:
                cors.append(spearmanr(ref[i], alt[i])[0])
    return float(np.nanmean(cors)) if cors else float("nan")


def xai_quality(att: FeatureAttributor, X: np.ndarray, X_train: np.ndarray, y_train: np.ndarray,
                k: int = 3, n_boot_models: int = 2, seed: int = 0) -> dict:
    """Faithfulness (deletion/insertion), stability and sparsity in one call."""
    target = att.det.predict(X)
    a = att.attribute(X, target)
    d = deletion_faithfulness(att.det, X, target, a, att.baseline, k, np.random.default_rng(seed))
    return {"method": att.method, "n": int(len(X)), "k": k, "deletion_drop": d["drop"], "random_drop": d["random_drop"],
            "faithful": d["faithful"], "insertion_gain": insertion_faithfulness(att.det, X, target, a, att.baseline, k),
            "sparsity": float(np.mean([sparsity(r) for r in a])),
            "stability": stability(att, X[: min(len(X), 40)], X_train, y_train, n_boot_models, seed)}
