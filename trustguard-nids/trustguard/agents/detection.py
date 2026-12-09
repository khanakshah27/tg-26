"""Detection Agent: classifies flows and turns detections into explained alerts."""
from __future__ import annotations

import numpy as np

from ..config import BENIGN, CLASS_PLAIN, CLASSES, FEATURES
from ..intel.explain import Explainer
from ..intel.vocab import INDICATOR_KEYS, INDICATORS
from ..models.detector import Detector
from .behaviour import BehaviourExtractor


class DetectionAgent:
    name = "Detector"

    def __init__(self, behaviour: BehaviourExtractor, explainer: Explainer) -> None:
        self.behaviour = behaviour
        self.explainer = explainer

    def detect(self, detector: Detector, X: np.ndarray) -> list[dict]:
        P = detector.predict_proba_cal(X)       # calibrated confidences (same arg-max as the raw probabilities)
        pred = P.argmax(1)
        ind = self.behaviour.indicators(X)
        out = []
        for i in range(len(X)):
            keys = [k for k, on in zip(INDICATOR_KEYS, ind[i]) if on]
            out.append({
                "index": i, "pred": int(pred[i]), "family": CLASSES[pred[i]], "is_attack": bool(pred[i] != BENIGN),
                "confidence": float(P[i, pred[i]]), "probs": {c: round(float(p), 3) for c, p in zip(CLASSES, P[i])},
                "indicators": keys, "indicator_labels": [INDICATORS[k][1] for k in keys],
                "features": {f: float(v) for f, v in zip(FEATURES, X[i])},
            })
        return out

    def alert(self, detection: dict) -> dict:
        fam = detection["family"]
        ex = self.explainer.explain(fam, detection["confidence"], [k for k in detection["indicators"]])
        return {**{k: detection[k] for k in ("index", "family", "confidence", "indicator_labels", "features", "probs")},
                "plain": CLASS_PLAIN[fam], "explanation": ex}
