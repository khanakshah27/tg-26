"""Cross-dataset generalisation on the 13-feature universal schema: train on dataset A, test on dataset B (and the reverse).

Two settings: ``static`` (no adaptation) and ``few-shot`` (retrain on A plus a small labelled sample of B's TRAIN pools, then test on B's
held-out TEST pools). The class mix of the two datasets differs, so per-class metrics are reported and absent classes are skipped.
Real numbers must be produced by you on prepared data; the module itself is tested on fabricated streams."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from ..config import CLASSES, RESULTS_DIR
from ..models.detector import Detector
from . import metrics as M


def _pool(phases) -> tuple[np.ndarray, np.ndarray]:
    return np.vstack([p[0] for p in phases]), np.concatenate([p[1] for p in phases])


def transfer(stream_a, stream_b, few_shot: int = 1500, seed: int = 0, max_train: int = 40000) -> dict:
    rng = np.random.default_rng(seed)
    Xa, ya = _pool(stream_a.phases)
    if len(ya) > max_train:
        i = rng.choice(len(ya), max_train, replace=False); Xa, ya = Xa[i], ya[i]
    Xt, yt = _pool(stream_b.test_phases)
    Xb, yb = _pool(stream_b.phases)
    out = {"train": stream_a.name, "test": stream_b.name, "n_train": int(len(ya)), "n_test": int(len(yt)),
           "classes_in_train": sorted({CLASSES[c] for c in set(ya)}), "classes_in_test": sorted({CLASSES[c] for c in set(yt)})}
    static = Detector(seed=seed).fit(Xa, ya)
    out["static"] = M.detector_metrics(yt, static.predict_proba(Xt))
    k = rng.choice(len(yb), min(few_shot, len(yb)), replace=False)
    fs = Detector(seed=seed).fit(np.vstack([Xa, Xb[k]]), np.r_[ya, yb[k]])
    out["few_shot"] = {**M.detector_metrics(yt, fs.predict_proba(Xt)), "n_target_samples": int(len(k))}
    ref = Detector(seed=seed).fit(*_pool(stream_b.phases))                     # upper reference: trained on the target's own train pools
    out["in_domain_reference"] = M.detector_metrics(yt, ref.predict_proba(Xt))
    return out


def run_cross_dataset(name_a: str = "cic-ids2017", name_b: str = "unsw-nb15", out_path=None, streams=None) -> dict:
    from .experiments import make_stream
    a, b = streams or (make_stream(name_a), make_stream(name_b))
    res = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "feature_set": "universal-13",
           "directions": {f"{a.name} → {b.name}": transfer(a, b), f"{b.name} → {a.name}": transfer(b, a)},
           "note": "Label sets and capture conditions differ between the datasets; the gap to the in-domain reference is the cost of dataset shift."}
    out_path = out_path or RESULTS_DIR / "cross_dataset.json"
    out_path.parent.mkdir(exist_ok=True, parents=True)
    out_path.write_text(json.dumps(res, indent=1))
    return res
