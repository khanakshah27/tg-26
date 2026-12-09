"""Detector quality study: imbalance handling, MLP member, calibration, and (on processed real data) universal vs richer features."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ..config import N_CLASSES, RESULTS_DIR
from ..data.synthetic import SyntheticStream
from ..models.detector import Detector
from . import metrics as M


def isotonic_calibrator(P: np.ndarray, y: np.ndarray):
    """One-vs-rest isotonic regression fitted on held-out probabilities, then renormalised."""
    models = [IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(P[:, c], (y == c).astype(float)) for c in range(N_CLASSES)]

    def apply(Q: np.ndarray) -> np.ndarray:
        R = np.column_stack([m.predict(Q[:, c]) for c, m in enumerate(models)]) + 1e-9
        return R / R.sum(1, keepdims=True)
    return apply


def platt_calibrator(P: np.ndarray, y: np.ndarray):
    """One-vs-rest Platt scaling (logistic regression on the logit of each class probability)."""
    lg = lambda A: np.log(np.clip(A, 1e-6, 1 - 1e-6) / (1 - np.clip(A, 1e-6, 1 - 1e-6)))
    models = [LogisticRegression(C=1e3).fit(lg(P[:, [c]]), (y == c).astype(int)) if (y == c).any() and (y != c).any() else None for c in range(N_CLASSES)]

    def apply(Q: np.ndarray) -> np.ndarray:
        R = np.column_stack([m.predict_proba(lg(Q[:, [c]]))[:, 1] if m is not None else Q[:, c] for c, m in enumerate(models)]) + 1e-9
        return R / R.sum(1, keepdims=True)
    return apply


def _agg(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k != "per_class" and rows[0][k] is not None]
    return {k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in keys}


def run_detector_eval(seeds=range(100, 105), n_train=3000, n_test=2500, out_path=None, stream=None) -> dict:
    """Variants are compared on TEST seeds against regimes s in {0, .5, 1}; their settings come from the dev-split search."""
    stream = stream or SyntheticStream()
    variants = {"default (unweighted)": dict(balance="none", use_mlp=False), "sqrt class weights": dict(balance="sqrt", use_mlp=False),
                "balanced class weights": dict(balance="balanced", use_mlp=False), "+ MLP member": dict(balance="none", use_mlp=True)}
    res: dict = {"variants": {}, "calibration": {}}
    cal_rows = {k: [] for k in ("raw", "temperature", "isotonic (held-out)", "Platt (held-out)")}
    for name, kw in variants.items():
        rows = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            X, y = stream.sample(n_train, 0.0, rng)
            det = Detector(seed=sd, **kw).fit(X, y)
            for s in (0.0, 0.5, 1.0):
                Xt, yt = stream.sample_test(n_test, s, np.random.default_rng(10_000 + sd))
                rows.append(M.detector_metrics(yt, det.predict_proba(Xt)))
        res["variants"][name] = {**_agg(rows), "per_class_f1_mean": {c: float(np.mean([r["per_class"][c]["f1"] for r in rows])) for c in rows[0]["per_class"]}}
    for sd in seeds:                                                # calibration study on the default detector
        rng = np.random.default_rng(sd)
        X, y = stream.sample(n_train, 0.0, rng)
        Xv, yv = stream.sample(1500, 0.0, rng)
        det = Detector(seed=sd).fit(X, y)
        T = det.fit_temperature(Xv, yv)
        Pv = det.predict_proba(Xv)
        iso, platt = isotonic_calibrator(Pv, yv), platt_calibrator(Pv, yv)
        for s in (0.0, 0.5, 1.0):
            Xt, yt = stream.sample_test(n_test, s, np.random.default_rng(10_000 + sd))
            Pt = det.predict_proba(Xt)
            for k, Q in (("raw", Pt), ("temperature", det.predict_proba_cal(Xt)), ("isotonic (held-out)", iso(Pt)), ("Platt (held-out)", platt(Pt))):
                cal_rows[k].append({"ece": M.ece(Q, yt), "macro_f1": M.detector_metrics(yt, Q)["macro_f1"], "temperature": T, "s": s})
    res["calibration"] = {k: {"ece": float(np.mean([r["ece"] for r in v])), "macro_f1": float(np.mean([r["macro_f1"] for r in v]))} for k, v in cal_rows.items()}
    # calibrators are fitted on in-distribution validation data: report each traffic regime separately (they do NOT transfer to drift for free)
    res["calibration_by_regime"] = {str(s): {k: float(np.mean([r["ece"] for r in v if r["s"] == s])) for k, v in cal_rows.items()} for s in (0.0, 0.5, 1.0)}
    res.update(generated=datetime.now(timezone.utc).isoformat(timespec="seconds"), seeds=list(seeds), data="synthetic generator (test seeds)",
               note="Variants and calibration are compared on test seeds; the settings used by the system were chosen on dev seeds by scripts/tune_detector.py.")
    out_path = out_path or RESULTS_DIR / "detector_eval.json"
    out_path.parent.mkdir(exist_ok=True, parents=True)
    out_path.write_text(json.dumps(res, indent=1))
    return res


def run_feature_set_eval(processed_dir, out_path=None) -> dict:
    """Universal 13 features vs the richer selected set on a processed real dataset (train on earlier blocks, test on later test pools).
    Needs the output of scripts/prepare_datasets.py; real numbers must be produced by the user."""
    import pandas as pd
    from pathlib import Path
    from ..data.loaders import _to_xy
    d = Path(processed_dir)
    man = json.loads((d / "manifest.json").read_text())
    name = man["dataset"]
    sel = [s["feature"] for s in json.loads((d / "selected_features.json").read_text())]
    tr = [pd.read_csv(d / b["train"]) for b in man["blocks"]]
    te = [pd.read_csv(d / b["test"]) for b in man["blocks"]]
    classes = lambda df: np.array([__import__("trustguard.config", fromlist=["CLASS_INDEX"]).CLASS_INDEX[c] for c in df["label"]])
    rows = {}
    for fs_name in ("universal-13", f"rich-{len(sel)}"):
        k = max(1, len(tr) - 1)
        train, test = pd.concat(tr[:k], ignore_index=True), pd.concat(te[k:], ignore_index=True)
        if fs_name == "universal-13":
            Xtr, ytr = _to_xy(train, name); Xte, yte = _to_xy(test, name)
        else:
            cols = [c for c in sel if c in train.columns]
            Xtr, ytr = np.clip(train[cols].to_numpy(float), 0, None), classes(train)
            Xte, yte = np.clip(test[cols].to_numpy(float), 0, None), classes(test)
        det = Detector(seed=0).fit(Xtr, ytr)
        rows[fs_name] = M.detector_metrics(yte, det.predict_proba(Xte))
    res = {"dataset": name, "train_blocks": [b["name"] for b in man["blocks"][:max(1, len(tr) - 1)]], "test_blocks": [b["name"] for b in man["blocks"][max(1, len(tr) - 1):]], "feature_sets": rows}
    out_path = out_path or RESULTS_DIR / f"feature_sets_{name}.json"
    out_path.write_text(json.dumps(res, indent=1))
    return res
