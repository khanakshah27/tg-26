"""XAI quality evaluation: faithfulness (deletion / insertion vs random), stability, sparsity, text groundedness."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from ..config import RESULTS_DIR
from ..data.synthetic import SyntheticStream
from ..models.detector import Detector, macro_f1
from ..xai.attribution import FeatureAttributor, deletion_faithfulness, insertion_faithfulness, shap_available, sparsity, stability
from ..xai.counterfactual import CounterfactualSearch, counterfactual_quality


def run_xai_eval(seed: int = 7, n: int = 80, ks=(1, 3, 5), out_path=None, quick: bool = False, stream=None) -> dict:
    out_path = out_path or RESULTS_DIR / "xai_eval.json"
    rng = np.random.default_rng(seed)
    st = stream or SyntheticStream()
    X, y = st.sample(2500 if not quick else 1500, 0.0, rng)
    Xt, yt = st.sample_test(n, 0.0, np.random.default_rng(seed + 1))
    det = Detector(seed=seed).fit(X, y)
    att = FeatureAttributor(det, X, y, seed)
    target = det.predict(Xt)
    methods = {"occlusion": att.attribute(Xt, target, "occlusion"),
               "random (control)": np.random.default_rng(seed).normal(size=(len(Xt), Xt.shape[1]))}
    if shap_available():
        methods["shap-tree (RF member)"] = att.attribute(Xt, target, "shap")
    rows = []
    for name, a in methods.items():
        for k in ks:
            d = deletion_faithfulness(det, Xt, target, a, att.baseline, k, np.random.default_rng(seed))
            rows.append({"method": name, "k": k, "deletion_drop": d["drop"], "random_drop": d["random_drop"],
                         "insertion_gain": insertion_faithfulness(det, Xt, target, a, att.baseline, k),
                         "sparsity": float(np.mean([sparsity(r) for r in a]))})
    stab = stability(att, Xt[:30], X, y, n_models=2 if quick else 3, seed=seed)
    alerts = np.flatnonzero((yt != 0) & (target != 0))[: 25 if not quick else 10]
    order = np.argsort(-np.abs(att.attribute(Xt[alerts], target[alerts], "occlusion")), axis=1)
    cfq = counterfactual_quality(CounterfactualSearch(det, X, y), Xt[alerts], order)
    res = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed, "n_flows": int(len(Xt)),
           "detector_macro_f1": macro_f1(yt, det.predict(Xt)), "attribution": rows, "stability_spearman": stab, "counterfactual": cfq,
           "shap_installed": shap_available(),
           "reading": "faithfulness = drop in predicted-class probability when the top-k attributed features are removed (higher than the random "
                      "deletion of k features means the explanation points at features the model really uses); stability = mean rank correlation of "
                      "attributions across detectors retrained on bootstrap resamples; sparsity = share of features needed for 80 % of the total "
                      "attribution (lower = more concise). Text groundedness and citation precision per model are in LLM_EVAL.md.",
           "data": ("synthetic flows (simulator), not real traffic" if stream is None else f"stream '{getattr(stream, 'name', '?')}' ({getattr(stream, 'provenance', {})})")}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    (out_path.parent / "XAI_EVAL.md").write_text(render(res))
    return res


def render(r: dict) -> str:
    L = ["# XAI quality evaluation", "", f"{r['n_flows']} held-out synthetic flows, seed {r['seed']}, detector macro-F1 {r['detector_macro_f1']:.3f}.", "",
         "| Method | k | Deletion drop | Random-deletion drop | Faithful? | Insertion gain | Sparsity |", "|---|---|---|---|---|---|---|"]
    for a in r["attribution"]:
        L.append(f"| {a['method']} | {a['k']} | {a['deletion_drop']:.3f} | {a['random_drop']:.3f} | "
                 f"{'yes' if a['deletion_drop'] > a['random_drop'] else 'no'} | {a['insertion_gain']:.3f} | {a['sparsity']:.2f} |")
    c = r["counterfactual"]
    L += ["", f"**Counterfactuals** (smallest plausible change that flips an alert to benign, {c['n']} alerts): validity {c['validity']:.0%}, "
              f"mean features changed {c['mean_features_changed'] if c['mean_features_changed'] is None else round(c['mean_features_changed'], 2)}, "
              f"mean proximity {c['mean_proximity'] if c['mean_proximity'] is None else round(c['mean_proximity'], 2)} (normalised log-space distance per changed feature)."]
    L += ["", f"**Stability** (mean Spearman rank correlation across bootstrap-retrained detectors): {r['stability_spearman']:.3f}", "",
          r["reading"], "", f"Data: {r['data']}. SHAP installed: {r['shap_installed']} (install `shap` to add its row; the built-in occlusion method needs no extra dependency).", ""]
    return "\n".join(L)
