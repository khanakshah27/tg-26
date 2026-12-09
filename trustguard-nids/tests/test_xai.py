import numpy as np
import pytest

from trustguard.config import FEATURES
from trustguard.data.synthetic import SyntheticStream
from trustguard.models.detector import Detector
from trustguard.xai.attribution import (FeatureAttributor, deletion_faithfulness, insertion_faithfulness, sparsity,
                                        xai_quality)
from trustguard.xai.phases import explain_gate, explain_trust, explain_ti, explain_judge


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    X, y = SyntheticStream().sample(1500, 0.0, rng)
    det = Detector(seed=0, n_trees=25, boost_iter=25).fit(X, y)
    Xt, yt = SyntheticStream().sample(60, 0.0, np.random.default_rng(1))
    return det, X, y, Xt, FeatureAttributor(det, X, y)


def test_explanation_schema(setup):
    det, X, y, Xt, att = setup
    e = att.explain(Xt[0]).to_dict()
    assert e["phase"] == "detector" and e["decision"] and e["top_factors"] and e["faithfulness"] is not None
    assert {"name", "contribution", "direction"} <= set(e["top_factors"][0])
    plain = {"How long the connection lasted"} | {f["name"] for f in e["top_factors"]}
    assert all(f["name"] not in FEATURES for f in e["top_factors"]) and plain


def test_faithfulness_beats_random(setup):
    det, X, y, Xt, att = setup
    t = det.predict(Xt)
    a = att.attribute(Xt, t, method="occlusion")
    r = deletion_faithfulness(det, Xt, t, a, att.baseline, k=3)
    assert r["drop"] > r["random_drop"] and r["faithful"]
    assert insertion_faithfulness(det, Xt, t, a, att.baseline, k=3) > 0


def test_faithfulness_detects_garbage_attribution(setup):
    det, X, y, Xt, att = setup
    t = det.predict(Xt)
    good = att.attribute(Xt, t, method="occlusion")
    bad = 1.0 / (np.abs(good) + 1e-6)   # deliberately reversed ranking: least important first
    dg = deletion_faithfulness(det, Xt, t, good, att.baseline)["drop"]
    db = deletion_faithfulness(det, Xt, t, bad, att.baseline)["drop"]
    assert dg > db


def test_quality_metrics_and_global(setup):
    det, X, y, Xt, att = setup
    q = xai_quality(att, Xt[:20], X, y, k=3, n_boot_models=1)
    assert q["faithful"] and 0 < q["sparsity"] <= 1 and -1 <= q["stability"] <= 1
    g = att.global_importance(Xt)
    assert abs(sum(r["importance"] for r in g) - 1) < 1e-6
    assert sparsity(np.array([1.0, 0, 0, 0])) == 0.25


def test_phase_explainers():
    j = explain_judge({"verdict": "MIXED", "meaning": "m", "shift_strength": 0.8, "poison_score": 0.7,
                       "signals": {"domain_auc": 0.9}, "evidence": {"label_flip": 0.9, "conflict": 0.1, "influence": 0.0, "backdoor": 0.0},
                       "shifted_features": [{"label": "Data rate", "ks": 0.4}], "trigger": None})
    assert j.top_factors[0].name.startswith("Labels disagree")
    t = explain_ti({"verdict": "contradicted", "evidence_malicious_share": 0.9, "evidence_strength": 0.8, "indicators": [{"label": "x"}],
                    "top_evidence": [{"id": "attack:T1", "relevance": 0.5, "trust": 0.9, "stance": "malicious"}]})
    assert t.evidence_ids == ["attack:T1"] and t.decision == "CONTRADICTED"
    tr = explain_trust({"id": "e", "trust": 0.2, "provenance": 0.05, "consistency": 0.9, "temporal": 0.9, "integrity": 0.9,
                        "eligible": False, "reasons": ["No valid signature"]})
    assert tr.decision == "excluded" and tr.top_factors[0].name.startswith("Source")

    class C: max_val_drop = .025; max_asr_increase = .15; hold_fraction = .6
    g = explain_gate({"status": "rejected", "reason": "r", "val_f1_before": .9, "val_f1_after": .8, "asr_delta": 0.0}, 10, 100, C(),
                     {"n_held": 10, "val_f1_with": .8, "val_f1_without": .9, "asr_delta_with": .3, "method": "proxy"})
    assert "proxy" in g.counterfactual and g.decision == "rejected"


def test_counterfactual_flips_class_within_plausible_bounds(setup):
    from trustguard.xai.counterfactual import CounterfactualSearch, counterfactual_quality
    from trustguard.config import FEATURE_INDEX
    det, X, y, Xt, att = setup
    cfs = CounterfactualSearch(det, X, y)
    pred = det.predict(Xt)
    idx = np.flatnonzero(pred != 0)[:12]
    q = counterfactual_quality(cfs, Xt[idx])
    assert q["n"] == 12 and q["validity"] >= 0.5 and q["mean_features_changed"] <= 3          # most alerts can be flipped with a few changes
    r = cfs.search(Xt[idx[0]])
    if r is not None:
        assert det.predict(r["x_cf"][None, :])[0] == r["target"] == 0
        for j, v in zip(r["features"], r["values"]):                                           # plausibility: inside the benign 5-95 % range
            lo, hi = np.percentile(X[y == 0][:, j], [5, 95])
            assert lo - 1e-9 <= v <= hi + 1e-9
        e = cfs.explain(Xt[idx[0]])
        assert e.counterfactual and "instead of" in e.counterfactual and e.extra["validity"]
    assert cfs.search(Xt[np.flatnonzero(pred == 0)[0]], target=0) is None                        # already the target class
