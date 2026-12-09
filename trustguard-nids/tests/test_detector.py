import json

import numpy as np
import pytest

from trustguard.data.synthetic import SyntheticStream
from trustguard.evaluation import detector_eval as D, metrics as M
from trustguard.evaluation.operating import choose_point
from trustguard.models import detector as det_mod
from trustguard.models.detector import Detector, class_weights


@pytest.fixture(scope="module")
def data():
    st = SyntheticStream()
    X, y = st.sample(2500, 0.0, np.random.default_rng(0))
    Xv, yv = st.sample(1200, 0.0, np.random.default_rng(1))
    Xt, yt = st.sample(1500, 0.5, np.random.default_rng(2))
    return X, y, Xv, yv, Xt, yt


def test_class_weights_modes():
    y = np.array([0] * 90 + [1] * 10)
    assert class_weights(y, "none") is None
    b, s = class_weights(y, "balanced"), class_weights(y, "sqrt")
    assert b[-1] / b[0] > s[-1] / s[0] > 1 and b[-1] / b[0] == pytest.approx(9.0)
    with pytest.raises(ValueError):
        class_weights(y, "focal")


def test_params_file_overrides_defaults(tmp_path, monkeypatch):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"n_trees": 7, "balance": "sqrt"}))
    monkeypatch.setattr(det_mod, "PARAMS_PATH", p)
    d = Detector(seed=0)
    assert d.rf.n_estimators == 7 and d.balance == "sqrt" and d.hgb.max_iter == det_mod.DEFAULTS["boost_iter"]
    assert Detector(seed=0, n_trees=3).rf.n_estimators == 3         # explicit arguments win


def test_temperature_calibration_keeps_argmax_and_lowers_ece(data):
    X, y, Xv, yv, _, _ = data
    Xt, yt = SyntheticStream().sample(1500, 0.0, np.random.default_rng(5))          # in-distribution test data
    d = Detector(seed=0, n_trees=40, boost_iter=40).fit(X, y)
    T = d.fit_temperature(Xv, yv)
    raw, cal = d.predict_proba(Xt), d.predict_proba_cal(Xt)
    assert np.array_equal(raw.argmax(1), cal.argmax(1)) and np.allclose(cal.sum(1), 1)
    assert M.ece(cal, yt) <= M.ece(raw, yt) + 0.01 and T > 0
    assert np.allclose(Detector(seed=0, n_trees=5, boost_iter=5).fit(X[:500], y[:500]).predict_proba_cal(Xt[:3]).sum(1), 1)


def test_mlp_member_and_balance_work(data):
    X, y, Xv, yv, Xt, yt = data
    d = Detector(seed=0, n_trees=20, boost_iter=20, use_mlp=True, balance="sqrt").fit(X, y)
    P = d.predict_proba(Xt)
    assert P.shape == (len(yt), 7) and np.allclose(P.sum(1), 1) and M.detector_metrics(yt, P)["macro_f1"] > 0.7


def test_held_out_calibrators(data):
    X, y, Xv, yv, Xt, yt = data
    d = Detector(seed=0, n_trees=30, boost_iter=30).fit(X, y)
    Pv, Pt = d.predict_proba(Xv), d.predict_proba(Xt)
    for cal in (D.isotonic_calibrator(Pv, yv), D.platt_calibrator(Pv, yv)):
        Q = cal(Pt)
        assert Q.shape == Pt.shape and np.allclose(Q.sum(1), 1) and M.ece(Q, yt) < 0.2


def test_operating_point_rule():
    rows = [{"q_normal": 0.3, "poison_recall": 0.99, "clean_discarded_poisoned": 0.08, "quarantine_rate_clean_drift": 0.05},
            {"q_normal": 0.55, "poison_recall": 0.93, "clean_discarded_poisoned": 0.03, "quarantine_rate_clean_drift": 0.02},
            {"q_normal": 0.7, "poison_recall": 0.80, "clean_discarded_poisoned": 0.01, "quarantine_rate_clean_drift": 0.0}]
    p, ok = choose_point(rows)
    assert ok and p["q_normal"] == 0.55                                  # best recall among the feasible points, not the global best
    p, ok = choose_point([rows[0]], 0.03)
    assert not ok and p["q_normal"] == 0.3                              # nothing feasible -> least discard, flagged as such
    p, ok = choose_point(rows, 0.0)
    assert p["q_normal"] == 0.7 and not ok                              # zero tolerance: nothing feasible, least-discard point, flagged


def test_detector_eval_runs_small(tmp_path):
    r = D.run_detector_eval(seeds=[100], n_train=1200, n_test=800, out_path=tmp_path / "d.json")
    assert set(r["calibration"]) == {"raw", "temperature", "isotonic (held-out)", "Platt (held-out)"} and (tmp_path / "d.json").exists()
    by = r["calibration_by_regime"]
    assert set(by) == {"0.0", "0.5", "1.0"} and by["0.0"]["temperature"] <= by["0.0"]["raw"] + 0.01      # in-distribution only; drift is reported, not assumed
    assert {"default (unweighted)", "balanced class weights", "+ MLP member"} <= set(r["variants"])
    assert "test seeds" in r["note"]
