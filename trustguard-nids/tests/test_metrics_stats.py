import numpy as np

from trustguard.config import CLASSES
from trustguard.evaluation import metrics as M, stats as S


def _probs(y, acc, rng, n_classes=7):
    P = np.full((len(y), n_classes), 0.02)
    for i, t in enumerate(y):
        c = t if rng.random() < acc else rng.integers(0, n_classes)
        P[i, c] += 1
    return P / P.sum(1, keepdims=True)


def test_detector_metrics_perfect_and_noisy():
    rng = np.random.default_rng(0)
    y = rng.choice(7, 800, p=[.55, .09, .09, .09, .06, .06, .06])
    good = M.detector_metrics(y, _probs(y, 1.0, rng))
    assert good["macro_f1"] == 1.0 and good["mcc"] == 1.0 and good["balanced_acc"] == 1.0 and good["fpr_at_95tpr"] == 0.0
    noisy = M.detector_metrics(y, _probs(y, 0.6, rng))
    assert noisy["macro_f1"] < good["macro_f1"] and noisy["mcc"] < 1 and set(noisy["per_class"]) == set(CLASSES)


def test_ece_overconfident_vs_calibrated():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 4000)
    wrong = np.where(rng.random(4000) < 0.7, y, 1 - y)         # 70 % accurate
    over = np.zeros((4000, 7)); over[np.arange(4000), wrong] = 0.99; over[:, 5] += 0.01
    cal = np.zeros((4000, 7)); cal[np.arange(4000), wrong] = 0.70; cal[:, 5] += 0.30
    assert M.ece(over, y) > 0.2 > M.ece(cal, y) + 0.1 or M.ece(over, y) > M.ece(cal, y)


class _Pred:
    def __init__(self, f): self.f = f
    def predict(self, X): return self.f(X)


def test_relative_asr_removes_the_floor():
    from trustguard.config import FEATURE_INDEX
    rng = np.random.default_rng(2)
    Xa = rng.uniform(1, 100, (400, 13))
    Xt = rng.uniform(1, 100, (400, 13))
    w = FEATURE_INDEX["fwd_win"]
    # control: stamping alone flips 25 % of attacks (the "floor"); poisoned system: 90 %
    floor = _Pred(lambda X: np.where((X[:, w] == 1337) & (X[:, 0] < 25), 0, 1))
    bad = _Pred(lambda X: np.where((X[:, w] == 1337) & (X[:, 0] < 90), 0, 1))
    r = M.backdoor_metrics(bad, floor, Xa, Xt)
    assert 0.2 < r["asr_control"] < 0.3 and r["asr"] > 0.8 and abs(r["asr_relative"] - (r["asr"] - r["asr_control"])) < 1e-12
    assert r["trigger_misclass"] > r["trigger_misclass_control"]
    clean = M.backdoor_metrics(floor, floor, Xa, Xt)
    assert clean["asr_relative"] == 0.0 and clean["trigger_misclass_relative"] == 0.0


def test_ground_truth_and_confusion():
    sched = [0.0, 0.0, 0.5, 0.5, 1.0]
    truth = M.ground_truth(sched, [False, True, True, False, False])
    assert truth == ["STABLE", "POISONING_SUSPECTED", "MIXED", "STABLE", "BENIGN_DRIFT"]
    c = M.confusion(truth, ["STABLE", "POISONING_SUSPECTED", "POISONING_SUSPECTED", "STABLE", "BENIGN_DRIFT"])
    sc = M.confusion_scores(c["matrix"])
    assert sc["per_class"]["POISONING_SUSPECTED"]["recall"] == 1.0 and sc["per_class"]["MIXED"]["recall"] == 0.0
    assert 0 < sc["macro_f1"] < 1 and sc["accuracy"] == 0.8


def test_delays_and_recovery():
    rows = [{"round": i + 1, "verdict": v, "poison_recall": pr, "macro_f1": f} for i, (v, pr, f) in enumerate([
        ("STABLE", 0, .9), ("STABLE", 0.0, .8), ("POISONING_SUSPECTED", .6, .85), ("STABLE", 0, .90), ("STABLE", 0, .92)])]
    d = M.delays(rows, [0, 0, 0, 0, 0], attack_start=1, oracle_f1=[.92] * 5)
    assert d["poison_detection_delay"] == 1 and d["time_to_quarantine"] == 1 and d["time_to_recover"] == 3
    assert M.delays(rows, [0] * 5, attack_start=1, oracle_f1=[.99] * 5)["time_to_recover"] is None      # never recovers within the run


def test_baseline_verdicts():
    b = M.baseline_verdicts([{"shift_strength": .5, "ev_label_flip": 0, "ev_conflict": 0}, {"shift_strength": 0, "ev_label_flip": .9, "ev_conflict": 0}])
    assert b["shift_only"] == ["BENIGN_DRIFT", "STABLE"] and b["label_noise_only"] == ["STABLE", "POISONING_SUSPECTED"]


def test_holm_and_paired_test():
    assert S.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06] or np.allclose(S.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    a = rng.normal(0.9, 0.01, 20); b = a - 0.05 + rng.normal(0, 0.005, 20)
    r = S.paired_test(a, b)
    assert r["p"] < 0.001 and r["mean_diff"] > 0.04 and r["dz"] > 1 and r["win_rate"] == 1.0
    same = S.paired_test(a, a)
    assert same["p"] == 1.0 and same["mean_diff"] == 0.0
    cmp = S.compare({"tg": a.tolist(), "x": b.tolist(), "y": a.tolist()}, "tg", True)
    assert "significantly better" in cmp["x"]["verdict"] and cmp["y"]["verdict"] == "no significant difference"
    worse = S.compare({"tg": b.tolist(), "x": a.tolist()}, "tg", True)
    assert "WORSE" in worse["x"]["verdict"]
    s = S.summarise([1.0, 2.0, 3.0, None])
    assert s["n"] == 3 and s["ci"][0] <= 2.0 <= s["ci"][1]
