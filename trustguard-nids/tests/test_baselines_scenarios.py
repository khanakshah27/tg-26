import numpy as np
import pytest

from trustguard.config import BENIGN, FEATURE_INDEX, TRIGGER
from trustguard.data import poisoning as P
from trustguard.data.synthetic import SyntheticStream
from trustguard.evaluation import baselines as B, experiments as E
from trustguard.features import FeatureSpace


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    st = SyntheticStream()
    X0, y0 = st.sample(2500, 0.0, rng)
    Xv, yv = st.sample(1200, 0.0, rng)
    return st, rng, X0, y0, Xv, yv


def boot(cls, data, **kw):
    st, rng, X0, y0, Xv, yv = data
    s = cls(FeatureSpace().fit(X0), 0, **kw)
    s.bootstrap(X0, y0, Xv, yv, 1000)
    return s


# ---- poisoning kinds ---------------------------------------------------------------------
def test_new_poison_kinds_masks_and_labels():
    rng = np.random.default_rng(1)
    X, y = SyntheticStream().sample(1200, 0.0, rng)
    n = len(y)
    for kind in ["random_noise", "pair_flip", "benign_flip"]:
        X2, y2, m = P.apply_poison(X, y, kind, 0.2, rng)
        assert len(y2) == n and m.sum() > 0 and (y2[m] != y[m]).all() and (y2[~m] == y[~m]).all(), kind
    _, y2, m = P.apply_poison(X, y, "pair_flip", 0.2, rng)
    assert all(P.PAIR_FLIPS[a] == b for a, b in zip(y[m], y2[m]))
    _, y2, m = P.apply_poison(X, y, "benign_flip", 0.2, rng)
    assert (y[m] == BENIGN).all() and (y2[m] != BENIGN).all()
    # clean-label: appended rows are labelled CORRECTLY (benign) but carry the trigger
    X2, y2, m = P.apply_poison(X, y, "clean_label", 0.1, rng)
    assert len(y2) > n and m[n:].all() and not m[:n].any() and (y2[m] == BENIGN).all()
    assert (X2[m][:, FEATURE_INDEX["fwd_win"]] == TRIGGER["fwd_win"]).all()
    # varying trigger: several window values + jittered size
    X2, y2, m = P.apply_poison(X, y, "vary_backdoor", 0.06, rng)
    assert set(np.unique(X2[m][:, FEATURE_INDEX["fwd_win"]])) <= set(P.VARY_WIN) and len(np.unique(X2[m][:, FEATURE_INDEX["fwd_win"]])) > 1
    assert len(np.unique(X2[m][:, FEATURE_INDEX["fwd_pkt_len_mean"]])) > 10
    # distributed: no single poison row carries both parts
    X2, _, m = P.apply_poison(X, y, "dist_backdoor", 0.06, rng)
    Xp = X2[m]
    both = (Xp[:, FEATURE_INDEX["fwd_win"]] == TRIGGER["fwd_win"]) & (Xp[:, FEATURE_INDEX["fwd_pkt_len_mean"]] == TRIGGER["fwd_pkt_len_mean"])
    assert both.mean() < 0.1


def test_drift_mimic_trigger_uses_drift_values():
    st = SyntheticStream()
    t = P.drift_mimic_trigger(st, 0)
    assert len(t) == 2 and t != TRIGGER
    a1, _ = st.attack_flows(2000, 1.0, np.random.default_rng(3))
    for f, v in t.items():                                 # value is typical of the drifted regime, i.e. not a rare constant
        col = a1[:, FEATURE_INDEX[f]]
        assert np.percentile(col, 5) <= v <= np.percentile(col, 95)


# ---- scenarios / worlds --------------------------------------------------------------------
def test_new_scenarios_build_and_flag_drift_correctly():
    assert E.drift_schedule("recurring", 7) == [0, 0, 0, 1, 1, 1, 0]
    w = E.build_world(E.SCENARIOS["new_family"], 100, rounds=5)
    botnet = 6
    assert not (w.y0 == botnet).any() and not (w.yv == botnet).any()
    assert [bool((r["yc"] == botnet).any()) for r in w.rounds] == [False, False, False, True, True]
    assert w.drift_flags == [False, False, False, True, False] and (w.rounds[-1]["yt"] == botnet).any()
    w2 = E.build_world(E.SCENARIOS["drift_mimic"], 100, rounds=3)
    assert callable(w2.stamper) and w2.rounds[1]["mask"].any()
    w3 = E.build_world(E.SCENARIOS["hostile_batch"], 100, rounds=3)
    assert w3.rounds[1]["mask"].mean() > 0.6
    assert set(E.SCENARIOS) >= {"random_noise", "pair_flip", "clean_label", "vary_backdoor", "dist_backdoor", "thin_flip", "thin_backdoor", "drift_mimic"}


# ---- baselines ---------------------------------------------------------------------------------
def test_adwin_detects_shift_and_ignores_stationary():
    rng = np.random.default_rng(0)
    a = B.Adwin(0.002)
    assert not any(a.update(rng.random(500) < 0.05) for _ in range(6))     # stationary error rate: no alarms
    assert a.update(rng.random(800) < 0.35)                                # error rate jumps -> drift
    assert len(a.w) < 1500                                                 # old window dropped


def test_replay_reservoir_vs_window(data):
    st, rng, *_ = data
    for mode in ("reservoir", "window"):
        s = boot(B.ReplayNIDS, data, buffer_cap=3000, mode=mode)
        Xn, yn = st.sample(1000, 1.0, rng)
        s.process_batch(Xn, yn)
        assert len(s.ybuf) == 3000
        recent = np.isclose(s.Xbuf[:, None, :3], Xn[None, :, :3]).all(-1).any(1).mean()
        if mode == "window":
            assert recent > 0.3          # the newest data fills a third of the window
    assert s.name == "Replay (window)"


def test_filters_flag_poison(data):
    st, rng, X0, y0, Xv, yv = data
    Xb, yb = st.sample(1200, 0.0, rng)
    Xp, yp, m = P.apply_poison(Xb, yb, "random_noise", 0.25, rng)
    s = boot(B.NaiveAdaptiveNIDS, data)
    keep = B.cl_filter(s, Xp, yp)
    assert (~keep)[m].mean() > 0.5 and (~keep)[~m].mean() < 0.15           # catches most noisy labels, few clean ones
    keep_r = B.roni_filter(s, Xp, yp, tol=0.0)
    assert keep_r.shape == keep.shape
    Xb2, yb2, m2 = P.apply_poison(Xb, yb, "backdoor", 0.10, rng)
    sk = B.spectral_filter(s, Xb2, yb2, 0.975)
    assert (~sk)[m2].mean() > (~sk)[~m2].mean()                             # poison removed more often than clean data


def test_all_baselines_run_one_round_and_report_filter_stats(data):
    st, rng, X0, y0, Xv, yv = data
    Xb, yb = st.sample(900, 0.5, rng)
    Xp, yp, m = P.apply_poison(Xb, yb, "flip", 0.2, rng)
    for cls in (B.AdwinNIDS, B.ConfidentLearningNIDS, B.RoniNIDS, B.SpectralNIDS, B.CombinedNIDS):
        s = boot(cls, data)
        out = s.process_batch(Xp, yp, m)
        assert out["round"] == 1 and "n_quarantined" in out, cls
        assert s.predict(Xv[:5]).shape == (5,)
    out = boot(B.ConfidentLearningNIDS, data).process_batch(Xp, yp, m)
    assert {"poison_precision", "poison_recall", "clean_discarded", "extra_fits"} <= set(out)


def test_tuned_params_override(tmp_path, monkeypatch):
    p = tmp_path / "tuned.json"
    p.write_text('{"roni": {"tol": 0.02}}')
    monkeypatch.setattr(B, "TUNED_PATH", p)
    assert B.params_for("roni") == {"chunk": 150, "tol": 0.02}
    assert B.params_for("adwin")["delta"] == 0.002
