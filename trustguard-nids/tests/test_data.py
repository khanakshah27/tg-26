import numpy as np
import pandas as pd

from trustguard.config import CLASSES, FEATURES, TRIGGER
from trustguard.data import SyntheticStream
from trustguard.data.loaders import cic_to_universal, map_cic_label, unsw_to_universal, _clean
from trustguard.data.poisoning import apply_poison, flip_labels, stamp_trigger


def test_synthetic_shapes_and_drift():
    rng = np.random.default_rng(0)
    st = SyntheticStream()
    X0, y0 = st.sample(800, 0.0, rng)
    X1, y1 = st.sample(800, 1.0, rng)
    assert X0.shape == (800, len(FEATURES)) and set(y0) <= set(range(len(CLASSES)))
    assert np.log1p(X0).mean(0).tolist() != np.log1p(X1).mean(0).tolist()


def test_flip_labels_only_changes_attacks_to_benign():
    rng = np.random.default_rng(1)
    y = np.array([0] * 50 + [1] * 50)
    y2 = flip_labels(y, 0.5, rng)[0] if isinstance(flip_labels(y, 0.5, rng), tuple) else flip_labels(y, 0.5, rng)
    assert (y2 != y).sum() > 0 and (y2[:50] == 0).all()


def test_backdoor_trigger_stamped():
    X = np.ones((5, len(FEATURES)))
    Xs = stamp_trigger(X)
    from trustguard.config import FEATURE_INDEX
    for k, v in TRIGGER.items():
        assert (Xs[:, FEATURE_INDEX[k]] == v).all()


def test_apply_poison_kinds():
    rng = np.random.default_rng(2)
    X, y = SyntheticStream().sample(500, 0.0, rng)
    for kind in ["none", "flip", "backdoor", "both"]:
        out = apply_poison(X, y, kind, 0.2, rng)
        assert out[0].shape[1] == X.shape[1]
        if kind == "none":
            assert len(out[0]) == len(X)


def test_cic_loader_on_fabricated_csv():
    df = pd.DataFrame({
        " Flow Duration": [1_000_000, 50], " Total Fwd Packets": [5, 1], " Total Backward Packets": [4, 0],
        "Total Length of Fwd Packets": [500, 40], " Total Length of Bwd Packets": [900, 0],
        " Fwd Packet Length Mean": [100, 40], " Bwd Packet Length Mean": [225, 0],
        "Flow Bytes/s": [1400, 800000], " Flow Packets/s": [9, 20000], " Fwd IAT Mean": [200000, 0],
        " Bwd IAT Mean": [250000, 0], "Init_Win_bytes_forward": [8192, 1024], " Init_Win_bytes_backward": [229, -1],
        " Label": ["BENIGN", "PortScan"],
    })
    X, lab = cic_to_universal(df)
    assert X.shape == (2, 13) and X[0, 0] == 1.0
    assert list(lab) == ["Benign", "PortScan"]
    Xc, y = _clean(X, lab)
    assert len(y) == 2


def test_cic_label_mapping():
    assert map_cic_label("DoS Hulk") == "DoS" and map_cic_label("Web Attack – XSS") == "WebExploit"
    assert map_cic_label("Heartbleed") is None


def test_unsw_loader_on_fabricated_csv():
    df = pd.DataFrame({"dur": [0.5, 0.0], "spkts": [10, 2], "dpkts": [8, 0], "sbytes": [800, 100], "dbytes": [700, 0],
                       "smean": [80, 50], "dmean": [87, 0], "sinpkt": [10.0, 0.0], "dinpkt": [12.0, 0.0],
                       "swin": [255, 0], "dwin": [255, 0], "attack_cat": ["Normal", "Reconnaissance"]})
    X, lab = unsw_to_universal(df)
    assert X.shape == (2, 13) and list(lab) == ["Benign", "PortScan"] and np.isfinite(X).all()
