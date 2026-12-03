import numpy as np
import pytest

from trustguard.agents.orchestrator import TrustGuardNIDS
from trustguard.api.lab import AS_OF
from trustguard.data import SyntheticStream
from trustguard.data.poisoning import apply_poison
from trustguard.features import FeatureSpace
from trustguard.intel.seed import build_seed_kb
from trustguard.models.detector import macro_f1


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(5)
    st = SyntheticStream()
    X0, y0 = st.sample(3000, 0.0, rng)
    Xv, yv = st.sample(1600, 0.0, rng)
    fs = FeatureSpace().fit(X0)
    tg = TrustGuardNIDS(fs, build_seed_kb(), seed=0, as_of=AS_OF)
    tg.bootstrap(X0, y0, Xv, yv, 1200)
    return st, tg, rng


def test_detector_is_decent(world):
    st, tg, rng = world
    X, y = st.sample(1000, 0.0, rng)
    assert macro_f1(y, tg.predict(X)) > 0.8


def test_clean_batch_is_committed(world):
    st, tg, rng = world
    X, y = st.sample(1200, 0.1, rng)
    info = tg.process_batch(X, y)
    assert info["verdict"] in ("STABLE", "BENIGN_DRIFT")


def test_poisoned_batch_is_held_back(world):
    st, tg, rng = world
    X, y = st.sample(1200, 0.0, rng)
    Xp, yp, is_p = _poison(X, y, rng)
    info = tg.process_batch(Xp, yp, truth_poison=is_p)
    assert info["verdict"] in ("POISONING_SUSPECTED", "MIXED")
    assert info["poison_recall"] > 0.6 and info["clean_discarded"] < 0.15


def test_rollback(world):
    st, tg, rng = world
    cur = tg.updater.current
    tg.rollback(1)
    assert tg.updater.versions[tg.updater.current].id == 1
    assert cur >= 0


def _poison(X, y, rng):
    out = apply_poison(X, y, "flip", 0.25, rng)
    Xp, yp = out[0], out[1]
    is_p = out[2] if len(out) > 2 else (yp != y)
    return Xp, yp, np.asarray(is_p, dtype=bool)
