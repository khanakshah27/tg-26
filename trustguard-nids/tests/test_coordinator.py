import numpy as np
import pytest

from trustguard.agents.coordinator import ROLES, Coordinator
from trustguard.agents.orchestrator import TrustGuardConfig, TrustGuardNIDS
from trustguard.api.lab import AS_OF
from trustguard.data import SyntheticStream
from trustguard.data.poisoning import apply_poison
from trustguard.features import FeatureSpace
from trustguard.genai.recommend import CATALOGUE
from trustguard.intel.seed import build_seed_kb
from trustguard.llm.mock import MockClient


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(5)
    st = SyntheticStream()
    X0, y0 = st.sample(3000, 0.0, rng)
    Xv, yv = st.sample(1600, 0.0, rng)
    fs = FeatureSpace().fit(X0)
    tg = TrustGuardNIDS(fs, build_seed_kb(), TrustGuardConfig(llm_vote="advisory"), seed=0, as_of=AS_OF)
    # advisory mode needs a client: the offline mock
    tg.ti.llm_client = MockClient("mock-grounded")
    tg.bootstrap(X0, y0, Xv, yv, 1200)
    return st, tg, rng


def test_message_flow_and_explanations(world):
    st, tg, rng = world
    co = Coordinator(tg, client_factory=lambda: MockClient("mock-grounded"))
    X, y = st.sample(1200, 0.0, rng)
    Xp, yp, mask = apply_poison(X, y, "backdoor", 0.2, rng)
    out = co.process_batch(Xp, yp, mask)
    msgs = out["agent_messages"]
    senders = {m["sender"] for m in msgs}
    assert senders <= set(ROLES) and len(senders) >= 7
    assert all(m["explanation"] and m["explanation"]["summary"] for m in msgs)
    assert {m["explanation"]["phase"] for m in msgs} >= {"detector", "judge", "ti_validator", "trust", "gate"}
    # trace is also in the audit log
    assert any("→ Analyst: recommendations" in a["event"] for a in tg.audit)
    # the deterministic outcome is untouched by the GenAI layer
    assert out["update"]["status"] in ("committed", "rejected", "held", "skipped")
    # recommendations: catalogue only, never executed
    assert out["recommendations"]["executed"] is False
    assert all(a["action"] in CATALOGUE for a in out["recommendations"]["actions"])
    assert out["summary"]["source"] in ("llm", "template")


def test_llm_vote_is_advisory(world):
    st, tg, rng = world
    X, y = st.sample(800, 0.0, rng)
    det = tg.ti.validate(X, y)
    assert "llm" in det and 0 <= det["llm"]["agreement"] <= 1
    tg.ti.llm_vote = "off"
    base = tg.ti.validate(X, y)["verdict"]
    tg.ti.llm_vote = "advisory"
    assert np.array_equal(base, tg.ti.validate(X, y)["verdict"])          # advisory never changes the verdict
    tg.ti.llm_client = MockClient("wrong", behaviours=["wrong_verdict"])
    tg.ti.llm_vote = "ensemble"
    ens = tg.ti.validate(X, y)
    assert ens["llm"]["disagreements"] > 0 and (ens["verdict"] == 1).sum() >= (base == 1).sum()
    assert tg.ti.llm_log
    tg.ti.llm_vote = "advisory"; tg.ti.llm_client = MockClient("mock-grounded")
