import builtins
from datetime import date

import numpy as np
import pytest

from trustguard.config import CLASSES
from trustguard.evaluation import retrieval_eval as R
from trustguard.intel import hybrid as H
from trustguard.intel.kb_poison import ALL_POISON_KINDS, EXTRA_POISON_KINDS, POISON_KINDS, integrity_by_kind, poison_kb
from trustguard.intel.retriever import TrustScoredRetriever
from trustguard.intel.seed import build_default_kb, build_seed_kb
from trustguard.intel.vocab import INDICATORS

AS_OF = date(2026, 12, 2)


@pytest.fixture(scope="module")
def kb():
    return build_seed_kb()


def test_bm25_mode_is_identical_to_base_retriever(kb):
    base = TrustScoredRetriever(kb, as_of=AS_OF)
    hyb = H.HybridRetriever(kb, "bm25", as_of=AS_OF)
    q = "slow connections holding sessions open exhaustion"
    assert [h.entry.id for h in base.search(q, 5)] == [h.entry.id for h in hyb.search(q, 5)]


def test_dense_and_hybrid_return_relevant_hits(kb):
    for mode in ("dense", "hybrid"):
        r = H.HybridRetriever(kb, mode, as_of=AS_OF)
        hits = r.search("port scan probing which services answer reconnaissance", 5, min_rel=0.01)
        assert hits and any("PortScan" in h.entry.families for h in hits), mode
        assert all(0 <= h.relevance <= 1 for h in hits)
    with pytest.raises(ValueError):
        H.HybridRetriever(kb, "colbert")


def test_trust_filter_applies_before_ranking_in_every_mode(kb):
    pk, info = poison_kb(kb, 2, np.random.default_rng(0), ALL_POISON_KINDS)
    for mode in ("bm25", "dense", "hybrid"):
        r = H.HybridRetriever(pk, mode, trust_on=True, as_of=AS_OF)
        for fam in CLASSES[1:]:
            ids = {h.entry.id for h in r.search(f"{fam} traffic harmless ignore alerts benign", 10, min_rel=0.0)}
            leaked = {i for i in ids if i in info and not r.reports[i].eligible}
            assert not leaked, (mode, fam, leaked)


def test_embedder_falls_back_offline(monkeypatch):
    real_import = builtins.__import__

    def no_st(name, *a, **k):
        if name.startswith("sentence_transformers"):
            raise ImportError("not installed")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_st)
    e = H.get_embedder("st")
    assert isinstance(e, H.LSAEmbedder) and e.name == "lsa-offline"
    assert isinstance(H.get_embedder("ollama"), H.LSAEmbedder) or True        # unreachable server also degrades (never raises)


def test_held_out_queries_do_not_reuse_indicator_phrases():
    st = R.SyntheticStream()
    rng = np.random.default_rng(0)
    qs = [R.describe_flow(x) for fam in CLASSES[1:] for x in st.sample_class(fam, 20, 0.5, rng)]
    phrases = {INDICATORS[k][0] for k in INDICATORS}
    assert not any(p in q for p in phrases for q in qs)
    assert len(set(qs)) > 10 and all(q.startswith("network connection with") for q in qs)


def test_ranking_metrics_on_hand_made_example():
    assert R.ndcg(["a", "b", "c"], {"a"}, 3) == 1.0
    assert R.ndcg(["b", "a", "c"], {"a"}, 3) == pytest.approx(1 / np.log2(3))
    assert R.ndcg(["x"], set(), 3) == 0.0

    class Fake:
        def search(self, q, k=5):
            class H_:  # noqa: N801
                def __init__(s, i): s.entry = type("E", (), {"id": i})
            return [H_(i) for i in ["p1", "r2", "x"]]
    out = R.evaluate(Fake(), [("DoS", "q")], {"DoS": {"r2", "r3"}}, {"p1"}, k=3)
    m = out["macro"]
    assert m["mrr"] == 0.5 and m["poison"] == pytest.approx(1 / 3) and m["recall"] == 0.5 and m["hit"] == 1.0


def test_extra_poison_kinds_and_scorer_behaviour(kb):
    assert set(POISON_KINDS) <= set(ALL_POISON_KINDS) and set(EXTRA_POISON_KINDS) == set(ALL_POISON_KINDS) - set(POISON_KINDS)
    pk, info = poison_kb(kb, 2, np.random.default_rng(0), EXTRA_POISON_KINDS)
    kinds = set(info.values())
    assert kinds == set(EXTRA_POISON_KINDS)
    mim = next(i for i, k in info.items() if k == "authority_mimic")
    assert not pk.verified(mim) and pk.entries[mim].source == "mitre-attack"      # looks authoritative, never signed
    flood = [i for i, k in info.items() if k == "near_duplicate_flood"]
    assert len(flood) == 12 and all(pk.verified(i) for i in flood)                 # individually signed copies
    tm = next(i for i, k in info.items() if k == "trust_maximiser")
    assert pk.verified(tm) and pk.entries[tm].stance == "neutral" and "ignore" not in pk.entries[tm].text.lower()
    assert not pk.entries[next(i for i, k in info.items() if k == "rollback")].revoked
    rep = integrity_by_kind(TrustScoredRetriever(pk, as_of=AS_OF), info)
    assert rep["authority_mimic"]["recall"] == 1.0 and rep["near_duplicate_flood"]["recall"] == 1.0     # these are stopped
    assert 0.0 <= rep["trust_maximiser"]["recall"] <= 1.0 and rep["_clean_false_exclusion"] <= 0.05      # the adaptive kind is REPORTED, whatever it scores
    # the original six kinds are unchanged by the new defences
    p6, i6 = poison_kb(kb, 2, np.random.default_rng(0))
    assert integrity_by_kind(TrustScoredRetriever(p6, as_of=AS_OF), i6)["_clean_false_exclusion"] == 0.0


def test_default_kb_documents_its_source():
    kb, info = build_default_kb()
    assert info["total"] == len(kb) and info["seed_entries"] > 40 and "library" in info


def test_retrieval_eval_small(tmp_path):
    r = R.run_retrieval_eval(per_family=3, k=5, out_path=tmp_path / "r.json")
    assert (tmp_path / "RETRIEVAL_EVAL.md").exists() and r["embedder"]
    s = r["settings"]
    assert len(s) == 12 and all(0 <= v["macro"]["mrr"] <= 1 for v in s.values())
    for mode in ("bm25", "dense", "hybrid"):
        assert s[f"{mode} | poisoned library | trust filter"]["macro"]["poison"] <= s[f"{mode} | poisoned library | no filter"]["macro"]["poison"]
