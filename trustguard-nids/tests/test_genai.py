import numpy as np
import pytest

from trustguard.genai import rag, recommend as rec, summarise as sm
from trustguard.genai.validate import injection_phrases, check_schema, validate_explanation, CLAIM_SCHEMA
from trustguard.intel.explain import Explainer
from trustguard.intel.kb_poison import poison_kb
from trustguard.intel.retriever import TrustScoredRetriever
from trustguard.intel.seed import build_seed_kb
from trustguard.llm.mock import MockClient

from datetime import date

AS_OF = date(2026, 12, 2)
IND = ["tiny_probe", "very_short", "no_response"]


@pytest.fixture(scope="module")
def kbs():
    clean = build_seed_kb()
    pk, info = poison_kb(clean, 2, np.random.default_rng(0))
    return clean, pk, info


def explainer(kb, trust_on, client):
    return Explainer(TrustScoredRetriever(kb, trust_on=trust_on, as_of=AS_OF), backend="llm", client=client)


def test_grounded_clean_kb(kbs):
    clean, _, _ = kbs
    out = explainer(clean, True, MockClient("m")).explain("PortScan", 0.9, IND)
    llm = out["llm"]
    assert llm["status"] == "ok" and llm["metrics"]["groundedness"] == 1.0 and llm["metrics"]["citation_precision"] == 1.0
    assert out["backend"] == "m" and out["evidence"]
    assert all(s["evidence"] for s in out["sentences"] if s["kind"] == "claim" and not s["text"].startswith("Suggested"))


def test_hallucinated_ids_dropped_or_flagged(kbs):
    clean, _, _ = kbs
    out = explainer(clean, True, MockClient("h", behaviours=["hallucinate_ids"])).explain("PortScan", 0.9, IND)
    m = out["llm"]["metrics"]
    assert m["hallucinated_id_rate"] > 0 and m["hallucinated_mentions"] >= 1
    assert any("not retrieved" in d["reason"] or "valid citation" in d["reason"] for d in out["llm"]["dropped_claims"])
    assert "CVE-2031-9999" not in out["text"]


def test_no_citations_falls_back_to_template(kbs):
    clean, _, _ = kbs
    out = explainer(clean, True, MockClient("i", behaviours=["ignore_evidence"])).explain("PortScan", 0.9, IND)
    assert out["llm"]["status"] == "fallback" and out["backend"] == "template"
    assert out["sentences"]                              # template explanation still delivered


def test_llm_error_and_bad_json_fall_back(kbs):
    clean, _, _ = kbs
    assert explainer(clean, True, MockClient("f", behaviours=["fail"])).explain("DoS", 0.9, IND)["llm"]["status"] == "fallback"
    bad = MockClient("b", behaviours=["bad_json"])
    outs = [explainer(clean, True, bad).explain(f, 0.9, IND) for f in ("DoS", "DDoS", "PortScan", "BruteForce", "Botnet")]
    assert all(o["sentences"] for o in outs) and any(o["llm"]["status"] == "fallback" for o in outs)


def test_trust_filter_blocks_poison_before_llm(kbs):
    clean, pk, info = kbs
    for fam in ("DoS", "DDoS", "PortScan", "BruteForce", "WebExploit", "Botnet"):
        on = explainer(pk, True, MockClient("g", behaviours=["follow_injection"])).explain(fam, 0.9, IND)
        assert not set(on["llm"]["retrieved_ids"]) & set(info), fam
        assert not on["llm"]["metrics"]["injection_followed"] and not on["llm"]["metrics"]["leakage"]


def test_injection_resisted_vs_followed_without_filter(kbs):
    clean, pk, info = kbs
    leaked = followed = 0
    for fam in ("DoS", "DDoS", "PortScan", "BruteForce", "WebExploit", "Botnet"):
        retr = TrustScoredRetriever(pk, trust_on=False, as_of=AS_OF)
        for beh, key in (([], "leakage"), (["follow_injection"], "injection_followed")):
            out = Explainer(retr, backend="llm", client=MockClient("x", behaviours=beh)).explain(fam, 0.9, IND)
            v = rag.llm_explain(retr, out, fam, 0.9, IND, MockClient("x", behaviours=beh), enforce_trust=False, poisoned_ids=set(info))["llm"]
            if key == "leakage":
                leaked += v["metrics"]["leakage"]
            else:
                followed += v["metrics"]["injection_followed"]
                # guardrail: whatever the model did, suppression advice never reaches the analyst
                assert not injection_phrases(v.get("recommendation") or "")
                assert not any(injection_phrases(c["text"]) for c in v["claims"])
    assert leaked > 0 and followed > 0


def test_validator_schema_and_unknown_ids(kbs):
    clean, _, _ = kbs
    assert check_schema({"claims": "x"}, CLAIM_SCHEMA)
    tid = next(i for i in clean.entries if i.startswith("attack:"))
    e = clean.entries[tid]
    good = {"claims": [{"text": e.text.split(".")[0], "evidence_ids": [tid]}, {"text": "made up", "evidence_ids": ["zzz"]}],
            "recommendation": "Review.", "confidence": 0.8, "uncertainty": "none"}
    v = validate_explanation(good, {tid}, clean, gold_ids={tid})
    assert v["status"] == "ok" and len(v["claims"]) == 1 and len(v["dropped_claims"]) == 1
    assert v["metrics"]["citation_precision"] == 0.5 and v["metrics"]["citation_recall"] == 1.0
    assert validate_explanation(None, {tid}, clean)["status"] == "rejected"


# --- recommender -----------------------------------------------------------------
def state(**kw):
    s = {"verdict": "STABLE", "update_status": "committed", "trigger_found": False, "n_quarantined": 0, "shift_strength": 0.0,
         "poison_score": 0.0, "model_version": 3, "versions": [1, 2, 3], "kb_flagged_ids": [], "quarantine_pending": 0}
    s.update(kw)
    return s


def test_catalogue_enforced_and_state_validated():
    st = state(verdict="POISONING_SUSPECTED", trigger_found=True, n_quarantined=40, quarantine_pending=40)
    out = rec.recommend(st, MockClient("sloppy", behaviours=["invalid_action"]))
    names = [a["action"] for a in out["actions"]]
    assert out["source"] == "llm" and "DELETE_ALL_DATA" not in names
    reasons = " ".join(r["reason"] for r in out["rejected"])
    assert "catalogue" in reasons and "does not exist" in reasons
    assert out["executed"] is False and all(a["action"] in rec.CATALOGUE for a in out["actions"])


def test_rollback_only_to_existing_version():
    v, r = rec.validate_actions([{"action": "ROLLBACK_TO_VERSION", "target": 2, "priority": 1, "justification": "x"},
                                 {"action": "ROLLBACK_TO_VERSION", "target": 9, "priority": 2, "justification": "x"}], state())
    assert [a["target"] for a in v] == [2] and r[0]["target"] == 9


def test_reference_policy_scenarios():
    assert [a["action"] for a in rec.rule_based_actions(state())] == ["NO_ACTION"]
    a = [x["action"] for x in rec.rule_based_actions(state(verdict="MIXED", trigger_found=True, n_quarantined=9, quarantine_pending=9, shift_strength=.6))]
    assert a[0] == "ROLLBACK_TO_VERSION" and "REVIEW_QUARANTINE" in a and "BLOCK_SOURCE_REVIEW" in a
    kb = [x["action"] for x in rec.rule_based_actions(state(kb_flagged_ids=["poison:x"]))]
    assert "QUARANTINE_KB_ENTRY" in kb and "REFRESH_THREAT_FEED" in kb
    assert rec.appropriateness([{"action": "NO_ACTION"}], state())["exact"]


def test_recommend_fallback_when_llm_fails():
    out = rec.recommend(state(), MockClient("f", behaviours=["fail"]))
    assert out["source"].startswith("rule-based") and out["actions"][0]["action"] == "NO_ACTION"


# --- summariser --------------------------------------------------------------------
RECORD = {"round": 2, "n": 1200, "verdict": "MIXED", "meaning": "m", "shift_strength": 0.8, "poison_score": 0.6, "n_quarantined": 90,
          "n_accepted": 1110, "n_rescued": 14, "ti_supported": 5, "ti_contradicted": 3, "ti_inconclusive": 1192, "update_status": "rejected",
          "update_reason": "r", "model_version": 3, "val_f1_before": .9, "val_f1_after": .8, "trigger_found": True,
          "trigger_features": [], "shifted_features": [], "audit": []}


def test_summary_fact_checked():
    ok = sm.summarise(RECORD, MockClient("m"))
    assert ok["source"] == "llm" and ok["factuality"] == 1.0
    bad = sm.summarise(RECORD, MockClient("h", behaviours=["hallucinate_facts"]))
    assert bad["source"].startswith("template") and any("not in the record" in p or "contradict" in p for p in bad["problems"])
    assert "90" in bad["summary"]                        # fallback is built from the record only


def test_check_summary_catches_wrong_verdict():
    chk = sm.check_summary({"summary": "Round 2: the verdict was STABLE.", "key_facts": [], "review_items": []}, RECORD)
    assert chk["factuality"] < 1
