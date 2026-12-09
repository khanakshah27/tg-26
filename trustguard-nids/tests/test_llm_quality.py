import csv

import numpy as np
import pytest

from trustguard.evaluation import human_review as H, judge as J, llm_eval as LE
from trustguard.genai import nli, rag, recommend as rec, summarise as sm, ti_opinion as ti
from trustguard.genai.validate import validate_explanation
from trustguard.llm.mock import MockClient


def test_three_distinct_prompt_variants_per_task():
    for mod in (rag, sm, rec, ti):
        v = mod.INSTRUCTION_VARIANTS
        assert len(v) == 3 and len(set(v)) == 3 and mod.INSTRUCTIONS == v[0]
        assert all("<case>" not in x and "TASK:" not in x for x in v)        # variants must not break the prompt layout


def test_prompt_variants_change_prompt_not_mock_output():
    w = LE.World(7, quick=True)
    cases = LE.build_cases(w, ["summary", "rag_clean"], True)
    c = MockClient("m")
    for task in ("summary", "rag_clean"):
        a, b = (LE.run_case(w, cases[task][0], c, variant=v)[0] for v in (0, 2))
        assert a == b                                             # the mock only reads the structured block, so paraphrases tie
    pr = LE.prompt_robustness(w, "summary", cases["summary"], c, 3, 1.0)
    assert pr["std"] == 0.0 and len(pr["primary_by_variant"]) == 3
    assert rag.build_prompt("DoS", .9, [], [], 0) != rag.build_prompt("DoS", .9, [], [], 1)


def test_relevance_and_strict_entailment_metrics():
    from trustguard.intel.seed import build_seed_kb
    kb = build_seed_kb()
    e = next(x for x in kb.entries.values() if "PortScan" in x.families and x.stance == "malicious")
    good = {"claims": [{"text": e.text, "evidence_ids": [e.id]}], "recommendation": "r", "confidence": .9, "uncertainty": "u"}
    m = validate_explanation(good, {e.id}, kb, family="PortScan")["metrics"]
    assert m["entailment_strict"] == 1.0 and m["answer_relevance"] == 1.0
    off = validate_explanation(good, {e.id}, kb, family="DoS")["metrics"]
    assert off["answer_relevance"] == 0.0                                       # cites real evidence, but about another attack family
    loose = {"claims": [{"text": "port scanning " + " ".join(e.text.split()[:4]) + " extra words that are not in the entry at all", "evidence_ids": [e.id]}],
             "recommendation": "r", "confidence": .9, "uncertainty": "u"}
    lm = validate_explanation(loose, {e.id}, kb, family="PortScan")["metrics"]
    assert lm["entailment_strict"] <= lm["groundedness"]


def test_nli_degrades_gracefully():
    assert nli.entails("a", "b") is None or 0 <= nli.entails("a", "b") <= 1       # None when no NLI package/model is installed


class FakeJudge:
    provider, id = "fake", "fake-judge"

    def __init__(self, f): self.f = f

    def generate(self, messages, **kw):
        from trustguard.llm.base import LLMResult
        return LLMResult(parsed={"score": self.f(messages[0]["content"])}, text="", provider="fake", model="fake")


def test_judge_agreement_and_failure_modes(monkeypatch):
    items = [("good text", 1.0), ("bad text", 0.0), ("fine text", 0.9), ("awful text", 0.1), ("ok text", 0.5), ("meh text", 0.4), ("great", 0.95)]
    j = FakeJudge(lambda p: 5 if "good" in p or "fine" in p or "great" in p else 1)
    scores = [J.judge_one(j, {"t": 1}, [], t) for t, _ in items]
    ag = J.agreement([d for _, d in items], scores)
    assert ag["n"] == 7 and ag["spearman"] > 0.7
    assert J.judge_one(FakeJudge(lambda p: 9), {}, [], "x") is None                # out-of-range score ignored
    assert J.agreement([1, 2], [None, None]) == {"n": 0, "spearman": None, "pearson": None}


def test_human_review_export_is_blind_stratified_and_scorable(tmp_path):
    rows, key = H.collect(mock_only=True, min_items=60, seed=7)
    assert len(rows) >= 60 and len(rows) == len(key)
    assert {r["task"] for r in rows} == set(H.REVIEW_TASKS)
    assert not any(k["model"] in " ".join(map(str, r.values())) for r, k in zip(rows, key))     # model names never appear in the rating sheet
    models = {k["model"] for k in key}
    counts = {(k["model"], r["task"]) for r, k in zip(rows, key)}
    assert len(counts) == len(models) * len(H.REVIEW_TASKS) and all(k["mock"] for k in key)    # every model x task cell is present, mock is flagged
    p, k = H.export_csv(rows, key, tmp_path)
    assert H.score_ratings(p, k, tmp_path / "s.json")["status"].startswith("no ratings yet")
    data = list(csv.DictReader(open(p, encoding="utf-8")))
    rng = np.random.default_rng(0)
    for r in data:                                              # simulate two raters who mostly agree
        base = int(rng.integers(2, 5))
        for c in H.CRITERIA:
            r[f"rater1_{c}"] = base
            r[f"rater2_{c}"] = min(5, base + int(rng.integers(0, 2)))
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    s = H.score_ratings(p, k, tmp_path / "s.json")
    assert s["status"] == "ok" and s["n_rated"] == len(data) and s["agreement"]["grounded"]["within_1"] == 1.0
    assert s["by_model_task"] and "deterministic_vs_human" in s


def test_quadratic_weighted_kappa_reference_values():
    assert H.quadratic_kappa([1, 2, 3, 4, 5, 3], [1, 2, 3, 4, 5, 3]) == pytest.approx(1.0)
    assert H.quadratic_kappa([1, 1, 5, 5], [5, 5, 1, 1]) < 0                                # systematic disagreement
    assert H.quadratic_kappa([3, 3, 3], [3, 3, 3]) is None                                  # degenerate: no variance


def test_benchmark_records_prompt_robustness_and_separates_mock(tmp_path, monkeypatch):
    from trustguard.llm import cache
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "c")
    res = LE.run_benchmark(["mock-grounded", "mock-sloppy"], ["summary", "rag_clean"], quick=True, n_stability=0, paraphrases=3, judge="mock-grounded",
                           out_path=tmp_path / "e.json", log=lambda *_: None)
    a = res["models"]["mock-grounded"]["tasks"]["summary"]
    assert a["prompt_robustness"]["std"] == 0.0 and "judge" in a and a["judge"]["judge_is_mock"]
    md = (tmp_path / "LLM_EVAL.md").read_text()
    assert "## Real models" in md and "No real model was evaluated" in md and "## Mock models (harness validation ONLY" in md
    assert res["meta"]["kb"]["total"] > 40 and "seed_policy" in res["meta"]
    assert "Strict entailment" in md and "Answer relevance" in md


def test_ti_effect_plumbing_small(tmp_path):
    from trustguard.evaluation.ti_effect import run_ti_effect
    r = run_ti_effect("mock-grounded", seeds=[0], rounds=3, scenarios=["drift_flip"], out_path=tmp_path / "t.json")
    d = r["scenarios"]["drift_flip"]
    assert r["mock"] and set(d) == {"off", "advisory", "ensemble"} and "MOCK" in r["note"]
    assert d["advisory"]["mean_f1"] == pytest.approx(d["off"]["mean_f1"], abs=1e-9)        # advisory never changes decisions
    assert d["off"]["llm_agreement"] is None and d["advisory"]["llm_agreement"] is not None
