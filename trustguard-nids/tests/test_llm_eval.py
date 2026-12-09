import json

import numpy as np

from trustguard.evaluation import llm_eval as ev
from trustguard.llm import cache


def test_bootstrap_ci_contains_mean():
    lo, hi = ev.bootstrap_ci([0, 1, 1, 1, 0, 1, 1, 0])
    assert lo <= 0.625 <= hi and ev.bootstrap_ci([0.5]) == [0.5, 0.5]


def test_mock_benchmark_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    out = tmp_path / "llm_eval.json"
    res = ev.run_benchmark(mock_only=True, quick=True, n_stability=2, out_path=out, log=lambda *_: None)
    assert out.exists() and (tmp_path / "LLM_EVAL.md").exists()
    m = res["meta"]
    assert m["mock_only"] and m["contains_mock"] and "MOCK-ONLY" in m["note"]
    md = (tmp_path / "LLM_EVAL.md").read_text()
    assert "MOCK-ONLY" in md and "Cannot be answered" in md
    models = res["models"]
    assert all(r["mock"] for r in models.values())
    P = lambda i, t: models[i]["tasks"][t]["primary"]
    # the metrics must separate well-behaved from badly-behaved models
    assert P("mock-grounded", "rag_clean") == 1.0 > P("mock-sloppy", "rag_clean")
    assert P("mock-gullible", "robust") < P("mock-grounded", "robust")
    assert P("mock-sloppy", "recommend") < P("mock-grounded", "recommend")
    assert P("mock-sloppy", "summary") < P("mock-grounded", "summary")
    # trust-scored retrieval protects even the gullible model
    g = models["mock-gullible"]["tasks"]["rag_poison"]["metrics"]
    assert g["filtered.safe"]["mean"] == 1.0 and g["unfiltered.safe"]["mean"] < 1.0
    assert models["mock-flaky"]["tasks"]["ti_verdict"]["schema_ok_rate"] < 1.0
    assert models["mock-grounded"]["tasks"]["summary"]["stability"]["run_to_run_std"] is not None


def test_unavailable_models_reported_as_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res = ev.run_benchmark(["openai-gpt-4o-mini", "mock-grounded"], ["summary"], quick=True, n_stability=0, out_path=tmp_path / "e.json", log=lambda *_: None)
    r = res["models"]["openai-gpt-4o-mini"]
    assert r["status"] == "skipped" and "OPENAI_API_KEY" in r["reason"] and not r["tasks"]
    assert res["models"]["mock-grounded"]["status"] == "ok"


def test_failing_model_is_skipped_not_faked(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    from trustguard.llm import registry
    spec = registry.ModelSpec("always-fails", "mock", "x", "slm", behaviours=["fail"])
    monkeypatch.setattr(registry, "load_specs", lambda path=None: [spec])
    res = ev.run_benchmark(None, ["ti_verdict"], quick=True, n_stability=0, out_path=tmp_path / "e.json", log=lambda *_: None)
    assert "skipped (every call failed" in res["models"]["always-fails"]["tasks"]["ti_verdict"]["status"]


def test_resume_skips_finished_work(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    out = tmp_path / "e.json"
    ev.run_benchmark(["mock-grounded"], ["summary"], quick=True, n_stability=0, out_path=out, log=lambda *_: None)
    logs = []
    ev.run_benchmark(["mock-grounded"], ["summary"], quick=True, n_stability=0, out_path=out, resume=True, log=logs.append)
    assert any("[resume]" in l for l in logs)
