import time

import pytest
from fastapi.testclient import TestClient

from trustguard.api.server import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        for _ in range(180):
            if c.get("/api/status").json()["ready"]:
                break
            time.sleep(1)
        yield c


def test_index_and_static(client):
    assert "TrustGuard" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_readonly_endpoints(client):
    for p in ["/api/status", "/api/kb", "/api/versions", "/api/audit", "/api/quarantine", "/api/kb/search?q=port+scan"]:
        assert client.get(p).status_code == 200, p


def test_monitor_and_alert(client):
    r = client.post("/api/monitor/sample", json={"n": 8, "attack_share": 0.5, "drift": 0.0}).json()
    assert len(r["rows"]) == 8
    a = client.get("/api/monitor/alert/0").json()
    assert "explanation" in a and "validation" in a


def test_kb_poison_and_reset(client):
    assert client.post("/api/kb/poison", json={"n_per_kind": 1}).status_code == 200
    kb = client.get("/api/kb").json()
    assert kb["poisoned"] and kb["summary"]["excluded"] >= 4
    client.post("/api/kb/reset")
    assert not client.get("/api/kb").json()["poisoned"]


# ---------------------------------------------------------------- GenAI / XAI / red-team routes
def test_alert_has_xai_and_grounded_explanation(client):
    client.post("/api/monitor/sample", json={"n": 10, "attack_share": 0.6, "drift": 0.0})
    for i in range(10):
        a = client.get(f"/api/monitor/alert/{i}").json()
        if a["family"] != "Benign":
            break
    assert a["xai"]["detector"]["top_factors"] and a["xai"]["ti_validator"]["phase"] == "ti_validator"
    assert a["explanation"]["llm"]["mock"] is True          # default model is the offline mock, labelled as such


def test_llm_models_never_expose_keys(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-123")
    r = client.get("/api/llm/models")
    assert r.status_code == 200 and "sk-test-secret-123" not in r.text
    assert any(m["mock"] for m in r.json()["models"])
    assert client.post("/api/llm/select", json={"id": "nope"}).status_code == 404
    assert client.post("/api/llm/select", json={"id": "mock-skeptic"}).json()["active"] == "mock-skeptic"
    assert client.get("/api/status").json()["llm"]["mock"] is True
    client.post("/api/llm/select", json={"id": "mock-grounded"})


def test_round_returns_assistant_and_agent_trace(client):
    r = client.post("/api/lab/step", json={"drift": 0.0, "poison": "backdoor", "rate": 0.2}).json()
    a = r["assistant"]
    assert a["summary"]["summary"] and a["recommendations"]["executed"] is False
    assert len(a["messages"]) >= 7 and all(m["explanation"] for m in a["messages"])
    assert client.get("/api/llm/assistant").json()["summary"]["summary"]
    g = client.post("/api/llm/assistant/regenerate").json()
    assert g["llm"]["mock"] is True
    assert any("→" in e["event"] for e in client.get("/api/audit").json()["events"])


def test_xai_routes(client):
    g = client.get("/api/xai/global").json()
    assert abs(sum(r["importance"] for r in g["importance"]) - 1) < 1e-6
    kb = client.get("/api/kb").json()["items"][0]
    assert client.get(f"/api/xai/trust/{kb['id']}").json()["phase"] == "trust"
    assert client.get("/api/xai/trust/does-not-exist").status_code == 404
    assert client.get("/api/xai/quality").status_code in (200, 404)
    e = client.get("/api/eval/llm")
    assert e.status_code == 200 and "meta" in e.json()


def test_redteam_mock_flow_and_feed(client):
    st = client.get("/api/redteam/status").json()
    assert st["mock_lab"]["mock"] and st["campaigns"]
    r = client.post("/api/redteam/run", json={"campaign_id": "scan-sweep", "n": 120}).json()
    assert r["mock"] and "MOCK" in r["banner"] and r["by_label"] == {"PortScan": 120, "Benign": 120}
    assert client.post("/api/redteam/run", json={"campaign_id": "run-arbitrary-module"}).status_code == 404
    f = client.post("/api/redteam/feed", json={"poison": "flip", "rate": 0.2}).json()
    assert f["data_source"]["mock"] is True and f["protected"]["verdict"]


def test_redteam_import_is_guarded(client, tmp_path, monkeypatch):
    from trustguard.api import server
    monkeypatch.setattr(server, "CAPTURES", tmp_path)
    monkeypatch.setattr(server.guardrails, "AUDIT_PATH", tmp_path / "audit.jsonl")
    monkeypatch.delenv("TRUSTGUARD_REDTEAM_I_OWN_THESE_TARGETS", raising=False)
    from trustguard.redteam.mock import MockLab
    MockLab().run("scan-sweep", 10).drop(columns=["source"]).to_csv(tmp_path / "cap.csv", index=False)
    r = client.post("/api/redteam/import", json={"file": "cap.csv"})
    assert r.status_code == 403 and "guardrails" in r.json()["detail"]
    assert client.post("/api/redteam/import", json={"file": "../../etc/passwd"}).status_code == 404
