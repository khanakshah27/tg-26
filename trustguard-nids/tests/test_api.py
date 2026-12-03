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
