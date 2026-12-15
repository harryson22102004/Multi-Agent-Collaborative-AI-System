from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_run_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = client.post("/run", json={"task": "Build a simple API"})
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]

def test_run_rejects_too_short_task():
    response = client.post("/run", json={"task": "no"})
    assert response.status_code == 422
