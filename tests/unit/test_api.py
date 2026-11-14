from fastapi.testclient import TestClient

from researchmind.api.app import app

client = TestClient(app)


def test_health_and_strategies():
    assert client.get("/health").json()["status"] == "ok"
    assert "hierarchical" in client.get("/strategies").json()


def test_bad_strategy_and_missing_run():
    assert client.post("/runs", json={"question": "q", "strategy": "nope"}).status_code == 422
    assert client.get("/runs/unknown").status_code == 404
