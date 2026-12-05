import pytest
from fastapi.testclient import TestClient

from ttc import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="run the pipeline first to train a model")


@pytest.fixture(scope="module")
def client():
    from api.main import app

    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_probability(client):
    r = client.post("/predict", json={"line": "YU", "station": "BLOOR-YONGE", "timestamp": "2025-01-15T08:15:00",
                                      "delay_code": "MUATC", "temp_c": -15, "is_snow": True})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability_long_delay"] <= 1
    assert isinstance(body["is_long_delay"], bool)


def test_predict_validates_line(client):
    r = client.post("/predict", json={"line": "XX", "station": "UNION", "timestamp": "2025-01-15T08:15:00"})
    assert r.status_code == 422


def test_metrics_and_stats(client):
    m = client.get("/metrics").json()
    assert len(m["cv_results"]) == 4 and {"f1_mean", "roc_auc_mean"} <= m["cv_results"][0].keys()
    s = client.get("/stats").json()
    assert len(s["by_hour"]) > 0 and len(s["by_line"]) > 0


def test_dashboard_served(client):
    assert "TTC" in client.get("/").text
