import pytest
from fastapi.testclient import TestClient

from tests.conftest import requires_model

pytestmark = requires_model


@pytest.fixture(scope="module")
def client():
    from api.main import app

    with TestClient(app) as c:  # triggers lifespan -> model loaded once
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info(client):
    r = client.get("/info")
    assert r.status_code == 200
    assert "threshold" in r.json()


def test_predict_profanity(client):
    r = client.post("/predict", json={"text": "มึงนี่โง่จริงๆ"})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "มึงนี่โง่จริงๆ"
    assert body["label"] == 1
    assert body["category"] == "profanity"
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_polite(client):
    body = client.post("/predict", json={"text": "ขอบคุณมากครับ"}).json()
    assert body["label"] == 0
    assert body["category"] == "polite"


def test_predict_response_has_probabilities(client):
    body = client.post("/predict", json={"text": "สวัสดีครับ"}).json()
    assert {"profanity_probability", "polite_probability", "needs_review", "threshold"} <= set(body)


def test_predict_blank_text_rejected(client):
    assert client.post("/predict", json={"text": "   "}).status_code == 422
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_predict_missing_field_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_predict_batch(client):
    r = client.post("/predict/batch", json={"texts": ["สวัสดีครับ", "ไอ้สัส"]})
    assert r.status_code == 200
    results = r.json()["results"]
    assert [x["label"] for x in results] == [0, 1]


def test_model_loaded_once(client):
    from api.main import app

    first = app.state.predictor
    client.post("/predict", json={"text": "สวัสดี"})
    client.post("/predict", json={"text": "สวัสดี"})
    assert app.state.predictor is first
