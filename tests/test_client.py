from fastapi.testclient import TestClient
from main import app


def test_get_health():
    with TestClient(app) as client:

        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_health_model_not_loaded(monkeypatch):
    monkeypatch.setattr("main.load_model", lambda *args, **kwargs: None)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": False}


def test_predict_success():
    payload = {
        "buying": "low",
        "maint": "low",
        "doors": "4",
        "persons": "4",
        "lug_boot": "small",
        "safety": "low",
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], str)


def test_predict_model_not_loaded(monkeypatch):
    monkeypatch.setattr("main.load_model", lambda *args, **kwargs: None)
    payload = {
        "buying": "low",
        "maint": "low",
        "doors": "4",
        "persons": "4",
        "lug_boot": "small",
        "safety": "low",
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 503


def test_predict_invalid_input():
    invalid_payload = {
        "buying": "low",
        "maint": "low",
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=invalid_payload)

    assert response.status_code == 422
