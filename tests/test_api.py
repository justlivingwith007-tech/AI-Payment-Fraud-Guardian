import json
import logging

from fastapi.testclient import TestClient

from api.main import app
from src.preprocess import FEATURES

client = TestClient(
    app,
    headers={"X-API-Key": "test-only-api-key"},
)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_missing_features_return_422():
    assert client.post("/predict", json={"Amount": 5}).status_code == 422


def test_negative_amount_returns_422():
    payload = {f: 0.0 for f in FEATURES}
    payload["Amount"] = -10
    assert client.post("/predict", json=payload).status_code == 422


def test_valid_request(monkeypatch):
    monkeypatch.setattr(
        "api.main.predict_transaction",
        lambda features: {
            "fraud_probability": 0.7,
            "is_flagged": True,
            "threshold": 0.5,
            "risk_level": "high",
            "model_name": "test",
        },
    )
    response = client.post("/predict", json={f: 0.0 for f in FEATURES})
    assert response.status_code == 200
    assert response.json()["is_flagged"] is True


def test_ready_with_valid_model(monkeypatch):
    """A valid model should return HTTP 200."""

    class DummyPipeline:
        def predict_proba(self, data):
            return [[0.8, 0.2]]

    artifact = {
        "pipeline": DummyPipeline(),
        "features": FEATURES,
        "threshold": 0.5,
        "model_name": "test_random_forest",
    }

    monkeypatch.setattr(
        "api.main.load_model",
        lambda: artifact,
    )

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model_name": "test_random_forest",
    }


def test_ready_with_missing_model(monkeypatch):
    """A missing model should return HTTP 503."""

    def missing_model():
        raise FileNotFoundError("internal/model/path")

    monkeypatch.setattr(
        "api.main.load_model",
        missing_model,
    )

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == "Fraud model is not ready"
    assert "internal/model/path" not in response.text


def test_ready_with_invalid_artifact(monkeypatch):
    """An invalid model artifact should return HTTP 503."""

    monkeypatch.setattr(
        "api.main.load_model",
        lambda: {"model_name": "broken_model"},
    )

    response = client.get("/ready")

    assert response.status_code == 503


def test_unexpected_prediction_failure(monkeypatch, caplog):
    """Unexpected model failures must return a safe error."""

    secret = "PRIVATE_TRANSACTION_REFERENCE_XYZ"

    def failing_prediction(features):
        raise RuntimeError(secret)

    monkeypatch.setattr(
        "api.main.predict_transaction",
        failing_prediction,
    )

    payload = {feature: 0.0 for feature in FEATURES}

    response = client.post("/predict", json=payload)

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction could not be completed"

    assert secret not in response.text
    assert secret not in caplog.text
    assert "RuntimeError" in caplog.text


def test_prediction_value_error_does_not_leak_details(monkeypatch, caplog):
    secret = "PRIVATE_INTERNAL_MODEL_INFORMATION"

    def failing_prediction(features):
        raise ValueError(secret)

    monkeypatch.setattr(
        "api.main.predict_transaction",
        failing_prediction,
    )

    payload = {feature: 0.0 for feature in FEATURES}

    response = client.post("/predict", json=payload)

    assert response.status_code == 500
    assert response.json()["detail"] == ("Prediction could not be completed")
    assert secret not in response.text
    assert secret not in caplog.text
    assert "ValueError" in caplog.text


def test_request_has_id_and_structured_log(caplog):
    with caplog.at_level(logging.INFO, logger="api.main"):
        response = client.get("/health")

    assert response.status_code == 200

    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 32

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "api.main" and record.getMessage().startswith("{")
    ]

    assert events, "Expected a structured request log"

    event = events[-1]

    assert event["event"] == "http_request_completed"
    assert event["request_id"] == request_id
    assert event["method"] == "GET"
    assert event["path"] == "/health"
    assert event["status_code"] == 200
    assert event["duration_ms"] >= 0


def test_request_logging_does_not_expose_sensitive_data(caplog):
    secret_body = "PRIVATE_PAYMENT_INFORMATION_123"
    secret_query = "PRIVATE_QUERY_TOKEN_456"

    with caplog.at_level(logging.INFO, logger="api.main"):
        response = client.post(
            f"/predict?token={secret_query}",
            json={"Amount": secret_body},
        )

    assert response.status_code == 422

    assert secret_body not in caplog.text
    assert secret_query not in caplog.text

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "api.main" and record.getMessage().startswith("{")
    ]

    assert events
    assert events[-1]["status_code"] == 422
    assert events[-1]["path"] == "/predict"


def test_predict_rejects_missing_api_key(monkeypatch):
    monkeypatch.setenv(
        "FRAUD_API_KEY",
        "unit-test-secret-key",
    )

    def should_not_predict(features):
        raise AssertionError("Unauthorised request reached the model")

    monkeypatch.setattr(
        "api.main.predict_transaction",
        should_not_predict,
    )

    payload = {feature: 0.0 for feature in FEATURES}

    unauthenticated_client = TestClient(app)

    response = unauthenticated_client.post(
        "/predict",
        json=payload,
    )

    assert response.status_code == 401
    assert response.json()["detail"] == ("Invalid or missing API key")


def test_predict_rejects_invalid_api_key(monkeypatch):
    monkeypatch.setenv(
        "FRAUD_API_KEY",
        "unit-test-secret-key",
    )

    def should_not_predict(features):
        raise AssertionError("Unauthorised request reached the model")

    monkeypatch.setattr(
        "api.main.predict_transaction",
        should_not_predict,
    )

    payload = {feature: 0.0 for feature in FEATURES}

    unauthenticated_client = TestClient(app)

    response = unauthenticated_client.post(
        "/predict",
        json=payload,
        headers={"X-API-Key": "incorrect-key"},
    )

    assert response.status_code == 401
    assert "unit-test-secret-key" not in response.text


def test_predict_rejects_unconfigured_api_key(monkeypatch):
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)

    def should_not_predict(features):
        raise AssertionError("Prediction must not run")

    monkeypatch.setattr(
        "api.main.predict_transaction",
        should_not_predict,
    )

    payload = {feature: 0.0 for feature in FEATURES}

    response = client.post("/predict", json=payload)

    assert response.status_code == 503
    assert response.json()["detail"] == ("API authentication is not configured")
