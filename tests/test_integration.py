"""Integration tests for the fraud prediction API."""

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from api.main import app
from src.preprocess import FEATURES

client = TestClient(
    app,
    headers={"X-API-Key": "test-only-api-key"},
)


def test_real_prediction_pipeline(monkeypatch):
    """Test real scikit-learn inference through FastAPI."""

    training_data = pd.DataFrame(
        [
            {feature: 0.0 for feature in FEATURES},
            {feature: 1.0 for feature in FEATURES},
        ]
    )

    model = DummyClassifier(strategy="prior")
    model.fit(training_data, [0, 1])

    artifact = {
        "pipeline": model,
        "features": FEATURES,
        "threshold": 0.4,
        "model_name": "integration_test_model",
    }

    monkeypatch.setattr(
        "src.predict.load_model",
        lambda: artifact,
    )

    payload = {feature: 0.0 for feature in FEATURES}
    payload["Amount"] = 100.0

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["fraud_probability"] == 0.5
    assert result["threshold"] == 0.4
    assert result["is_flagged"] is True
    assert result["model_name"] == "integration_test_model"


def test_prediction_missing_model_returns_503(monkeypatch):
    """Verify safe error handling when the model is missing."""

    def missing_model():
        raise FileNotFoundError("private/internal/model/path")

    monkeypatch.setattr(
        "src.predict.load_model",
        missing_model,
    )

    payload = {feature: 0.0 for feature in FEATURES}

    response = client.post("/predict", json=payload)

    assert response.status_code == 503
    assert response.json()["detail"] == "Fraud model is unavailable"
    assert "private/internal/model/path" not in response.text


def test_prediction_rejects_extra_features():
    """Reject requests containing unexpected transaction fields."""

    payload = {feature: 0.0 for feature in FEATURES}
    payload["unexpected_feature"] = 123

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
