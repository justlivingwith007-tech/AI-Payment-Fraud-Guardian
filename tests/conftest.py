import pytest


@pytest.fixture(autouse=True)
def configure_test_api_key(monkeypatch):
    monkeypatch.setenv(
        "FRAUD_API_KEY",
        "test-only-api-key",
    )
