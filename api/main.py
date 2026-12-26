"""HTTP interface to the saved fraud model."""

import hmac
import json
import logging
import math
import os
from time import perf_counter
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import APIKeyHeader

from api.schemas import PredictionResponse, Transaction
from src.predict import load_model, predict_transaction
from src.preprocess import FEATURES

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Payment Fraud Guardian",
    version="1.0.0",
    description="Educational fraud risk scoring; not for live payment decisions.",
)


@app.middleware("http")
async def log_http_requests(request: Request, call_next):
    request_id = uuid4().hex
    start_time = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)

        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    finally:
        duration_ms = round(
            (perf_counter() - start_time) * 1000,
            2,
        )

        logger.info(
            json.dumps(
                {
                    "event": "http_request_completed",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                }
            )
        )


@app.get("/health")
def health():
    """Check whether the API is running."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Check whether the fraud model is ready."""
    try:
        artifact = load_model()

        if not isinstance(artifact, dict):
            raise ValueError("Invalid model artifact")

        if artifact.get("features") != FEATURES:
            raise ValueError("Model feature mismatch")

        pipeline = artifact.get("pipeline")
        if not callable(getattr(pipeline, "predict_proba", None)):
            raise ValueError("Invalid prediction pipeline")

        threshold = float(artifact["threshold"])
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")

        model_name = artifact["model_name"]
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("Invalid model name")

    except Exception as exc:
        logger.exception("Model readiness check failed")
        raise HTTPException(
            status_code=503,
            detail="Fraud model is not ready",
        ) from exc

    return {
        "status": "ready",
        "model_name": model_name,
    }


api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)


def require_api_key(
    provided_key: str | None = Depends(api_key_header),
) -> None:
    configured_key = os.getenv("FRAUD_API_KEY")

    if not configured_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured",
        )

    if not provided_key or not hmac.compare_digest(provided_key, configured_key):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
        )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Depends(require_api_key)],
)
def predict(transaction: Transaction):
    try:
        return predict_transaction(transaction.model_dump())

    except FileNotFoundError as exc:
        logger.error("Model file unavailable during prediction")
        raise HTTPException(
            status_code=503,
            detail="Fraud model is unavailable",
        ) from exc

    except Exception as exc:
        logger.error(
            "Unexpected prediction failure: %s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed",
        ) from exc
