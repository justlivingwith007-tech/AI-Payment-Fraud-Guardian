"""HTTP interface to the saved fraud model."""

import logging
import math

from fastapi import FastAPI, HTTPException

from api.schemas import PredictionResponse, Transaction
from src.predict import load_model, predict_transaction
from src.preprocess import FEATURES

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Payment Fraud Guardian",
    version="1.0.0",
    description="Educational fraud risk scoring; not for live payment decisions.",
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


@app.post("/predict", response_model=PredictionResponse)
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
