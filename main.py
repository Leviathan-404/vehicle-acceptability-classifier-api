import logging
import joblib
import pandas as pd

from src.schemas import Carfeatures, PredictionResponse
from src.predicting import load_model, prepare_input, predict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.pipeline = load_model()
        app.state.model_loaded = app.state.pipeline is not None
        logger.info("Model loaded into app.state: %s", app.state.model_loaded)
    except Exception as exc:
        app.state.pipeline = None
        app.state.model_loaded = False
        logger.exception("Failed to load model during startup: %s", exc)

    yield

    app.state.pipeline = None
    app.state.model_loaded = False
    logger.info("Cleaned up app.state")


app = FastAPI(title="Car Evaluation Prediction API", lifespan=lifespan)


@app.get("/health")
async def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model_loaded", False),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_car(features: Carfeatures, request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=503, detail="Model is not available. Please try again later."
        )
    try:
        df = prepare_input(features.model_dump())
        result = predict(pipeline, df)
    except Exception as exc:
        logger.exception("Inference error: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating the prediction.",
        ) from exc

    return PredictionResponse(prediction=result["label"])
