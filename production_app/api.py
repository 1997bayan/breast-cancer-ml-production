import logging

import pandas as pd
from fastapi import FastAPI, HTTPException

from production_app.config import load_config
from production_app.logging_config import configure_logging
from production_app.model_service import load_model, predict
from production_app.schema import ModelResponse, PredictionRequest

logger = logging.getLogger(__name__)

Config = load_config()
logger.info("Setting loaded")

configure_logging(Config.logging_level)

# the app
app = FastAPI()

# GET /health: Return a meaningful JSON status and distinguish a healthy service from a service that cannot
# load its


@app.get("/health")
def health() -> dict:
    """Check if model is available"""
    try:
        load_model(Config.model_path)
        logger.info("Health check passed.")

    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model is not available.")
    return {"status": "healthy"}


# POST /predict: Accept one observation using Task 01 features; return the predicted class and a readable
# class label as JSON.


@app.post("/predict")
def Predict(features: PredictionRequest) -> ModelResponse:

    data = features.model_dump(
        by_alias=True
    )  # by_alias =>Use the alias name instead of the Python field name.
    ## Use original dataset column names.
    features_Df = pd.DataFrame([data])
    try:
        model = load_model(Config.model_path)
        labels = {0: "malignant", 1: "benign"}

        predications = predict(model, features_Df)
        predication_class = predications[0]
        class_label = labels[predication_class]
        logger.info("Prediction completed successfully.")

    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not found")

    return ModelResponse(predicted_class=predication_class, class_label=class_label)
