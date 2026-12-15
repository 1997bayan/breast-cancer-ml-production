# model_service.py  Save the fitted model/pipeline with joblib;
#  load the artifact later and predict without retraining.

import logging
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def save_model(pipeline: Pipeline, path_model: Path) -> None:
    """ "save the fitted model/pipeline to a file using joblib."""
    path_model.parent.mkdir(
        parents=True, exist_ok=True
    )  # Create parent directories if they don't exist
    joblib.dump(pipeline, path_model)


def load_model(path_model: Path) -> Pipeline:
    """Load the fitted model/pipeline from a file using joblib"""
    try:

        model = joblib.load(path_model)
    except FileExistsError:
        logger.error("Model file not found %s", path_model)
        raise

    return model


def predict(model: Pipeline, X) -> list:
    """Make predictions using the fitted model/pipeline."""
    try:
        predictions = model.predict(X)
    except ValueError as e:
        logger.error("Invalid input features %s", e)
        raise
    return predictions.tolist()  # Convert numpy array to list for JSON serialization


# def predict_Single (model: Pipeline, X) -> dict:
#     """Make predictions using the fitted model/pipeline."""
#     try:
#         predictions = model.predict(X)
#         predicted_class =int(predictions[0])
#         labels =  {0: "malignant", 1: "benign"}

#         return {
#             "predicted_class": predicted_class,
#             "class_label": labels[predicted_class]
#         }

#     except ValueError as e:
#         logger.error("Invalid input features %s", e)
#         raise
