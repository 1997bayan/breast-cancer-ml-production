# model_service.py  Save the fitted model/pipeline with joblib;
#  load the artifact later and predict without retraining.

from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


def save_model(pipeline: Pipeline, path_model: Path) -> None:
    """ "save the fitted model/pipeline to a file using joblib."""
    path_model.parent.mkdir(
        parents=True, exist_ok=True
    )  # Create parent directories if they don't exist
    joblib.dump(pipeline, path_model)


def load_model(path_model: Path) -> Pipeline:
    """Load the fitted model/pipeline from a file using joblib"""

    if not path_model.exists():
        raise FileNotFoundError("Model file not found")

    model = joblib.load(path_model)
    return model


def predict(model: Pipeline, X) -> list:
    """Make predictions using the fitted model/pipeline."""
    predictions = model.predict(X)
    return predictions.tolist()  # Convert numpy array to list for JSON serialization
