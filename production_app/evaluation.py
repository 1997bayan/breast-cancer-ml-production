# evaluation.py Calculate and report classification metrics (e.g., accuracy, precision, recall, F1 or a confusion matrix).

"""Project Evaluation file for the application."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline


def evaluate_model(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate the model using the test data and return a dictionary of metrics."""
    y_pred = pipeline.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, pos_label=0),
        "recall": recall_score(y_test, y_pred, pos_label=0),
        "f1_score": f1_score(y_test, y_pred, pos_label=0),
        "confusion_matrix": confusion_matrix(
            y_test, y_pred
        ).tolist(),  # Convert to list for JSON serialization
    }
    return metrics
