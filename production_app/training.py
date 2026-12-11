# training.py Choose/create the model, combine with preprocessing when appropriate, and fit on training data.


"""Training module for the application."""

import pandas as pd
from sklearn.pipeline import Pipeline


def train_model(
    pipeline: Pipeline, x_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Train the model using the provided pipeline and training data."""
    pipeline.fit(x_train, y_train)
    return pipeline
