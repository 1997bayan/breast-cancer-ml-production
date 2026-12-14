# main.py Orchestrate the workflow by calling the other modules; keep implementation details out of this file.

import logging

import pandas as pd

from production_app.config import load_config
from production_app.data import load_dataset, split_dataset
from production_app.evaluation import evaluate_model
from production_app.logging_config import configure_logging
from production_app.model_service import load_model, predict, save_model
from production_app.preprocessing import create_preprocessing_pipeline
from production_app.training import train_model

logger = logging.getLogger(__name__)


def main():

    # load configuration
    configuration = load_config()
    # configure logging
    configure_logging(configuration.logging_level)
    logger.info(f"Configuration loaded: {configuration}")

    logger.info("Logging configured.")
    # _______
    # Load load_dataset
    features, targets = load_dataset()
    logger.info("Dataset loaded.")

    # Split the dataset into train and test sets
    x_train, x_test, y_train, y_test = split_dataset(
        features,
        targets,
        test_size=configuration.test_size,
        random_state=configuration.random_state,
    )
    logger.info("Dataset split into train and test sets.")

    # create_preprocessing_pipeline
    pipline = create_preprocessing_pipeline()

    # train
    trained_model = train_model(pipline, x_train, y_train)

    # evaluation
    scores = evaluate_model(trained_model, x_test, y_test)
    logger.info(f" evaluation scores :{scores}")

    # save model
    save_model(trained_model, configuration.model_path)
    logger.info("Model saved successfully.")


def run_model(features: pd.DataFrame) -> list:
    """
    Load the saved model and make predictions
    without retraining.

    Args:
        features (pd.DataFrame): Input features matching
            the training feature columns.

    Returns:
        list: Predicted class labels.
    """
    # Load the model
    configuration = load_config()
    configure_logging(configuration.logging_level)

    try:
        model = load_model(configuration.model_path)
    except FileNotFoundError:
        print("Model not found. Please train the model first.")
        return []

    # Make predictions on the test set
    try:
        predictions = predict(model, features)

    except ValueError as e:
        print(f"Predication failes{e}")
        return []
    logger.info(f"Sample predictions: {predictions[:5]}")
    logger.info("Predictions made on the test set.")

    return predictions
