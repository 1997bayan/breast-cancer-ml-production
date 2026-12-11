# data.py Load the selected dataset,
# separate features/labels, and prepare the train/test split.


import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_dataset() -> tuple:
    """Load the breat cancer dataset and return features and targets"""
    data = load_breast_cancer()
    features = pd.DataFrame(data.data, columns=data.feature_names)

    targets = pd.Series(data.target, name="target")

    return features, targets


def split_dataset(
    features: pd.DataFrame, targets: pd.Series, test_size: float, random_state: int
) -> tuple:
    x_train, x_test, y_train, y_test = train_test_split(
        features, targets, test_size=test_size, random_state=random_state
    )
    return x_train, x_test, y_train, y_test
