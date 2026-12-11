#preprocessing.py Define reusable preprocessing steps; ensure learned transformations are fitted only on training data.

"""Preprocessing module for the application """

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression



def create_preprocessing_pipeline() -> Pipeline:
    """Create a preprocessing pipeline for the application."""
    pipeline = Pipeline(
        steps =[ 
            ('scaler' , StandardScaler()),
            ('LogisticRegression_model' , LogisticRegression())
        ]
    )
    return pipeline


