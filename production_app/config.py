#config.py Load application settings, such as model path, logging level, environment, test size, and random seed.


"""Project Configuration file for the application."""

from logging import config
import os
from  pathlib import Path
from dataclasses import dataclass 
from dotenv import load_dotenv



@dataclass(frozen=True)
class Config:
    model_path : Path
    logging_level :str
    environment : str
    test_size : float
    random_state : int


def load_config() -> Config:
    """Load configuration from enviroment variables and return a config object."""
    load_dotenv()

    model_path = Path(os.getenv("model_path", "production_app/Model/LogisticRegression_model.joblib"))
    logging_level = os.getenv("logging_level", "INFO").upper()
    environment = os.getenv("environment", "production")
    test_size = float(os.getenv("test_size", 0.2))
    random_state = int(os.getenv("random_state", 42))
    return Config(
        model_path=model_path,
        logging_level=logging_level,
        environment=environment,
        test_size=test_size,
        random_state=random_state
    )



settings = load_config()
print(f"Configuration loaded: {settings}")
