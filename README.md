# Breast Cancer Classification — From Notebook to Production Python

## 1. Project Overview

This project demonstrates how to transform a machine learning experiment from a Jupyter notebook into a modular, reproducible Python application. It uses Logistic Regression to classify breast tumors as malignant or benign.

The main goal is to practice production Python engineering by separating responsibilities, managing dependencies and configuration, using logging, and saving a fitted machine learning pipeline for prediction without retraining.

## 2. Dataset

The Breast Cancer Wisconsin (Diagnostic) dataset is available directly through scikit-learn using `load_breast_cancer()`.

- Number of samples: 569
- Number of numerical features: 30
- Target classes: `0` = Malignant, `1` = Benign
- Training samples: 455 (80% approximately)
- Testing samples: 114 (20% approximately)
- Random state: 42

The features describe characteristics of cell nuclei, including radius, texture, perimeter, and area. The dataset is loaded directly from scikit-learn, so no external dataset download is required.

## 3. Machine Learning Pipeline

The project was developed in two stages. First, the dataset and machine learning steps were explored in a Jupyter notebook. Then the reusable logic was separated into Python modules so that the application could run independently of the notebook.

The training workflow is:

```text
Load and inspect data (exploration)
    -> Split into training and testing sets
    -> Create a scikit-learn Pipeline
    -> Fit StandardScaler and Logistic Regression on training data
    -> Evaluate on the test set
    -> Save the fitted pipeline with joblib
```

The prediction workflow is:

```text
Load the saved pipeline -> Provide input features -> Generate predictions
```

The pipeline combines `StandardScaler` and `LogisticRegression`. The scaler is fitted only on the training data. The same fitted preprocessing is automatically applied to test data and prediction inputs, preventing leakage from fitting preprocessing on the test set.

## 4. Model Selection

Logistic Regression and K-Nearest Neighbors (KNN) were compared during the notebook experiments. Logistic Regression was selected because it achieved better cross-validation accuracy and malignant-class recall in these experiments. It is also a straightforward and interpretable baseline for binary classification.

Recall for the malignant class is particularly important because it measures how many actual malignant cases the model correctly identifies.

## 5. Evaluation Results

The fitted Logistic Regression pipeline achieved the following results on the held-out test set:

| Metric | Score |
| --- | ---: |
| Accuracy | 97.37% |
| Precision (malignant) | 97.62% |
| Recall (malignant) | 95.35% |
| F1-score (malignant) | 96.47% |

Precision, recall, and F1-score use `pos_label=0` because malignant is encoded as class 0 in this dataset.

### Confusion Matrix

| Actual / Predicted | Malignant (0) | Benign (1) |
| --- | ---: | ---: |
| Malignant (0) | 41 | 2 |
| Benign (1) | 1 | 70 |

The model correctly classified 111 out of 114 test samples. Two malignant samples were incorrectly classified as benign, and one benign sample was incorrectly classified as malignant.

These results are from a small educational dataset and do not establish clinical validity. This project is not intended for medical diagnosis.

## 6. Project Structure

The intended submission structure is:

```text
Task_1/
├── notebooks/
│   └── 01_exploration.ipynb
├── production_app/
│   ├── __init__.py
│   ├── config.py
│   ├── logging_config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── evaluation.py
│   ├── model_service.py
│   └── main.py
├── models/
├── run.py
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

| Module | Responsibility |
| --- | --- |
| `config.py` | Loads application settings from environment variables. |
| `logging_config.py` | Configures application logging. |
| `data.py` | Loads the dataset and splits features and targets into training and testing sets. |
| `preprocessing.py` | Creates the preprocessing and classification pipeline. |
| `training.py` | Fits the pipeline on training data. |
| `evaluation.py` | Calculates classification metrics and the confusion matrix. |
| `model_service.py` | Saves, loads, and uses the fitted pipeline for prediction. |
| `main.py` | Coordinates the training and prediction workflows. |
| `run.py` | Provides the application entry point. |

## 7. Installation and Setup

### Prerequisites

- Python (a version compatible with `pyproject.toml`)
- uv
- Git
- VS Code (recommended)

### Step 1: Clone the Repository

After cloning the project repository, open a terminal in its root directory, where `pyproject.toml` and `run.py` are located.

### Step 2: Install Dependencies

```bash
uv sync
```

This creates the virtual environment and installs the dependencies using the project configuration and lock file. The main libraries include scikit-learn, pandas, joblib, python-dotenv, matplotlib, and ipykernel.

### Step 3: Configure Environment Variables

Copy the example environment file into a local `.env` file (macOS/Linux):

```bash
cp .env.example .env
```

Example configuration:

```dotenv
model_path=models/production_logistic_regression_model.joblib
logging_level=INFO
environment=production
test_size=0.2
random_state=42
```

| Variable | Purpose |
| --- | --- |
| `model_path` | Location of the saved fitted pipeline. |
| `logging_level` | Controls the logging verbosity. |
| `environment` | Application environment. |
| `test_size` | Proportion of the dataset reserved for testing. |
| `random_state` | Makes the train/test split reproducible. |

The local `.env` file should not be committed to Git. Safe example values belong in `.env.example`.

## 8. Running the Application

Run the commands from the project root directory.

### Training

In the current implementation, the entry point is configured by choosing which workflow to call in `run.py`. To train the model, use:

```python
from production_app.main import main

if __name__ == "__main__":
    main()
```

Run:

```bash
uv run python run.py
```

The application loads the data, splits it, fits the pipeline, evaluates the model, and saves the fitted pipeline at:

```text
models/production_logistic_regression_model.joblib
```

### Prediction Without Retraining

After training once, configure `run.py` to call the prediction workflow:

```python
from production_app.main import run_model
from production_app.data import load_dataset

if __name__ == "__main__":
    features, target = load_dataset()
    predictions = run_model(features)
```

Run:

```bash
uv run python run.py
```

The application loads the saved pipeline and generates predictions without calling the training function. Input features must match the feature columns used during training.

The example uses the built-in dataset to demonstrate inference. These predictions are not an independent test-set evaluation; the held-out evaluation results are reported separately above.

## 9. Logging and Reproducibility

Python's `logging` module is used to report workflow events, including dataset loading, evaluation results, model saving, model loading, and predictions.

The project uses `uv`, `pyproject.toml`, and `uv.lock` to manage dependencies. The train/test split uses a fixed random state, and the fitted preprocessing and model are stored together in a single joblib artifact so that prediction does not require retraining.

## 10. Code Quality

The assignment requires Ruff, Black, and pre-commit. Once these tools are installed and the pre-commit configuration is in place, the following commands can be used:

```bash
uv run ruff check .
uv run black --check .
uv run pre-commit install
uv run pre-commit run --all-files
```

## 11. Conclusion

This project demonstrates the transition from notebook experimentation to a structured Python machine learning application. Separating configuration, data processing, training, evaluation, and model services makes the code easier to maintain and reuse. Saving the complete fitted pipeline allows predictions to run independently of training.

## Assignment 02 — From Saved Model to a Validated ML API

### Overview

This assignment extends the existing breast cancer classification project developed in Assignment 01 by exposing the trained machine learning pipeline through a REST API using FastAPI.

The application reuses the saved model, fitted preprocessing pipeline, configuration, and logging infrastructure without retraining the model during API requests.

### New Components

| File | Responsibility |
|---|---|
| `production_app/api.py` | Implements FastAPI endpoints and handles HTTP responses. |
| `production_app/schema.py` | Defines Pydantic request and response schemas. |
| `production_app/model_service.py` | Reuses the existing model loading and prediction functions. |
| `production_app/logging_config.py` | Provides consistent application logging. |
| `pyproject.toml` | Defines project dependencies. |
| `uv.lock` | Locks dependency versions for reproducibility. |

### API Architecture

```mermaid
flowchart TD
    A[Client HTTP Request] --> B[FastAPI Endpoint]
    B --> C[Pydantic Input Validation]
    C --> D[Python Dictionary]
    D --> E[Pandas DataFrame]
    E --> F[Saved ML Pipeline]
    F --> G[Model Prediction]
    G --> H[Class Label Mapping]
    H --> I[Pydantic Response Validation]
    I --> J[JSON Response]
```

### Installation

Clone the repository:

```bash
git clone https://github.com/1997bayan/breast-cancer-ml-production.git
cd breast-cancer-ml-production
```

Install the project dependencies:

```bash
uv sync
```

Configure the environment using the existing project configuration and `.env.example`.

### Prepare the Model

The API requires the trained model artifact from Assignment 01.

If the saved model is unavailable, run the existing training entry point:

```bash
uv run python run.py
```

Ensure that the generated model artifact is available at the configured model path before starting the API.

### Run the API

```bash
uv run uvicorn production_app.api:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

To stop the application, press `Ctrl+C` in the terminal.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks whether the saved model is available and can be loaded. |
| POST | `/predict` | Accepts one observation and returns its predicted class and readable label. |

### GET /health

Successful response — HTTP 200:

```json
{
  "status": "healthy"
}
```

Unavailable model — HTTP 503:

```json
{
  "detail": "Model is not available."
}
```

### POST /predict

The prediction endpoint accepts one observation containing all 30 numerical features from the Breast Cancer Wisconsin dataset.

#### Example Request

```json
{
  "mean radius": 17.99,
  "mean texture": 10.38,
  "mean perimeter": 122.8,
  "mean area": 1001.0,
  "mean smoothness": 0.1184,
  "mean compactness": 0.2776,
  "mean concavity": 0.3001,
  "mean concave points": 0.1471,
  "mean symmetry": 0.2419,
  "mean fractal dimension": 0.07871,
  "radius error": 1.095,
  "texture error": 0.9053,
  "perimeter error": 8.589,
  "area error": 153.4,
  "smoothness error": 0.006399,
  "compactness error": 0.04904,
  "concavity error": 0.05373,
  "concave points error": 0.01587,
  "symmetry error": 0.03003,
  "fractal dimension error": 0.006193,
  "worst radius": 25.38,
  "worst texture": 17.33,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst smoothness": 0.1622,
  "worst compactness": 0.6656,
  "worst concavity": 0.7119,
  "worst concave points": 0.2654,
  "worst symmetry": 0.4601,
  "worst fractal dimension": 0.1189
}
```

#### Successful Response — HTTP 200

```json
{
  "predicted_class": 0,
  "class_label": "malignant"
}
```

#### Class Mapping

| Predicted Class | Class Label |
|---|---|
| 0 | malignant |
| 1 | benign |

### Input Validation

Pydantic is used to validate incoming request data before model inference.

The request schema ensures that:

- All 30 required features are provided.
- Feature values can be validated as floating-point numbers.
- Negative values are rejected.
- Original dataset feature names are preserved using aliases.

Validated data is converted into a Python dictionary using `model_dump(by_alias=True)` and then into a Pandas DataFrame containing one row and 30 columns.

### Response Validation

The response schema defines two required output fields:

- `predicted_class`: Integer
- `class_label`: String

FastAPI uses the Pydantic response model to validate and serialize the prediction result.

### Error Handling

| HTTP Status | Description |
|---|---|
| 200 | Successful request |
| 422 | Missing or invalid input data |
| 503 | Saved model file is unavailable |

The application handles missing model files through controlled HTTP exceptions without exposing internal file paths or stack traces to the client.

### Logging

The existing logging configuration from Assignment 01 is reused to maintain consistent application logs.

Logged events include:

- Application configuration loading.
- Successful health checks.
- Successful predictions.
- Model-loading errors.
- Invalid model input errors.

### Manual API Testing

The API was manually tested using Swagger UI.

| Test Case | Expected Status | Result |
|---|---|---|
| Valid prediction request | 200 | Passed |
| Negative feature value | 422 | Passed |
| Missing required feature | 422 | Passed |
| Invalid numerical input | 422 | Passed |
| Healthy model | 200 | Passed |
| Missing model — health endpoint | 503 | Passed |
| Missing model — prediction endpoint | 503 | Passed |

### Code Quality

The project maintains its existing code quality tools:

- Ruff for linting and import organization.
- Black for consistent code formatting.
- Pre-commit for automated quality checks.

```bash
uv run ruff check production_app
uv run black --check production_app
uv run pre-commit run --all-files
```

### Troubleshooting

| Issue | Solution |
|---|---|
| Model not available | Verify the configured model path and saved artifact. |
| HTTP 422 | Check required feature names, data types, and numerical constraints. |
| Missing dependencies | Run `uv sync`. |
| API does not start | Verify the application module path and environment configuration. |

### Project Scope

This assignment focuses on backend model serving, input validation, response validation, logging, and software engineering practices.

No model retraining occurs during API requests. Docker deployment, cloud deployment, and new automated test suites are outside the scope of this assignment.

This project is intended for educational purposes and is not a substitute for professional medical diagnosis.
