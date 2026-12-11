from production_app.data import load_dataset
from production_app.main import run_model

if __name__ == "__main__":
    # main()
    features, target = load_dataset()
    predictions = run_model(features)
