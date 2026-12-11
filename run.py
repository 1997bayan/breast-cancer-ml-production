from production_app.main import main,run_model
from production_app.data import load_dataset

if __name__ == "__main__":
    #main()
    features , target = load_dataset()
    predictions = run_model (features)
    