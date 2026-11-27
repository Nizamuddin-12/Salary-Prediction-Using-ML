from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def test_dataset_has_expected_columns():
    df = pd.read_csv(ROOT / "data" / "Salary_dataset.csv")
    assert list(df.columns) == ["YearsExperience", "Salary"]
    assert len(df) > 0

def test_model_loads_and_predicts():
    model = joblib.load(ROOT / "models" / "salary_model.pkl")
    sample = pd.DataFrame({"YearsExperience": [5.0]})
    prediction = model.predict(sample)
    assert len(prediction) == 1
    assert float(prediction[0]) > 0

def test_metrics_file_exists():
    assert (ROOT / "models" / "metrics.json").exists()
