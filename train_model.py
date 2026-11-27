"""Train and evaluate the Salary Predictor model."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Salary_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "salary_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = {"YearsExperience", "Salary"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df = df[["YearsExperience", "Salary"]].dropna()
    if len(df) < 6:
        raise ValueError("At least 6 valid rows are required for 5-fold CV.")

    X = df[["YearsExperience"]]
    y = df["Salary"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    search = GridSearchCV(
        estimator=LinearRegression(),
        param_grid={
            "fit_intercept": [True, False],
            "positive": [True, False],
        },
        scoring="r2",
        cv=5,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    # Save the best estimator selected by cross-validation.
    best_model = search.best_estimator_
    predictions = best_model.predict(X_test)

    metrics = {
        "model": "LinearRegression",
        "scikit_learn_version": sklearn.__version__,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature": "YearsExperience",
        "target": "Salary",
        "best_params": search.best_params_,
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": float(mean_squared_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "training_experience_min": float(X_train["YearsExperience"].min()),
        "training_experience_max": float(X_train["YearsExperience"].max()),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Best parameters: {search.best_params_}")
    print(f"MAE:  {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"R²:   {metrics['r2']:.4f}")
    print(f"Saved model: {MODEL_PATH}")

if __name__ == "__main__":
    main()
