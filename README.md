# Salary Predictor

A small machine-learning project that estimates salary from years of experience using **Linear Regression** and a **Streamlit** web interface.

> This is an educational demonstration based on a small sample dataset. It is not a compensation benchmark and should not be used for hiring, payroll, or financial decisions.

## Features

- Predict an estimated salary from years of experience.
- Train and evaluate a Linear Regression model.
- Select model hyperparameters using `GridSearchCV`.
- Display evaluation metrics in the app.
- Warn users when an input is outside the experience range represented in the training split.

## Project structure

```text
salary-predictor/
├── app.py
├── train_model.py
├── requirements.txt
├── data/
│   └── Salary_dataset.csv
├── models/
│   ├── salary_model.pkl
│   └── metrics.json
└── tests/
    └── test_model.py
```

## Setup

Python 3.10–3.13 is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the model

```bash
python train_model.py
```

This reads `data/Salary_dataset.csv`, performs a reproducible train/test split, runs 5-fold cross-validation over a small parameter grid, saves the best estimator to `models/salary_model.pkl`, and writes metrics to `models/metrics.json`.

## Run the Streamlit app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit.

## Model and dataset

- **Input feature:** `YearsExperience`
- **Target:** `Salary`
- **Algorithm:** `LinearRegression`
- **Rows in supplied dataset:** 30
- **Evaluation:** MAE, MSE, RMSE and R² on a held-out test split.
- **Model artifact:** `models/salary_model.pkl`

The dataset is small, so test metrics can vary with the split and should not be interpreted as evidence of real-world predictive accuracy. Predictions outside the dataset's experience range are extrapolations and may be unreliable.

## Tests

Install pytest if it is not already installed:

```bash
pip install pytest
pytest -q
```

## Reproducibility note

The saved scikit-learn model was regenerated with scikit-learn **1.8.0**. The matching version is pinned in `requirements.txt`. Pickled model files should only be loaded from trusted sources.

## Privacy

The uploaded archive included a personal-looking PDF named `Abbu result.pdf`. It has intentionally been left out of this GitHub-ready package and is excluded by `.gitignore`. Review all project data before publishing a public repository.

## License

No license is included. Add a license only after deciding how you want others to use this project.
