from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "salary_model.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"

st.set_page_config(
    page_title="Salary Predictor",
    page_icon="💼",
    layout="centered",
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python train_model.py` first."
        )
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        import json
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}

st.title("Salary Predictor")
st.write(
    "Estimate a salary from years of experience using a "
    "Linear Regression model."
)
st.caption("Educational project — predictions are estimates, not salary guarantees.")

try:
    model = load_model()
except Exception as exc:
    st.error(str(exc))
    st.stop()

metrics = load_metrics()
min_exp = float(metrics.get("training_experience_min", 1.2))
max_exp = float(metrics.get("training_experience_max", 10.6))

experience = st.number_input(
    "Years of experience",
    min_value=0.0,
    max_value=50.0,
    value=1.0,
    step=0.5,
)

if experience < min_exp or experience > max_exp:
    st.warning(
        f"The training data covers approximately {min_exp:.1f} to "
        f"{max_exp:.1f} years. This prediction is outside that range "
        "and may be less reliable."
    )

if st.button("Predict salary", type="primary", use_container_width=True):
    input_df = pd.DataFrame({"YearsExperience": [experience]})
    prediction = float(model.predict(input_df)[0])
    st.success(f"Estimated salary: ₹{prediction:,.0f}")
    st.caption("Actual salaries vary with role, location, industry, skills and market conditions.")

with st.expander("Model information"):
    st.write("**Algorithm:** Linear Regression")
    if metrics:
        st.write(f"**Dataset rows:** {metrics.get('dataset_rows', 'Not available')}")
        st.write(f"**Test R²:** {metrics.get('r2', 0):.3f}")
        st.write(f"**Test MAE:** ₹{metrics.get('mae', 0):,.2f}")
        st.write(
            f"**Training range:** {min_exp:.1f}–{max_exp:.1f} years"
        )
