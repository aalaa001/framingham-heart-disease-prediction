from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
THRESHOLD = 0.5

st.set_page_config(page_title="Heart disease score", layout="centered")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #f5f8f7; }
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] {
        color: #243b37;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 980px;
        padding-top: 3.25rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 { color: #183b3a; }
    .hero { margin: 0 0 1.5rem; }
    .hero-title {
        color: #183b3a;
        font-size: 2.2rem;
        font-weight: 650;
        letter-spacing: -.035em;
        line-height: 1.15;
        margin: 0;
    }
    .hero-copy { color: #60716d; margin-top: .5rem; }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #fff;
        border-color: #e1e9e6;
        border-radius: 14px;
    }
    [data-testid="stMetric"] {
        background: #f4f8f6;
        border: 1px solid #e2ebe7;
        border-radius: 12px;
        padding: .8rem 1rem;
    }
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background: #fff;
        color: #243b37;
        border-color: #d8e3df;
    }
    [data-testid="stFormSubmitButton"] button {
        background: #28675e;
        border: 1px solid #28675e;
        border-radius: 9px;
        color: #fff !important;
        font-weight: 600;
        min-height: 2.8rem;
    }
    [data-testid="stFormSubmitButton"] button * { color: #fff !important; }
    [data-testid="stFormSubmitButton"] button:hover {
        background: #1f554d;
        border-color: #1f554d;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading saved models…")
def load_models():
    paths = {
        "Paper MLP": MODEL_DIR / "paper_mlp.keras",
        "Baseline": MODEL_DIR / "baseline_mlp.keras",
    }
    preprocessing_path = MODEL_DIR / "preprocessing.joblib"
    missing = [path.name for path in [*paths.values(), preprocessing_path] if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing)
            + ". Run the final cell in notebooks/framingham_mlp_final.ipynb."
        )

    models = {name: tf.keras.models.load_model(path, compile=False) for name, path in paths.items()}
    return models, joblib.load(preprocessing_path)


def predict(values, model, preprocessing):
    columns = preprocessing["feature_columns"]
    row = pd.DataFrame([values]).reindex(columns=columns)
    continuous = preprocessing["continuous_columns"]
    categorical = preprocessing["categorical_columns"]

    row[continuous] = preprocessing["continuous_imputer"].transform(row[continuous])
    row[categorical] = preprocessing["categorical_imputer"].transform(row[categorical])
    for column, (lower, upper) in preprocessing["bounds"].items():
        row[column] = row[column].clip(lower, upper)

    scaled = preprocessing["scaler"].transform(row[columns])
    return float(model.predict(scaled, verbose=0)[0, 0])


def yes_no(label, default):
    return st.radio(label, ["No", "Yes"], index=int(default), horizontal=True)


st.markdown(
    """
    <div class="hero">
        <div class="hero-title">Heart disease score</div>
        <div class="hero-copy">Enter patient details to get a score from either MLP model.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

models, preprocessing = load_models()
defaults = dict(zip(
    preprocessing["continuous_columns"],
    preprocessing["continuous_imputer"].statistics_,
))
defaults.update(zip(
    preprocessing["categorical_columns"],
    preprocessing["categorical_imputer"].statistics_,
))

with st.form("patient_values"):
    selected_model = st.radio("Model", list(models), horizontal=True)

    with st.container(border=True):
        st.markdown("**Demographics**")
        sex_col, age_col, education_col = st.columns(3, gap="large")
        with sex_col:
            sex = st.radio("Sex", ["Female", "Male"], index=int(defaults["male"]), horizontal=True)
        with age_col:
            age = st.number_input("Age (years)", 20, 100, value=int(defaults["age"]), step=1)
        with education_col:
            education = st.selectbox("Education", [1, 2, 3, 4], index=int(defaults["education"]) - 1)
            st.caption("Coded 1 to 4 in the dataset.")

    with st.container(border=True):
        st.markdown("**Habits and history**")
        left, right = st.columns(2, gap="large")
        with left:
            smoker = yes_no("Current smoker", defaults["currentSmoker"])
            cigarettes = st.number_input("Cigarettes per day", 0, 70, value=int(defaults["cigsPerDay"]))
            bp_meds = yes_no("Blood pressure medication", defaults["BPMeds"])
        with right:
            stroke = yes_no("Previous stroke", defaults["prevalentStroke"])
            hypertension = yes_no("Hypertension", defaults["prevalentHyp"])
            diabetes = yes_no("Diabetes", defaults["diabetes"])

    with st.container(border=True):
        st.markdown("**Clinical measurements**")
        left, right = st.columns(2, gap="large")
        with left:
            cholesterol = st.number_input("Total cholesterol (mg/dL)", 80, 600, value=int(defaults["totChol"]))
            systolic_bp = st.number_input("Systolic blood pressure (mmHg)", 60, 300, value=int(defaults["sysBP"]))
            diastolic_bp = st.number_input("Diastolic blood pressure (mmHg)", 30, 200, value=int(defaults["diaBP"]))
        with right:
            bmi = st.number_input("BMI (kg/m2)", 10.0, 80.0, value=float(defaults["BMI"]), step=0.1, format="%.1f")
            heart_rate = st.number_input("Heart rate (bpm)", 30, 220, value=int(defaults["heartRate"]))
            glucose = st.number_input("Glucose (mg/dL)", 30, 500, value=int(defaults["glucose"]))

    submitted = st.form_submit_button("Compute score")

if submitted:
    values = {
        "male": int(sex == "Male"),
        "age": age,
        "education": education,
        "currentSmoker": int(smoker == "Yes"),
        "cigsPerDay": cigarettes,
        "BPMeds": int(bp_meds == "Yes"),
        "prevalentStroke": int(stroke == "Yes"),
        "prevalentHyp": int(hypertension == "Yes"),
        "diabetes": int(diabetes == "Yes"),
        "totChol": cholesterol,
        "sysBP": systolic_bp,
        "diaBP": diastolic_bp,
        "BMI": bmi,
        "heartRate": heart_rate,
        "glucose": glucose,
    }
    score = predict(values, models[selected_model], preprocessing)

    with st.container(border=True):
        st.write(f"Model: {selected_model}")
        score_col, class_col = st.columns([1, 1.4], gap="large")
        with score_col:
            st.metric("Model score", f"{score * 100:.1f}%")
        with class_col:
            label = "Yes" if score >= THRESHOLD else "No"
            st.metric("Predicted class · TenYearCHD", label)
            st.caption(f"Decision threshold: {THRESHOLD:.2f}")
