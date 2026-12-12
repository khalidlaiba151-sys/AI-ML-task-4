import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="wide")

@st.cache_resource
def load():
    art = joblib.load("models/final_model.joblib")
    res = json.load(open("models/all_results.json"))
    return art, res

@st.cache_data
def load_df():
    return pd.read_csv("data/heart_clean.csv")

art, res = load()
df = load_df()
MODEL_FILES = {"Logistic Regression": "logistic_regression", "Random Forest": "random_forest",
               "Gradient Boosting": "gradient_boosting", "SVM": "svm", "KNN": "knn"}

st.sidebar.title("❤️ Heart Risk App")
page = st.sidebar.radio("Navigate", ["🔮 Prediction", "📊 Data Visualization", "📈 Model Performance", "ℹ️ About"])
st.sidebar.caption("Educational project - not a medical diagnosis.")

# ------------------------------------------------------------------ PREDICTION
if page == "🔮 Prediction":
    st.title("Heart Disease Risk Prediction")
    choice = st.selectbox("Model", [f"{art['name']} (best)"] + [m for m in MODEL_FILES if m != art["name"]])
    name = art["name"] if "(best)" in choice else choice
    model = art["model"] if name == art["name"] else joblib.load(f"models/{MODEL_FILES[name]}.joblib")

    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 20, 90, 54)
        sex = c1.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x else "Female")
        cp = c1.selectbox("Chest pain type", [0, 1, 2, 3], format_func=lambda x:
                          ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"][x])
        trestbps = c2.number_input("Resting blood pressure (mm Hg)", 80, 220, 130)
        chol = c2.number_input("Cholesterol (mg/dl)", 100, 600, 245)
        fbs = c2.selectbox("Fasting blood sugar > 120 mg/dl", [0, 1], format_func=lambda x: "Yes" if x else "No")
        restecg = c3.selectbox("Resting ECG", [0, 1, 2], format_func=lambda x:
                               ["Normal", "ST-T abnormality", "LV hypertrophy"][x])
        thalach = c3.number_input("Max heart rate achieved", 60, 220, 150)
        exang = c3.selectbox("Exercise-induced angina", [0, 1], format_func=lambda x: "Yes" if x else "No")
        c4, c5, c6 = st.columns(3)
        oldpeak = c4.number_input("ST depression (oldpeak)", 0.0, 7.0, 1.0, step=0.1)
        slope = c5.selectbox("Slope of peak exercise ST", [0, 1, 2], index=1, format_func=lambda x:
                             ["Upsloping", "Flat", "Downsloping"][x])
        ca = c6.selectbox("Major vessels coloured (0-4)", [0, 1, 2, 3, 4])
        thal = st.selectbox("Thalassemia", [0, 1, 2, 3], index=2, format_func=lambda x:
                            ["Unknown", "Fixed defect", "Normal", "Reversible defect"][x])
        go = st.form_submit_button("🔍 Predict", width="stretch")

    if go:
        row = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs,
                                 restecg=restecg, thalach=thalach, exang=exang, oldpeak=oldpeak,
                                 slope=slope, ca=ca, thal=thal)])
        row["chol_age_ratio"] = row["chol"] / row["age"]
        row["hr_reserve_pct"] = row["thalach"] / (220 - row["age"])
        row = row[art["features"]]
        p = float(model.predict_proba(row)[0, 1])
        st.divider()
        a, b = st.columns([1, 1])
        with a:
            if p >= 0.5:
                st.error(f"### ⚠️ Higher risk of heart disease\nProbability: **{p:.1%}**")
            else:
                st.success(f"### ✅ Lower risk of heart disease\nProbability: **{p:.1%}**")
            st.progress(p)
            st.caption(f"Model used: {name}. Please consult a doctor for a real diagnosis.")
        with b:
            fi = res["feature_importance"]
            top = list(fi.items())[:8]
            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.barh([t[0].split("__")[-1] for t in top][::-1], [t[1] for t in top][::-1], color="#e5484d")
            ax.set_title(f"Top features ({res['best_model']})"); fig.tight_layout()
            st.pyplot(fig)

        notes = []
        if trestbps >= 140: notes.append("Resting blood pressure is in the high range.")
        if chol >= 240: notes.append("Cholesterol is above 240 mg/dl (high).")
        if exang: notes.append("Exercise-induced angina is a known risk indicator.")
        if oldpeak >= 2: notes.append("ST depression of 2 or more is associated with higher risk.")
        if thalach / (220 - age) < 0.7: notes.append("Max heart rate is low relative to age-predicted maximum.")
        st.subheader("What stood out")
        for n in notes or ["No individual input is in a clearly high-risk range."]:
            st.write("•", n)

# ------------------------------------------------------------------ VISUALIZATION
elif page == "📊 Data Visualization":
    st.title("Data Visualization")
    st.write(f"Cleaned dataset: **{len(df)} rows**, {df.shape[1]} columns "
             f"(duplicates removed, outliers capped).")
    t1, t2, t3, t4 = st.tabs(["Target", "Distributions", "Correlation", "Data"])
    with t1:
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.countplot(x="target", data=df, ax=ax, palette=["#4c9", "#e5484d"])
        ax.set_xticklabels(["No disease", "Disease"]); st.pyplot(fig)
    with t2:
        col = st.selectbox("Feature", ["age", "trestbps", "chol", "thalach", "oldpeak"])
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.histplot(data=df, x=col, hue="target", kde=True, ax=ax, palette=["#4c9", "#e5484d"])
        st.pyplot(fig)
    with t3:
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                    annot_kws={"size": 7})
        st.pyplot(fig)
    with t4:
        st.dataframe(df, width="stretch")

# ------------------------------------------------------------------ PERFORMANCE
elif page == "📈 Model Performance":
    st.title("Model Performance")
    st.success(f"Selected model: **{res['best_model']}** (highest cross-validated accuracy after tuning)")
    st.subheader("Before tuning")
    st.dataframe(pd.DataFrame(res["before"]).T.round(3), width="stretch")
    st.subheader("After tuning (GridSearchCV / RandomizedSearchCV)")
    st.dataframe(pd.DataFrame(res["after"]).T.round(3), width="stretch")
    st.subheader("Best hyperparameters")
    st.json(res["best_params"])
    c1, c2 = st.columns(2)
    c1.image("assets/confusion_matrix.png")
    c2.image("assets/roc_curves.png")

else:
    st.title("About")
    st.markdown("""
**Pipeline:** load data → remove duplicates → cap outliers (IQR) → feature engineering
(`chol_age_ratio`, `hr_reserve_pct`) → impute + scale + one-hot encode → train 5 models →
tune → save best with Joblib → Streamlit UI.

**Dataset:** Heart disease (Cleveland-style, 303 records, 13 clinical features).

**Disclaimer:** educational project, not medical advice.
""")
