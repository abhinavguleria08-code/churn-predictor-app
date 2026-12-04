from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")

DATA_PATH = Path(__file__).with_name("customer_churn.csv")
EXPECTED = ["age", "tenure_months", "contract", "internet_type", "monthly_charges", "support_calls", "churn"]


@st.cache_data
def load_and_prepare(path: str, modified: float):
    data = pd.read_csv(path)
    missing = sorted(set(EXPECTED) - set(data.columns))
    if missing:
        raise ValueError("CSV mein ye required columns nahi hain: " + ", ".join(missing))
    data = data[EXPECTED].drop_duplicates().copy()
    data["monthly_charges"] = pd.to_numeric(
        data["monthly_charges"].astype(str).str.replace("₹", "", regex=False).str.strip(), errors="coerce"
    )
    data["age"] = pd.to_numeric(data["age"], errors="coerce")
    data["tenure_months"] = pd.to_numeric(data["tenure_months"], errors="coerce")
    data["support_calls"] = pd.to_numeric(data["support_calls"], errors="coerce")
    data.loc[data["age"] > 100, "age"] = None
    for col in ["age", "tenure_months", "monthly_charges", "support_calls"]:
        data[col] = data[col].fillna(data[col].median())
    data["contract"] = data["contract"].astype(str).str.strip().str.lower().replace({"month to month": "month-to-month"})
    data["internet_type"] = data["internet_type"].astype(str).str.strip().str.capitalize().replace({"Fibre": "Fiber", "Dsl": "DSL"})
    data["churn"] = data["churn"].astype(str).str.strip().str.capitalize()
    data["contract"] = data["contract"].map({"month-to-month": 0, "one year": 1, "two year": 2})
    data = data.dropna(subset=["contract", "churn"])
    data["contract"] = data["contract"].astype(int)
    features = pd.get_dummies(data.drop(columns="churn"), columns=["internet_type"], dtype=int)
    for col in ["internet_type_Cable", "internet_type_DSL", "internet_type_Fiber"]:
        if col not in features:
            features[col] = 0
    features = features[["age", "tenure_months", "contract", "monthly_charges", "support_calls",
                         "internet_type_Cable", "internet_type_DSL", "internet_type_Fiber"]]
    return data, features, data["churn"]


@st.cache_resource
def train_model(path: str, modified: float):
    data, features, target = load_and_prepare(path, modified)
    if target.nunique() < 2 or len(data) < 5:
        raise ValueError("Model train karne ke liye kam se kam 5 rows aur dono churn classes (Yes/No) chahiye.")
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    model = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
    model.fit(X_train, y_train)
    test_accuracy = accuracy_score(y_test, model.predict(X_test))
    return data, features.columns.tolist(), model, len(X_train), len(X_test), test_accuracy


st.title("Customer Churn Predictor")
st.caption("Random Forest model trained on your customer churn dataset")

if not DATA_PATH.exists():
    st.error("customer_churn.csv nahi mili. CSV ko app.py ke same folder mein rakhein.")
    st.stop()

try:
    data, feature_names, model, train_rows, test_rows, test_accuracy = train_model(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Dataset ya model mein issue: {exc}")
    st.stop()

summary = st.columns(4)
summary[0].metric("Customers in dataset", f"{len(data):,}")
summary[1].metric("Test accuracy", f"{test_accuracy:.1%}")
summary[2].metric("Training rows", f"{train_rows:,}")
summary[3].metric("Test rows", f"{test_rows:,}")

st.divider()
left, right = st.columns([1, 1.2], gap="large")

with left:
    st.subheader("Check a customer")
    with st.form("prediction_form"):
        age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12, step=1)
        contract_label = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        monthly_charges = st.number_input("Monthly charges (₹)", min_value=0.0, value=1000.0, step=50.0)
        support_calls = st.number_input("Support calls", min_value=0, max_value=50, value=1, step=1)
        internet_type = st.selectbox("Internet type", ["Cable", "DSL", "Fiber"])
        submitted = st.form_submit_button("Predict churn", type="primary", use_container_width=True)

with right:
    st.subheader("Prediction")
    if submitted:
        row = {"age": age, "tenure_months": tenure,
               "contract": {"Month-to-month": 0, "One year": 1, "Two year": 2}[contract_label],
               "monthly_charges": monthly_charges, "support_calls": support_calls,
               "internet_type_Cable": int(internet_type == "Cable"),
               "internet_type_DSL": int(internet_type == "DSL"),
               "internet_type_Fiber": int(internet_type == "Fiber")}
        customer = pd.DataFrame([row], columns=feature_names)
        prediction = str(model.predict(customer)[0])
        probabilities = model.predict_proba(customer)[0]
        class_probabilities = dict(zip(model.classes_, probabilities))
        churn_probability = float(class_probabilities.get("Yes", 0.0))
        if prediction == "Yes":
            st.warning("Higher churn risk: model predicts this customer may leave.")
        else:
            st.success("Lower churn risk: model predicts this customer will stay.")
        st.metric("Estimated churn probability", f"{churn_probability:.1%}")
        st.progress(churn_probability)
        st.caption("Probability is a model estimate, not a guarantee.")
    else:
        st.info("Customer details bharein aur prediction button dabayein.")

st.divider()
with st.expander("What influences the model?"):
    importance = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
    st.bar_chart(importance)
    st.caption("Feature importance shows how much each field contributed to the model's decisions.")

with st.expander("About this model"):
    st.write("The app follows the preprocessing and Random Forest setup from your notebook: duplicate removal, missing-value handling, category cleanup, one-hot encoding, and a stratified 80/20 split. The model is trained when the app starts.")
