"""Streamlit dashboard; scoring stays in the business layer."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_loader import load_telco_data
from src.explainability import global_feature_importance
from src.feature_engineering import engineer_features
from src.retention_engine import predict_customer

st.set_page_config(page_title="Churn Retention Engine", page_icon="📉", layout="wide")
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH, META_PATH = ROOT / "models/churn_model.joblib", ROOT / "models/model_metadata.json"

@st.cache_data
def scored_customers():
    df = load_telco_data(ROOT / "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    results = [predict_customer(r.to_dict(), MODEL_PATH) for _, r in df.iterrows()]
    return df, pd.DataFrame(results)

if not MODEL_PATH.exists():
    st.error("No model artifact found. Run `python -m src.train` first."); st.stop()
data, scores = scored_customers()
metadata = json.loads(META_PATH.read_text())
page = st.sidebar.radio("Navigate", ["Overview", "Customer Risk Scoring", "Customer Segmentation", "Customer Table", "Model Insights"])
if page == "Overview":
    st.title("Customer Churn Prediction & Retention Engine")
    cols = st.columns(5)
    for col, (label, value) in zip(cols, [("Customers", len(scores)), ("High risk", int((scores.risk_segment == "High").sum())), ("Medium risk", int((scores.risk_segment == "Medium").sum())), ("Low risk", int((scores.risk_segment == "Low").sum())), ("Avg. probability", f"{scores.churn_probability.mean():.1%}")]): col.metric(label, value)
    st.bar_chart(scores.risk_segment.value_counts())
elif page == "Customer Risk Scoring":
    st.title("Score a customer")
    with st.form("predict"):
        customer = {"customerID": st.text_input("Customer ID", "NEW-001"), "tenure": st.number_input("Tenure (months)", 0, 100, 6), "MonthlyCharges": st.number_input("Monthly charges", 0.0, 300.0, 85.0), "TotalCharges": st.number_input("Total charges", 0.0, 30000.0, 510.0), "Contract": st.selectbox("Contract", ["Month-to-month", "One year", "Two year"]), "PaymentMethod": st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]), "InternetService": st.selectbox("Internet service", ["Fiber optic", "DSL", "No"]), "TechSupport": st.selectbox("Tech support", ["No", "Yes", "No internet service"]), "PaperlessBilling": st.selectbox("Paperless billing", ["Yes", "No"]), "PhoneService": "Yes", "MultipleLines": "No", "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "StreamingTV": "No", "StreamingMovies": "No"}
        submitted = st.form_submit_button("Predict Churn")
    if submitted:
        result = predict_customer(customer, MODEL_PATH)
        st.metric("Churn probability", f"{result['churn_probability']:.1%}")
        st.subheader(f"{result['risk_segment']} risk · predicted churn: {'Yes' if result['predicted_churn'] else 'No'}")
        st.write(result["recommendation"]); st.caption("Signals: " + result["risk_explanation"])
elif page == "Customer Segmentation":
    st.title("Risk segmentation"); st.bar_chart(scores.risk_segment.value_counts())
elif page == "Customer Table":
    st.title("Customer portfolio")
    selected = st.multiselect("Risk filter", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
    query = st.text_input("Search customer ID")
    view = scores[scores.risk_segment.isin(selected)]
    if query: view = view[view.customer_id.str.contains(query, case=False, na=False)]
    st.dataframe(view, use_container_width=True, hide_index=True)
else:
    st.title("Model insights"); st.json(metadata["test_metrics"])
    st.caption(f"Selected threshold: {metadata['selected_threshold']:.2f}. Importance is association, not causation.")
    st.bar_chart(global_feature_importance(joblib.load(MODEL_PATH)).set_index("feature"))
    table_path = ROOT / "data/processed/threshold_performance.csv"
    if table_path.exists(): st.line_chart(pd.read_csv(table_path).set_index("threshold")[["precision", "recall", "f1"]])
