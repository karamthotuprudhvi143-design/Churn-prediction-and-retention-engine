# Customer Churn Prediction & Retention Engine

An end-to-end, leakage-safe ML system that scores IBM Telco customers for churn, assigns an operational risk band, and returns transparent, rule-based retention actions.

```mermaid
flowchart LR
  A[IBM Telco CSV] --> B[Validation + feature engineering]
  B --> C[Train/CV pipelines]
  C --> D[XGBoost optimization]
  D --> E[Threshold selection on training validation split]
  E --> F[Untouched test evaluation + Joblib artifacts]
  F --> G[Streamlit dashboard / prediction API]
  G --> H[Risk segment + retention recommendation]
```

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train
pytest -q
streamlit run app/streamlit_app.py
```

`src.train` downloads the public IBM Telco data on first run. If network access is unavailable, download the IBM Telco Customer Churn CSV and place it at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

## Methodology

The loader validates required fields, target values, duplicates, and invalid numeric values, converting blank `TotalCharges` to missing. Feature engineering adds tenure bands, average spend, service count, month-to-month, paperless-billing, and electronic-check indicators. All transformations are inside the fitted model pipeline, so inference uses the same feature logic.

The project makes a stratified 80/20 holdout split. Logistic Regression, Random Forest, and class-weighted XGBoost are compared with stratified CV. RandomizedSearchCV tunes XGBoost on training data only. Threshold selection uses a separate split from the training set with an 80% churn-recall preference; the held-out test set is never used to tune hyperparameters or operating threshold.

Metrics are written after training to `models/model_metadata.json` and `data/processed/model_comparison.csv`; the README intentionally does not hardcode results. The dashboard reads those actual artifacts.

## Retention logic and explainability

Risk bands default to Low `<0.30`, Medium `0.30–<0.60`, High `>=0.60`. The selected decision threshold is separate, and is saved with the model. Recommendations are explicit business rules: high charges trigger a plan review; month-to-month contracts prompt term incentives; low tenure prompts onboarding; electronic checks/paperless billing prompt billing support; absent tech support triggers outreach. Model feature importance is association—not causation.

Programmatic scoring:

```python
from src.retention_engine import predict_customer
result = predict_customer(customer_dict)
```

The response contains customer ID, probability, class, risk segment, rule signals, and recommendation.

## Project layout

```text
data/raw/                 source CSV (gitignored)
data/processed/           generated comparison and threshold tables
models/                   generated Joblib artifacts and actual metrics
src/                      validation, features, preprocessing, training, evaluation, API
app/streamlit_app.py      dashboard
tests/                    unit and artifact tests
notebooks/                EDA starter notebook
```

## Resume support

- Built an end-to-end Python churn ML pipeline with data validation, feature engineering, stratified CV, model persistence, and a Streamlit interface.
- Optimized XGBoost through randomized search and an explicitly recall-oriented operating threshold, evaluated only once on an untouched holdout.
- Turned churn scores into Low/Medium/High operational segments and auditable retention actions based on billing, contract, tenure, and support signals.

## Suggested GitHub description

Production-style customer churn prediction and retention engine: leakage-safe XGBoost workflow, recall-aware thresholding, explainable risk scoring, and Streamlit operations dashboard.

## Interview summary

“I built the model as an operational decision system, not only a classifier. I isolated the test set, fit all transformations inside pipelines, tuned XGBoost using stratified CV, and selected the decision threshold on training-only validation to favor churner recall. The product layer separates probability-based risk segmentation from the class threshold and provides transparent rule-based next actions.”

## Interview questions

1. **Why separate segmentation from classification?** A probability band supports queueing and intervention intensity; the class threshold supports a binary operational decision.
2. **How did you prevent leakage?** The test set is split before fitting, preprocessing is pipeline-contained, and search sees training folds only.
3. **Why optimize a threshold?** A 0.5 default does not represent the cost of missing a likely churner.
4. **How is imbalance handled?** Class weighting/`scale_pos_weight` is used, without oversampling the test set.
5. **Why use stratification?** It preserves churn prevalence in holdout and CV folds.
6. **What happens to blank TotalCharges?** They become missing numeric values and are imputed inside the training-fitted pipeline.
7. **How are recommendations generated?** Deterministic, inspectable rules—not claims that the model created a causal recommendation.
8. **How are unknown categories handled?** `OneHotEncoder(handle_unknown="ignore")` permits safe inference.
9. **What does feature importance mean?** Model association, not a causal driver of churn.
10. **What would you improve next?** Calibrate probabilities, add uplift experimentation, monitor drift, and measure intervention outcomes.
