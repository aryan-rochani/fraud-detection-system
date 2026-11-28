# Real-Time Fraud Detection API

An end-to-end machine learning project that generates synthetic UPI-style transactions, trains an XGBoost fraud classifier, and serves predictions through a FastAPI service.

🔗 **Live API:** https://fraud-detection-system-g7ig.onrender.com/docs *(free tier, first request may take ~50s to wake up)*

> **Note:** The dataset is synthetic. Metrics reflect the fraud patterns I generated, not real UPI traffic. The goal of the project is the full pipeline: imbalanced-data handling, leak-free evaluation, explainability, and deployment.

## Overview
- **Data:** 1M synthetic transactions across 10,000 users, with a 0.8% fraud rate and five fraud patterns (high-amount international, impossible travel, velocity bursts, odd-hour high amounts, new device).
- **Model:** XGBoost with `scale_pos_weight` for class imbalance.
- **API:** FastAPI with strict Pydantic validation, single and batch endpoints.
- **Explainability:** SHAP summary plots.
- **Deployment:** Docker, hosted on Render.

## Tech Stack
Python, Pandas, NumPy, XGBoost, scikit-learn, SHAP, FastAPI, Uvicorn, Pydantic, Docker, pytest

## Features
`amount`, `time_since_last_transaction`, `transaction_hour`, `is_international`, `previous_transaction_amount`, `is_home_city`, `is_preferred_device`

## Model Performance
Transactions are split **chronologically** to avoid temporal leakage:

| Split | Share | Purpose |
| :--- | :--- | :--- |
| Train | first 60% | fit the model |
| Validation | next 20% | tune the decision threshold (F2 score) |
| Test | last 20% | final, untouched evaluation |

Results on the held-out test set (200,000 transactions, 1,618 fraud):

| Metric | Score |
| :--- | :--- |
| PR AUC | 0.1975 (random baseline ≈ 0.008) |
| Fraud recall | 0.56 |
| Fraud precision | 0.16 |
| Fraud F1 | 0.25 |
| Decision threshold | 0.83 |

The threshold is tuned for F2, which favors recall over precision, reflecting that a missed fraud usually costs more than a false alarm. Accuracy is not reported because it is misleading at a 0.8% fraud rate.

**Limitations:** Three of the five fraud patterns (impossible travel, velocity, new device) carry only one weak signal that many legitimate transactions also show, which caps precision. Real-world performance would differ.

## API

| Endpoint | Description |
| :--- | :--- |
| `GET /` | Health check and model version |
| `POST /predict` | Score one transaction |
| `POST /predict_batch` | Score 1 to 1,000 transactions |

Example:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amount": 95000, "time_since_last_transaction": 5, "transaction_hour": 3,
       "is_international": 1, "previous_transaction_amount": 400,
       "is_home_city": 0, "is_preferred_device": 0}'
```

Response:
```json
{"is_fraud": 1, "fraud_probability": 0.97, "risk_level": "HIGH", "model_version": "2.0.0"}
```

Invalid input (missing fields, out-of-range values) returns `422`.

## Run Locally
```bash
pip install -r requirements.txt
python generate_data.py     # creates transactions.csv
python train_model.py       # saves fraud_model.json and model_meta.json
python explain.py           # creates SHAP plots
uvicorn app:app --reload    # API at http://localhost:8000/docs
pytest                      # run tests
```

## Run with Docker
```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

## Project Structure
```
app.py            FastAPI service
generate_data.py  synthetic data generator
train_model.py    training, threshold tuning, evaluation
explain.py        SHAP analysis
test.py           API tests
model_meta.json   features, threshold, version, PR AUC
```