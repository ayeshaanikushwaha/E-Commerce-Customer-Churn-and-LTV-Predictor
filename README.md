# E-Commerce Customer Churn & Lifetime Value (LTV) Predictor

An end-to-end machine learning pipeline and web dashboard that predicts **customer churn probability** and **90-day Lifetime Value (LTV)** from **540k+ e-commerce transactions** (`OnlineRetail.csv`).

---

## Features
- **Temporal Train/Test Pipeline:** Splits transaction history strictly by date (`2011-09-01` cutoff) to prevent data leakage.
- **RFM & Behavioral Feature Engineering:** Computes `Recency`, `Frequency`, `Monetary`, `Age`, `AverageOrderValue`, `PurchaseVelocity`, and `Is_UK` using Pandas.
- **Multi-Model Benchmarking:** Trains and compares Logistic Regression, Random Forest, and XGBoost for churn, plus Ridge, Random Forest, and XGBoost (trained on `log1p(LTV)`) for LTV regression.
- **FastAPI Serving Layer:** Real-time prediction API and bulk customer CSV upload processing (`src/app.py`).
- **Interactive Dashboard:** Vanilla HTML/CSS/JS frontend with **Chart.js** visualizations for churn rates, spend distributions, and cohort risk (`web/`).

---

## Model Evaluation Results

### Churn Classification (Selected: Logistic Regression by F1-Score)
| Model | ROC-AUC | F1-Score (Churned) | Accuracy |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | **0.7181** | **0.6528** | 0.6518 |
| Random Forest Classifier | 0.7158 | 0.6146 | **0.6622** |
| XGBoost Classifier | 0.7066 | 0.6184 | 0.6548 |

*Best model confusion matrix (Logistic Regression):* `[[218, 175], [59, 220]]` — catches **~79% (220/279)** of churning customers.

### LTV Regression (Selected: Random Forest Regressor by MAE)
| Model | MAE | RMSE | R² Score |
| :--- | :---: | :---: | :---: |
| **Random Forest Regressor** | **\$1,155.74** | \$7,156.68 | -0.0254 |
| Ridge Regression (L2) | \$1,156.74 | **\$7,156.39** | -0.0253 |
| XGBoost Regressor | \$1,158.42 | \$7,157.05 | -0.0255 |

> **Note on R²:** While models are trained on `log1p(LTV)` to tame skew, original-scale R² is slightly negative due to extreme wholesale outlier accounts in the dataset. Future work: winsorizing/capping top spenders, adding product-category embeddings, and trying BG/NBD + Gamma-Gamma probabilistic baselines.

---

## Tech Stack
- **ML & Data:** Python, Pandas, NumPy, Scikit-Learn, XGBoost, Matplotlib, Seaborn
- **Backend:** FastAPI, Uvicorn, Python-Multipart
- **Frontend:** HTML, CSS, JavaScript, Chart.js

---

## Project Structure
```text
├── data/
│   ├── processed_features.csv
│   └── test_transactions.csv
├── models/
│   ├── churn_classifier.pkl
│   ├── ltv_regressor.pkl
│   └── scaler.pkl
├── src/
│   ├── app.py              # FastAPI backend
│   └── train_pipeline.py   # Feature engineering, training & evaluation
├── web/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── OnlineRetail.csv
└── requirements.txt
```

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-train models and print evaluation metrics
python src/train_pipeline.py

# 3. Start the FastAPI server
uvicorn src.app:app --reload --host 127.0.0.1 --port 8000
```
Then open `web/index.html` in your browser (or navigate to `http://127.0.0.1:8000/docs` for the interactive API docs).
