# Customer Churn Prediction System

End-to-end machine learning system to predict customer churn, from SQL-backed data ingestion to real-time inference via FastAPI.

## 🚀 Features
- MySQL-backed data storage and querying
- Exploratory Data Analysis (SQL + Pandas)
- Production-grade preprocessing using scikit-learn Pipelines
- Class-imbalance handling for churn prediction
- Model comparison and evaluation (ROC-AUC)
- Trained model serialization
- Real-time prediction API using FastAPI

## 🧠 Model Performance
- Algorithm: Class-weighted Logistic Regression
- ROC-AUC: ~0.84
- Recall (Churn class): ~0.75


## ⚙️ How to Run Locally

### 1. Activate environment
```bash
conda activate churn-ml

### 2. Train Model
python src/train_model.py

### 3. RUN API
python -m uvicorn app.main:app --reload

### 4. Test API
Open: http://127.0.0.1:8000/docs
