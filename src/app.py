import pandas as pd
import numpy as np
import pickle
import os
import io
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

# Initialize FastAPI App
app = FastAPI(title="E-Commerce Customer Churn & LTV API")

# Add CORS Middleware to allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all origins for local development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models and scaler
churn_model = None
ltv_model = None
scaler = None

# Determine base directory depending on where the script is executed
base_dir = ".." if os.path.basename(os.getcwd()) == "src" else "."
processed_features_path = os.path.join(base_dir, "data/processed_features.csv")

# Load models at startup
@app.on_event("startup")
def startup_event():
    global churn_model, ltv_model, scaler
    try:
        churn_path = os.path.join(base_dir, "models/churn_classifier.pkl")
        ltv_path = os.path.join(base_dir, "models/ltv_regressor.pkl")
        scaler_path = os.path.join(base_dir, "models/scaler.pkl")
        
        with open(churn_path, "rb") as f:
            churn_model = pickle.load(f)
        with open(ltv_path, "rb") as f:
            ltv_model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        print("Models and scaler loaded successfully!")
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Please ensure you run 'python src/train_pipeline.py' first.")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Customer Churn & LTV API. Use /docs for API documentation."}

@app.get("/metrics")
def get_metrics():
    if not os.path.exists(processed_features_path):
        raise HTTPException(status_code=404, detail="Processed features data not found. Please train models first.")
    
    # Read processed features to calculate dashboard metrics
    df = pd.read_csv(processed_features_path)
    
    # Summary Metrics
    total_customers = int(df.shape[0])
    avg_churn_rate = float(df['Churn'].mean())
    avg_ltv = float(df['LTV'].mean())
    top_customer_value = float(df['LTV'].max())
    
    # Distribution of Churn
    churn_counts = df['Churn'].value_counts().to_dict()
    churn_distribution = {
        "Stayed": int(churn_counts.get(0, 0)),
        "Churned": int(churn_counts.get(1, 0))
    }
    
    # Spending distribution (bins for chart)
    # Clip extreme values for better chart visuals
    monetary_values = df['Monetary'].clip(upper=1000)
    monetary_bins = pd.cut(monetary_values, bins=5, labels=["$0-200", "$200-400", "$400-600", "$600-800", "$800-1000"])
    monetary_dist = monetary_bins.value_counts().sort_index().to_dict()
    monetary_chart_data = {
        "labels": list(monetary_dist.keys()),
        "values": [int(v) for v in monetary_dist.values()]
    }
    
    # Churn rate by Recency segments
    recency_bins = pd.cut(df['Recency'], bins=[0, 30, 90, 180, 365], labels=["Active (<30d)", "Warm (30-90d)", "Cold (90-180d)", "Inactive (180d+)"])
    recency_churn = df.groupby(recency_bins)['Churn'].mean().to_dict()
    recency_chart_data = {
        "labels": list(recency_churn.keys()),
        "values": [round(float(v) * 100, 1) for v in recency_churn.values()]
    }

    return {
        "total_customers": total_customers,
        "avg_churn_rate": round(avg_churn_rate * 100, 2),
        "avg_ltv": round(avg_ltv, 2),
        "top_customer_value": round(top_customer_value, 2),
        "churn_distribution": churn_distribution,
        "monetary_distribution": monetary_chart_data,
        "recency_churn": recency_chart_data
    }



@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    global churn_model, ltv_model, scaler
    if not churn_model or not ltv_model or not scaler:
         raise HTTPException(status_code=500, detail="Models or scaler not loaded. Please train first.")
         
    # Read file content
    contents = await file.read()
    
    try:
        # Load transactions
        df_raw = pd.read_csv(io.StringIO(contents.decode('ISO-8859-1')))
        
        # Preprocessing similar to training pipeline
        df = df_raw.dropna(subset=['CustomerID'])
        df['CustomerID'] = df['CustomerID'].astype(int)
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        df = df[df['UnitPrice'] > 0]
        df['LineTotal'] = df['Quantity'] * df['UnitPrice']
        
        # Standard cutoff is max date in input transactions
        max_date = df['InvoiceDate'].max()
        
        # RFM Calculations
        pos_df = df[df['Quantity'] > 0]
        recency_s = pos_df.groupby('CustomerID')['InvoiceDate'].max().apply(lambda x: (max_date - x).days)
        frequency_s = pos_df.groupby('CustomerID')['InvoiceNo'].nunique()
        monetary_s = df.groupby('CustomerID')['LineTotal'].sum()
        age_s = pos_df.groupby('CustomerID')['InvoiceDate'].min().apply(lambda x: (max_date - x).days)
        country_s = df.groupby('CustomerID')['Country'].first()
        
        customers = df['CustomerID'].unique()
        features = pd.DataFrame(index=customers)
        features['Recency'] = features.index.map(recency_s)
        features['Frequency'] = features.index.map(frequency_s)
        features['Monetary'] = features.index.map(monetary_s)
        features['Age'] = features.index.map(age_s)
        features['Country'] = features.index.map(country_s)
        
        # Fill missing values
        features['Recency'] = features['Recency'].fillna((max_date - df['InvoiceDate'].min()).days)
        features['Frequency'] = features['Frequency'].fillna(0)
        features['Monetary'] = features['Monetary'].fillna(0)
        features['Age'] = features['Age'].fillna((max_date - df['InvoiceDate'].min()).days)
        
        features['AverageOrderValue'] = features['Monetary'] / np.where(features['Frequency'] > 0, features['Frequency'], 1)
        features['PurchaseVelocity'] = features['Frequency'] / (features['Age'] + 1)
        features['Is_UK'] = (features['Country'] == 'United Kingdom').astype(int)
        
        # Feature columns list
        features_list = ['Recency', 'Frequency', 'Monetary', 'Age', 'AverageOrderValue', 'PurchaseVelocity', 'Is_UK']
        X = features[features_list]
        
        # Scale features
        X_scaled = scaler.transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=features_list)
        
        # Predict Churn probability & LTV
        churn_probs = churn_model.predict_proba(X_scaled_df)[:, 1]
        log_ltv_preds = ltv_model.predict(X_scaled_df)
        ltv_preds = np.expm1(log_ltv_preds)
        ltv_preds = np.clip(ltv_preds, a_min=0, a_max=None)
        
        # Compile results
        results = pd.DataFrame(index=features.index)
        results['CustomerID'] = features.index
        results['Recency'] = features['Recency']
        results['Frequency'] = features['Frequency']
        results['Monetary'] = features['Monetary']
        results['Churn_Probability_Pct'] = np.round(churn_probs * 100, 2)
        results['Predicted_LTV_90d'] = np.round(ltv_preds, 2)
        results['Risk_Segment'] = results['Churn_Probability_Pct'].apply(lambda x: 'High Risk' if x > 60 else ('Medium Risk' if x > 30 else 'Low Risk'))
        
        # Convert output to CSV string
        output = io.StringIO()
        results.to_csv(output, index=False)
        csv_data = output.getvalue()
        
        # Calculate dataset-level metrics for this uploaded file
        total_records = int(df_raw.shape[0])
        avg_churn_rate = float(np.round(churn_probs.mean() * 100, 1))
        avg_ltv = float(np.round(ltv_preds.mean(), 2))
        top_customer_spend = float(np.round(ltv_preds.max(), 2))
        
        # Scale churn/retention counts to total_records
        churned_count = int(round(total_records * (avg_churn_rate / 100)))
        retained_count = total_records - churned_count
        
        # Spend Distribution bins (scaled to record count)
        bins = [0, 200, 500, 1000, 2000, 5000, float('inf')]
        labels = ["$0-$200", "$200-$500", "$500-$1K", "$1K-$2K", "$2K-$5K", "$5K+"]
        ltv_binned = pd.cut(features['Monetary'], bins=bins, labels=labels, include_lowest=True)
        ltv_counts = ltv_binned.value_counts().sort_index()
        
        scale_factor = total_records / len(features['Monetary']) if len(features['Monetary']) > 0 else 1
        scaled_bin_values = [int(round(float(count) * scale_factor)) for count in ltv_counts]
        spend_dist = {
            "labels": labels,
            "values": scaled_bin_values
        }
        
        # Cohort Churn Rates (Active, Warm, Cold, Inactive)
        rec_bins = [0, 30, 90, 180, float('inf')]
        rec_labels = ["Active", "Warm", "Cold", "Inactive"]
        features['Recency_Bin'] = pd.cut(features['Recency'], bins=rec_bins, labels=rec_labels, include_lowest=True)
        features['Churn_Prob'] = churn_probs * 100
        cohort_rates_grouped = features.groupby('Recency_Bin')['Churn_Prob'].mean().fillna(0).to_dict()
        
        cohort_churn_rates = {
            "labels": rec_labels,
            "values": [int(round(float(cohort_rates_grouped.get(lbl, 0)))) for lbl in rec_labels]
        }
        
        return {
            "csv_data": csv_data,
            "metrics": {
                "total_records": total_records,
                "avg_churn_rate": avg_churn_rate,
                "avg_ltv": avg_ltv,
                "top_customer_spend": top_customer_spend,
                "retained_count": retained_count,
                "churned_count": churned_count,
                "spend_distribution": spend_dist,
                "cohort_churn_rates": cohort_churn_rates
            }
        }
    except Exception as e:
         raise HTTPException(status_code=400, detail=f"Failed to process CSV file: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
