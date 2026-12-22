import pandas as pd
import numpy as np
import os
import pickle
from datetime import datetime

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, precision_recall_curve,
    mean_absolute_error, mean_squared_error, r2_score
)

def preprocess_and_feature_engineer(filepath, cutoff_date_str="2011-09-01"):
    print("\n--- Step 1: Preprocessing & Feature Engineering ---")
    
    # Load dataset
    df = pd.read_csv(filepath, encoding='ISO-8859-1')
    print(f"Loaded raw data: {df.shape[0]} rows")
    
    # 1. Drop rows without CustomerID
    df = df.dropna(subset=['CustomerID'])
    df['CustomerID'] = df['CustomerID'].astype(int)
    print(f"Rows after dropping missing CustomerIDs: {df.shape[0]}")
    
    # 2. Parse dates
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    # 3. Clean records: UnitPrice must be > 0
    df = df[df['UnitPrice'] > 0]
    
    # Add Line Total column
    df['LineTotal'] = df['Quantity'] * df['UnitPrice']
    
    # Define Cutoff date
    cutoff_date = pd.to_datetime(cutoff_date_str)
    print(f"Using cutoff date: {cutoff_date_str} for temporal split")
    
    # Split into Feature Window and Target Window
    feature_df = df[df['InvoiceDate'] < cutoff_date].copy()
    target_df = df[df['InvoiceDate'] >= cutoff_date].copy()
    
    print(f"Feature Window transactions (before {cutoff_date_str}): {feature_df.shape[0]}")
    print(f"Target Window transactions (after {cutoff_date_str}): {target_df.shape[0]}")
    
    # Get active customers in the feature window
    active_customers = feature_df['CustomerID'].unique()
    print(f"Active customers in Feature Window: {len(active_customers)}")
    
    # Calculate RFM features for each customer in Feature Window
    print("Calculating RFM features...")
    
    # Group by CustomerID for feature calculation
    # Only use positive quantity transactions for Recency & Frequency to avoid return-invoice dates distorting active frequency
    pos_feature_df = feature_df[feature_df['Quantity'] > 0]
    
    # Recency (days since last purchase to cutoff date)
    recency_s = pos_feature_df.groupby('CustomerID')['InvoiceDate'].max().apply(
        lambda x: (cutoff_date - x).days
    )
    
    # Frequency (number of unique orders/invoices)
    frequency_s = pos_feature_df.groupby('CustomerID')['InvoiceNo'].nunique()
    
    # Monetary (net spending in the feature window, including returns!)
    monetary_s = feature_df.groupby('CustomerID')['LineTotal'].sum()
    
    # Customer age (days since first purchase to cutoff date)
    age_s = pos_feature_df.groupby('CustomerID')['InvoiceDate'].min().apply(
        lambda x: (cutoff_date - x).days
    )
    
    # Country (take the most common country for each customer)
    country_s = feature_df.groupby('CustomerID')['Country'].first()
    
    # Combine into a feature dataframe
    features = pd.DataFrame(index=active_customers)
    features['Recency'] = features.index.map(recency_s)
    features['Frequency'] = features.index.map(frequency_s)
    features['Monetary'] = features.index.map(monetary_s)
    features['Age'] = features.index.map(age_s)
    features['Country'] = features.index.map(country_s)
    
    # Fill NaN values for customers who only had returns in feature window (rare, but possible)
    features['Recency'] = features['Recency'].fillna((cutoff_date - feature_df['InvoiceDate'].min()).days)
    features['Frequency'] = features['Frequency'].fillna(0)
    features['Monetary'] = features['Monetary'].fillna(0)
    features['Age'] = features['Age'].fillna((cutoff_date - feature_df['InvoiceDate'].min()).days)
    
    # Derived Features
    features['AverageOrderValue'] = features['Monetary'] / np.where(features['Frequency'] > 0, features['Frequency'], 1)
    features['PurchaseVelocity'] = features['Frequency'] / (features['Age'] + 1)
    
    # Target calculations from Target Window
    print("Calculating target labels (Churn & LTV)...")
    
    # Churn target: 1 if customer did NOT make a purchase in the target window, 0 otherwise
    target_pos_df = target_df[target_df['Quantity'] > 0]
    target_active_customers = set(target_pos_df['CustomerID'].unique())
    
    features['Churn'] = features.index.map(lambda cid: 0 if cid in target_active_customers else 1)
    
    # LTV target: net spending in the target window (clip negative values at 0)
    ltv_s = target_df.groupby('CustomerID')['LineTotal'].sum()
    features['LTV'] = features.index.map(ltv_s).fillna(0)
    features['LTV'] = features['LTV'].clip(lower=0) # clip negative returns spend at 0
    
    # Preprocess categorical features (Country)
    # The UK represents ~90% of transactions. We can simplify Country to: Is_UK (1) or Other (0)
    features['Is_UK'] = (features['Country'] == 'United Kingdom').astype(int)
    features = features.drop(columns=['Country'])
    
    # Save processed features to data directory
    os.makedirs('data', exist_ok=True)
    features.to_csv('data/processed_features.csv')
    print(f"Features saved to 'data/processed_features.csv'. Shape: {features.shape}")
    
    return features

def train_and_evaluate_models(df):
    print("\n--- Step 2: Model Training and Evaluation ---")
    
    # Features and Targets
    X = df[['Recency', 'Frequency', 'Monetary', 'Age', 'AverageOrderValue', 'PurchaseVelocity', 'Is_UK']]
    y_churn = df['Churn']
    y_ltv = df['LTV']
    
    # Split datasets (80% train, 20% validation)
    X_train, X_val, y_train_churn, y_val_churn = train_test_split(X, y_churn, test_size=0.2, random_state=42, stratify=y_churn)
    _, _, y_train_ltv, y_val_ltv = train_test_split(X, y_ltv, test_size=0.2, random_state=42) # match indices for regression
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Convert scaled arrays back to DataFrames for tree-based models (optional but preserves feature names)
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_val_scaled_df = pd.DataFrame(X_val_scaled, columns=X.columns)
    
    # ------------------ PART A: CHURN CLASSIFIER ------------------
    print("\n>>> Training Churn Classifiers...")
    
    # Models to compare
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        "XGBoost Classifier": XGBClassifier(scale_pos_weight=(len(y_train_churn) - sum(y_train_churn))/sum(y_train_churn), 
                                           eval_metric='logloss', random_state=42)
    }
    
    best_clf_name = ""
    best_clf_f1 = 0
    best_clf_model = None
    
    for name, clf in classifiers.items():
        clf.fit(X_train_scaled_df, y_train_churn)
        preds = clf.predict(X_val_scaled_df)
        probs = clf.predict_proba(X_val_scaled_df)[:, 1]
        
        auc = roc_auc_score(y_val_churn, probs)
        rep = classification_report(y_val_churn, preds, output_dict=True)
        f1_score_churn = rep['1']['f1-score'] # F1-score for class '1' (Churned)
        
        print(f"\n{name} Results:")
        print(f"  ROC-AUC: {auc:.4f}")
        print(f"  F1-Score (Churned): {f1_score_churn:.4f}")
        print(f"  Accuracy: {rep['accuracy']:.4f}")
        print(f"  Confusion Matrix:\n{confusion_matrix(y_val_churn, preds)}")
        
        if f1_score_churn > best_clf_f1:
            best_clf_f1 = f1_score_churn
            best_clf_name = name
            best_clf_model = clf
            
    print(f"\nBest Churn Classifier: {best_clf_name} (F1-score: {best_clf_f1:.4f})")
    
    # ------------------ PART B: LTV REGRESSOR ------------------
    print("\n>>> Training LTV Regressors...")
    
    # Transform targets using log1p due to heavy positive skewness
    y_train_ltv_log = np.log1p(y_train_ltv)
    y_val_ltv_log = np.log1p(y_val_ltv)
    
    # Models to compare
    regressors = {
        "Ridge Regression (L2)": Ridge(alpha=10.0, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42),
        "XGBoost Regressor": XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.05, random_state=42)
    }
    
    best_reg_name = ""
    best_reg_mae = float('inf')
    best_reg_model = None
    
    for name, reg in regressors.items():
        reg.fit(X_train_scaled_df, y_train_ltv_log)
        
        # Predict on log scale
        log_preds = reg.predict(X_val_scaled_df)
        
        # Convert back to real scale
        real_preds = np.expm1(log_preds)
        real_preds = np.clip(real_preds, a_min=0, a_max=None) # clip at 0
        
        mae = mean_absolute_error(y_val_ltv, real_preds)
        rmse = np.sqrt(mean_squared_error(y_val_ltv, real_preds))
        r2 = r2_score(y_val_ltv, real_preds)
        
        print(f"\n{name} Results (on original scale):")
        print(f"  MAE (Mean Absolute Error): ${mae:.2f}")
        print(f"  RMSE (Root Mean Squared Error): ${rmse:.2f}")
        print(f"  R² Score: {r2:.4f}")
        
        if mae < best_reg_mae:
            best_reg_mae = mae
            best_reg_name = name
            best_reg_model = reg
            
    print(f"\nBest LTV Regressor: {best_reg_name} (MAE: ${best_reg_mae:.2f})")
    
    # ------------------ SAVE MODELS & SCALER ------------------
    os.makedirs('models', exist_ok=True)
    
    with open('models/churn_classifier.pkl', 'wb') as f:
        pickle.dump(best_clf_model, f)
    with open('models/ltv_regressor.pkl', 'wb') as f:
        pickle.dump(best_reg_model, f)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    print("\nSaved Best Models & Scaler to 'models/' directory successfully!")

if __name__ == "__main__":
    filepath = "OnlineRetail.csv"
    if os.path.exists(filepath):
        # 1. Feature Engineering
        features = preprocess_and_feature_engineer(filepath)
        
        # 2. Model Training
        train_and_evaluate_models(features)
    else:
        print(f"Error: {filepath} not found in the current directory.")
