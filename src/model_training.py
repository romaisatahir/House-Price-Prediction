# src/model_training.py
import os
import joblib
import pandas as pd
import numpy as np
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
from data_preprocessing import load_and_preprocess_data


def train_model():
    df = load_and_preprocess_data("data/train.csv")

    # Select only the 8 columns used in app.py
    features = ['LotArea', 'OverallQual', 'YearBuilt', 'GrLivArea',
                'GarageCars', 'TotalBsmtSF', 'FullBath', 'BedroomAbvGr']
    target = 'SalePrice'

    # Drop rows with missing values
    df = df[features + [target]].dropna()

    X = df[features]
    y = df[target]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    rmse = sqrt(mean_squared_error(y_val, preds))
    r2 = r2_score(y_val, preds)

    print(f"✅ Model trained successfully")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.2f}")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/house_price_model.pkl")
    print("💾 Model saved successfully!")


if __name__ == "__main__":
    train_model()
