import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from data_preprocessing import load_and_preprocess_data
import numpy as np


def evaluate_model():
    df = load_and_preprocess_data("data/train.csv")
    X = df.drop(['SalePrice', 'Id'], axis=1, errors='ignore')
    y = np.log1p(df['SalePrice'])

    model = joblib.load("models/house_price_model.pkl")
    preds = model.predict(X)

    rmse = mean_squared_error(y, preds, squared=False)
    mae = mean_absolute_error(y, preds)
    r2 = r2_score(y, preds)

    print(f"Evaluation Results:\nRMSE: {rmse:.3f}\nMAE: {mae:.3f}\nR²: {r2:.3f}")


if __name__ == "__main__":
    evaluate_model()
