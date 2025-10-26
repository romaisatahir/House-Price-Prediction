import joblib
import numpy as np
import pandas as pd


def predict_house_price(input_dict):
    model = joblib.load("models/house_price_model.pkl")

    df = pd.DataFrame([input_dict])
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    df['TotalBath'] = df['FullBath'] + df['HalfBath']*0.5 + df['BsmtFullBath'] + df['BsmtHalfBath']*0.5
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']

    pred_log = model.predict(df)
    predicted_price = np.expm1(pred_log)[0]
    return round(predicted_price, 2)


if __name__ == "__main__":
    example_input = {
        'TotalBsmtSF': 1000,
        '1stFlrSF': 1200,
        '2ndFlrSF': 500,
        'FullBath': 2,
        'HalfBath': 1,
        'BsmtFullBath': 1,
        'BsmtHalfBath': 0,
        'YrSold': 2010,
        'YearBuilt': 2000
    }
    print("Predicted Price: $", predict_house_price(example_input))
