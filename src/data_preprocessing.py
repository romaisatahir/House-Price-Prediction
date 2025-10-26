import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_and_preprocess_data(path):
    df = pd.read_csv(path)

    # Drop columns with too many missing values
    df = df.dropna(axis=1, thresh=len(df)*0.5)

    # Fill remaining missing values
    df = df.fillna(df.mode().iloc[0])

    # Encode categorical (object) columns
    for col in df.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    return df

