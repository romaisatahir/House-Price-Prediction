import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/house_price_model.pkl")

st.title("🏠 House Price Prediction App")
st.write("Enter property details below to predict the sale price.")

# User inputs
LotArea = st.number_input("Lot Area (sq ft)", 1000, 200000, 5000)
OverallQual = st.slider("Overall Quality (1-10)", 1, 10, 5)
YearBuilt = st.number_input("Year Built", 1800, 2025, 2000)
GrLivArea = st.number_input("Above Ground Living Area (sq ft)", 500, 4000, 1500)
GarageCars = st.slider("Garage Cars", 0, 4, 1)
TotalBsmtSF = st.number_input("Total Basement Area (sq ft)", 0, 3000, 500)
FullBath = st.slider("Full Bathrooms", 0, 3, 1)
BedroomAbvGr = st.slider("Bedrooms Above Ground", 1, 8, 3)

# Create DataFrame for prediction
input_data = pd.DataFrame({
    'LotArea': [LotArea],
    'OverallQual': [OverallQual],
    'YearBuilt': [YearBuilt],
    'GrLivArea': [GrLivArea],
    'GarageCars': [GarageCars],
    'TotalBsmtSF': [TotalBsmtSF],
    'FullBath': [FullBath],
    'BedroomAbvGr': [BedroomAbvGr]
})

if st.button("Predict Price"):
    prediction = model.predict(input_data)[0]
    st.success(f"🏡 Estimated House Price: ${prediction:,.2f}")
