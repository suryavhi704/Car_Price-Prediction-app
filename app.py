import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and dataset
model = joblib.load('LinearRegressionModel.pkl')
car = pd.read_csv('Cleaned_Car_data.csv')

# --- Streamlit UI ---
st.title("🚗 Old Car Selling Price Prediction App")

# Sidebar for inputs
st.sidebar.header("Car Details")

# Dropdowns
companies = sorted(car['company'].unique())
car_models = sorted(car['name'].unique())
years = sorted(car['year'].unique(), reverse=True)
fuel_types = car['fuel_type'].unique()

company = st.sidebar.selectbox("Select Company", companies)
car_model = st.sidebar.selectbox("Select Car Model", car_models)
year = st.sidebar.selectbox("Select Year", years)
fuel_type = st.sidebar.selectbox("Select Fuel Type", fuel_types)

# Numeric input
kms_driven = st.sidebar.number_input("Kilometers Driven", min_value=0, step=1000)

# Prediction button
if st.sidebar.button("Predict Price"):
    input_df = pd.DataFrame(
        columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'],
        data=np.array([car_model, company, year, kms_driven, fuel_type]).reshape(1, 5)
    )

    prediction = model.predict(input_df)
    st.success(f"💰 Estimated Selling Price: ₹ {np.round(prediction[0], 2)}")
