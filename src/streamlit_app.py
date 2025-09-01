import altair as alt
# --------------------
# File: app.py
# --------------------
import streamlit as st
import pickle
import pandas as pd
import numpy as np

# --- Load the Saved Model ---
# Use a try-except block to handle potential file not found errors
try:
    with open('src/car_price_predictor.pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    st.error("Model file not found. Please run the training script first to create 'car_price_predictor.pkl'.")
    st.stop()


# --- App Title and Description ---
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗")
st.title('🚗 Car Price Prediction App')
st.markdown("Enter the details of the car to get an estimated price.")


# --- Create Input Fields for User ---
# We need to provide the options that the model was trained on.
# These can be hardcoded based on the dataset's unique values.
brands = ['Maruti', 'Hyundai', 'Mahindra', 'Volkswagen', 'Tata', 'Honda', 'KIA', 'Toyota', 'Ford', 'Renault', 'Skoda', 'Jeep', 'Mercedes-Benz', 'Audi', 'MG', 'BMW']
fuel_types = ['Diesel', 'Petrol', 'CNG']
transmission_types = ['Manual', 'Auto']
ownership_options = [1, 2, 3, 4] # Assuming up to 4th owner is common

# Use columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox('**Select Brand**', sorted(brands))
    transmission = st.selectbox('**Transmission Type**', transmission_types)
    fuel = st.selectbox('**Fuel Type**', fuel_types)
    ownership = st.selectbox('**Ownership** (e.g., 1 for 1st owner)', ownership_options)

with col2:
    year = st.number_input('**Manufacturing Year**', min_value=2000, max_value=2024, value=2018, step=1)
    km_driven = st.number_input('**Kilometers Driven**', min_value=0, max_value=500000, value=50000, step=1000)


# --- Prediction Logic ---
if st.button('**Predict Price**', use_container_width=True):
    # Calculate car age from the year input
    current_year = 2025
    car_age = current_year - year

    # Create a DataFrame from the inputs in the exact order the model expects
    input_data = pd.DataFrame({
        'KM Driven': [km_driven],
        'Fuel Type': [fuel],
        'Transmission Type': [transmission],
        'Ownership': [ownership],
        'Brand': [brand],
        'Car Age': [car_age]
    })
    
    st.write("---")
    st.write("**Input Features:**")
    st.dataframe(input_data)

    # Make the prediction
    try:
        prediction = model.predict(input_data)
        predicted_price = prediction[0]

        st.success(f"**Predicted Car Price: ₹ {predicted_price:.2f} Lakhs**")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")