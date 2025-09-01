# File: app.py
import streamlit as st
import pickle
import pandas as pd

# Load the model from the file
try:
    with open(r'car_price_predictor (1).pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    st.error("Error: Model file 'car_price_predictor.pkl' not found. Please run the updated training script first.")
    st.stop()
try:
    df = pd.read_csv(r'src/cars24_cleaned.csv')
except FileNotFoundError:
    st.error("Error: file 'cars24_cleaned.csv' not found. ")
    st.stop()

    
# --- Data for Dropdowns ---
# This dictionary maps brands to their models for the chained dropdown.
# In a real-world app, you might generate this from your dataset automatically.
bm=df.groupby("Brand")["Model_Only"].apply(list).reset_index()
brand_to_model_map = dict(zip(bm["Brand"], bm["Model_Only"]))
fuel_types = ['Diesel', 'Petrol', 'Electric', 'CNG', 'Hybrid']
transmission_types = ['Manual', 'Auto']
ownership_options = [1, 2, 3, 4,5,6,7,8,9,10]

# --- App UI ---
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗")
st.title('🚗 Car Price Prediction App')
st.markdown("Enter car details to estimate its price.")

# --- Create Chained Dropdowns ---
col1, col2 = st.columns(2)
with col1:
    # Dropdown for Brand
    selected_brand = st.selectbox('**Brand**', list(brand_to_model_map.keys()))
    
    # Dependent Dropdown for Model
    available_models = brand_to_model_map.get(selected_brand, [])
    selected_model = st.selectbox('**Model**', available_models)
    
    transmission = st.selectbox('**Transmission Type**', transmission_types)
    fuel = st.selectbox('**Fuel Type**', fuel_types)
    
with col2:
    ownership = st.selectbox('**Ownership**', ownership_options)
    year = st.number_input('**Manufacturing Year**', 2000, 2024, 2018)
    km_driven = st.number_input('**Kilometers Driven**', 0, 500000, 50000, 1000)

# --- Prediction Logic ---
if st.button('**Predict Price**', use_container_width=True):
    car_age = 2025 - year
    
    # Create a DataFrame with all required features in the correct order
    input_data = pd.DataFrame({
        'KM Driven': [km_driven],
        'Fuel Type': [fuel],
        'Transmission Type': [transmission],
        'Ownership': [ownership],
        'Brand': [selected_brand],
        'Model_Only': [selected_model], # Add the selected model
        'Car Age': [car_age]
    })
    
    # Make prediction
    prediction = model.predict(input_data)
    predicted_price = prediction[0]
    
    st.success(f"**Predicted Price: ₹ {predicted_price:.2f} Lakhs**")