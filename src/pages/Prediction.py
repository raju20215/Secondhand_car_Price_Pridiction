import streamlit as st
import pickle
import pandas as pd
import numpy as np
import shap

# --- 1. Caching and Resource Loading ---
# Cache the model and explainer for performance
@st.cache_resource
def load_model_and_explainer(model_path):
    """Loads the model pipeline and creates a SHAP explainer."""
    try:
        with open(model_path, 'rb') as file:
            pipeline = pickle.load(file)
        
        preprocessor = pipeline.named_steps['preprocessor']
        model = pipeline.named_steps['regressor']
        explainer = shap.TreeExplainer(model)
        
        return pipeline, preprocessor, explainer
    except FileNotFoundError:
        return None, None, None

# Cache the data for performance
@st.cache_data
def load_data(data_path):
    """Loads the cleaned dataset."""
    try:
        df = pd.read_csv(data_path)
        return df
    except FileNotFoundError:
        return None

# Load all resources
pipeline, preprocessor, explainer = load_model_and_explainer('src/car_price_predictor.pkl')
df = load_data(r'src/cars24_cleaned.csv')

# --- 2. App UI ---
st.set_page_config(page_title="Car Price Predictor", page_icon="🚗")
st.title('🚗 Car Price Prediction App')
st.markdown("Enter car details to estimate its price and understand the prediction.")

# Check if resources were loaded successfully
if pipeline is None or df is None:
    st.error("Error: A required file was not found. Please ensure 'src/car_price_predictor.pkl' and 'src/cars24_cleaned.csv' exist.")
    st.stop()

# --- Data for Dropdowns ---
brand_to_model_map = df.groupby("Brand")["Model_Only"].unique().apply(list).to_dict()
fuel_types = ['Diesel', 'Petrol', 'Electric', 'CNG', 'Hybrid']
transmission_types = ['Manual', 'Auto']
ownership_options = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

# --- Input Widgets ---
col1, col2 = st.columns(2)
with col1:
    selected_brand = st.selectbox('**Brand**', list(brand_to_model_map.keys()))
    available_models = brand_to_model_map.get(selected_brand, [])
    selected_model = st.selectbox('**Model**', available_models)
    transmission = st.selectbox('**Transmission Type**', transmission_types)
    fuel = st.selectbox('**Fuel Type**', fuel_types)
    
with col2:
    ownership = st.selectbox('**Ownership**', ownership_options)
    year = st.number_input('**Manufacturing Year**', 2000, 2024, 2018)
    km_driven = st.number_input('**Kilometers Driven**', 0, 500000, 50000, 1000)

# --- 3. Prediction Logic & Interpretation ---
if st.button('**Predict Price**', use_container_width=True):
    car_age = 2025 - year
    
    input_data = pd.DataFrame({
        'KM Driven': [km_driven],
        'Fuel Type': [fuel],
        'Transmission Type': [transmission],
        'Ownership': [ownership],
        'Brand': [selected_brand],
        'Model_Only': [selected_model],
        'Car Age': [car_age]
    })
    
    # --- Make Prediction ---
    # Convert prediction back from log scale to the original price scale
    predicted_price = pipeline.predict(input_data)[0]
    
    st.success(f"**Predicted Price: ₹ {predicted_price:.2f} Lakhs**")
    st.markdown("---")

    # --- Generate and Display SHAP Plot ---
    st.header("How the Model Made This Prediction")
    st.write("The plot below shows which features pushed the price higher (red) or lower (blue).")

    import streamlit.components.v1 as components
    
    input_transformed = preprocessor.transform(input_data)

    # --- CODE CHANGE IS HERE ---
    # This block handles both old and new scikit-learn versions
    try:
        # Try the new method first
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        # Fallback to the old method if the new one fails
        st.warning("Using fallback for feature names due to scikit-learn version.")
        # For ColumnTransformer, we need to get names from each transformer inside it
        feature_names = []
        for name, trans, columns in preprocessor.transformers_:
            if hasattr(trans, 'get_feature_names'):
                names = trans.get_feature_names(columns)
                feature_names.extend(names)
            else:
                feature_names.extend(columns)
    
    shap_values = explainer.shap_values(input_transformed)
    input_transformed_df = pd.DataFrame(input_transformed, columns=feature_names)
 # --- CORRECTED FORCE PLOT CALL ---
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values[0, :],           # The SHAP values for the first (and only) prediction
        input_transformed_df.iloc[0],# The FEATURE VALUES for the first prediction
        matplotlib=False
    )
    
    # Display inside Streamlit
    shap_html = f"<head>{shap.getjs()}</head><body>{force_plot.html()}</body>"
    st.components.v1.html(shap_html, height=200, scrolling=True)

