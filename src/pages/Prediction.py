import streamlit as st
import pickle
import pandas as pd
import numpy as np
import shap

# --- 1. Caching and Resource Loading ---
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
# --- 3. Prediction Logic & Interpretation (Final Workaround) ---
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
    # Assuming model was NOT trained on log-transformed price
    predicted_price = pipeline.predict(input_data)[0]
    
    st.success(f"**Predicted Price: ₹ {predicted_price:.2f} Lakhs**")
    st.markdown("---")

    # --- Generate and Display SHAP Plot ---
    st.header("How the Model Made This Prediction")

    import streamlit.components.v1 as components
    
    # --- Preprocessing and Feature Name Generation ---
    input_transformed = preprocessor.transform(input_data)
    
    # --- ULTRA-COMPATIBLE FEATURE NAME FALLBACK ---
    # This block manually reconstructs feature names for very old scikit-learn versions
    try:
        # Tries the modern method first
        feature_names = preprocessor.get_feature_names_out()
    except (AttributeError, TypeError):
        st.warning("Using manual fallback for feature names due to old scikit-learn version.")
        
        # 1. Get numerical feature names
        num_features = list(preprocessor.named_transformers_['num'].feature_names_in_)
        
        # 2. Manually build categorical feature names
        ohe_transformer = preprocessor.named_transformers_['cat']
        cat_features_original = list(ohe_transformer.feature_names_in_)
        cat_features_generated = []
        
        # 'categories_' is an attribute in old OneHotEncoders
        for i, categories in enumerate(ohe_transformer.categories_):
            original_feature_name = cat_features_original[i]
            for category in categories:
                cat_features_generated.append(f"{original_feature_name}_{category}")
        
        # 3. Combine all feature names in the correct order
        feature_names = num_features + cat_features_generated

    # --- SHAP Plot Generation ---
    shap_values = explainer.shap_values(input_transformed)
    
    # Ensure transformed data is a dense array
    if hasattr(input_transformed, "toarray"):
        input_transformed = input_transformed.toarray()
        
    input_transformed_df = pd.DataFrame(input_transformed, columns=feature_names)
    
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values[0, :],
        input_transformed_df.iloc[0],
        matplotlib=False
    )
    
    shap_html = f"<head>{shap.getjs()}</head><body>{force_plot.html()}</body>"
    st.components.v1.html(shap_html, height=200, scrolling=True)