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
# --- 3. Prediction Logic & Interpretation (REVISED) ---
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
    # Assuming your model was NOT trained on log-transformed price
    predicted_price = pipeline.predict(input_data)[0]
    
    st.success(f"**Predicted Price: ₹ {predicted_price:.2f} Lakhs**")
    st.markdown("---")

    # --- Generate and Display SHAP Plot ---
    st.header("How the Model Made This Prediction")

    import streamlit.components.v1 as components
    
    # --- Preprocessing and Debugging ---
    input_transformed = preprocessor.transform(input_data)
    
    # Convert to dense array if it's a sparse matrix (common in older sklearn)
    if hasattr(input_transformed, "toarray"):
        input_transformed = input_transformed.toarray()

    # Get feature names with robust fallback
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        st.warning("Using fallback for feature names due to scikit-learn version.")
        # Get feature names from each transformer within the ColumnTransformer
        num_features = preprocessor.named_transformers_['num'].get_feature_names_out()
        cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out()
        feature_names = np.concatenate([num_features, cat_features])

    # --- Debugging Output ---
    st.write("--- Debug Info ---")
    st.write(f"Shape of transformed data: `{input_transformed.shape}`")
    st.write(f"Number of feature names generated: `{len(feature_names)}`")
    st.write("--------------------")

    # Check for shape mismatch before creating DataFrame
    if input_transformed.shape[1] != len(feature_names):
        st.error(f"Shape mismatch: Transformed data has {input_transformed.shape[1]} columns, but we generated {len(feature_names)} feature names. Please check the scikit-learn version compatibility.")
        st.stop()

    # --- SHAP Plot Generation ---
    shap_values = explainer.shap_values(input_transformed)
    input_transformed_df = pd.DataFrame(input_transformed, columns=feature_names)
    
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values[0, :],
        input_transformed_df.iloc[0],
        matplotlib=False
    )
    
    shap_html = f"<head>{shap.getjs()}</head><body>{force_plot.html()}</body>"
    st.components.v1.html(shap_html, height=200, scrolling=True)