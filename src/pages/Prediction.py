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
st.set_page_config(page_title="Car Price Predictor", page_icon="🚀", layout="wide")
st.title('🚀 Car Price Prediction')
st.markdown("Enter the car's details below to get a price estimate.")

if pipeline is None or df is None:
    st.error("Error: A required file was not found. Please ensure 'src/car_price_predictor.pkl' and 'src/cars24_cleaned.csv' exist.")
    st.stop()

# --- 3. Input Form ---
# Using st.form groups widgets and a button together.
with st.form("prediction_form"):
    st.header("Enter Car Details")
    
    # --- Data for Dropdowns ---
    brand_to_model_map = df.groupby("Brand")["Model_Only"].unique().apply(list).to_dict()
    fuel_types = ['Diesel', 'Petrol', 'Electric', 'CNG', 'Hybrid']
    transmission_types = ['Manual', 'Auto']
    ownership_options = list(range(1, 11))

    # --- Input Widgets ---
    col1, col2 = st.columns(2)
    with col1:
        selected_brand = st.selectbox('**Brand**', list(brand_to_model_map.keys()))
        available_models = brand_to_model_map.get(selected_brand, [])
        selected_model = st.selectbox('**Model**', available_models)
        transmission = st.selectbox('**Transmission Type**', transmission_types)
        
    with col2:
        fuel = st.selectbox('**Fuel Type**', fuel_types)
        year = st.number_input('**Manufacturing Year**', 2000, 2024, 2018)
        km_driven = st.number_input('**Kilometers Driven**', 0, 500000, 50000, 1000)
        ownership = st.selectbox('**Ownership**', ownership_options)

    # The submit button for the form
    submitted = st.form_submit_button('Predict Price')

# --- 4. Prediction Logic & Interpretation ---
if submitted:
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
    
    # --- Display Prediction ---
    predicted_price = pipeline.predict(input_data)[0]
    
    st.markdown("---")
    st.header("Prediction Result")
    st.metric(label="Predicted Car Price", value=f"₹ {predicted_price:.2f} Lakhs")

    # --- Generate and Display SHAP Plot ---
    st.header("How the Model Made This Prediction")
    st.write("The plot below shows which features pushed the price higher (red) or lower (blue) from the model's baseline.")

    import streamlit.components.v1 as components
    
    input_transformed = preprocessor.transform(input_data)
    
    # This robust block handles both old and new scikit-learn versions
    try:
        feature_names = preprocessor.get_feature_names_out()
    except (AttributeError, TypeError):
        st.warning("Using manual fallback for feature names due to old scikit-learn version.")
        num_features = list(preprocessor.named_transformers_['num'].feature_names_in_)
        ohe_transformer = preprocessor.named_transformers_['cat']
        cat_features_original = list(ohe_transformer.feature_names_in_)
        cat_features_generated = []
        for i, categories in enumerate(ohe_transformer.categories_):
            original_feature_name = cat_features_original[i]
            for category in categories:
                cat_features_generated.append(f"{original_feature_name}_{category}")
        feature_names = num_features + cat_features_generated
    
    shap_values = explainer.shap_values(input_transformed)
    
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