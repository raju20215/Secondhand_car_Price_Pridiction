import streamlit as st
import pickle
import pandas as pd
import numpy as np
import shap

# --- Page Config ---
st.set_page_config(page_title="Car Price Predictor", page_icon="🚀", layout="wide")

# --- Custom CSS for UI ---
st.markdown("""
    <style>
        .stApp {
    background-color: #f8f9fa;
    font-family: 'Segoe UI', sans-serif;
    color: #2c3e50 !important;
}

/* Titles and text */
h1, h2, h3, h4, h5, h6, p, label, div, span {
    color: #2c3e50 !important;
}

/* Dropdowns & Selects */
.stSelectbox div, .stMultiSelect div {
    color: #2c3e50 !important;
    background-color: #ffffff !important;
}
.stSelectbox label, .stMultiSelect label {
    color: #2c3e50 !important;
}

/* Number Inputs */
input[type=number] {
    color: #2c3e50 !important;
    background-color: #ffffff !important;
    font-weight: 500 !important;
}
.stNumberInput label, .stNumberInput div {
    color: #2c3e50 !important;
}

/* Text Inputs */
.stTextInput input {
    color: #2c3e50 !important;
    background-color: #ffffff !important;
    font-weight: 500 !important;
}
.stTextInput label {
    color: #2c3e50 !important;
}

/* Radio Buttons */
.stRadio label {
    color: #2c3e50 !important;
}

/* Predict Button (Green Theme) */
div.stButton > button {
    background: linear-gradient(90deg, #28a745, #218838) !important;
    border-radius: 8px !important;
    color: white !important;
    font-weight: bold !important;
    border: none !important;
    height: 3em !important;
    width: 100% !important;
}
div.stButton > button:hover {
    background: linear-gradient(90deg, #218838, #1e7e34) !important;
}

/* Metrics Styling */
div[data-testid="stMetric"] {
    background: #ffffff;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.1);
    text-align: center;
    color: #2c3e50 !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #2c3e50 !important;
}
section[data-testid="stSidebar"] * {
    color: white !important;
}
    </style>
""", unsafe_allow_html=True)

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

# Load resources
pipeline, preprocessor, explainer = load_model_and_explainer('src/car_price_predictor.pkl')
df = load_data(r'src/cars24_cleaned.csv')

# --- 2. App UI ---
st.title('🚀 Car Price Prediction')
st.markdown("<h4 style='color: gray;'>Enter the car's details below to get a price estimate.</h4>", unsafe_allow_html=True)

if pipeline is None or df is None:
    st.error("⚠️ Error: A required file was not found. Please ensure 'src/car_price_predictor.pkl' and 'src/cars24_cleaned.csv' exist.")
    st.stop()

# --- 3. Input Form ---
with st.form("prediction_form"):
    st.header("📝 Enter Car Details")
    
    # Dropdown data
    brand_to_model_map = df.groupby("Brand")["Model_Only"].unique().apply(list).to_dict()
    fuel_types = ['Diesel', 'Petrol', 'Electric', 'CNG', 'Hybrid']
    transmission_types = ['Manual', 'Auto']
    ownership_options = list(range(1, 11))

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

    submitted = st.form_submit_button('Predict Price 🚀')

# --- 4. Prediction & SHAP ---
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
    
    predicted_price = pipeline.predict(input_data)[0]
    
    st.markdown("---")
    st.header("📊 Prediction Result")
    st.metric(label="Predicted Car Price", value=f"₹ {predicted_price:.2f} Lakhs")

    st.header("🔍 How the Model Made This Prediction")
    st.write("The SHAP plot below shows which features influenced the prediction:")

    input_transformed = preprocessor.transform(input_data)

    try:
        feature_names = preprocessor.get_feature_names_out()
    except (AttributeError, TypeError):
        st.warning("⚠️ Using manual fallback for feature names due to old scikit-learn version.")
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
    st.components.v1.html(shap_html, height=250, scrolling=True)
