import streamlit as st
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Second Hand Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# --- Caching and Data Loading ---
@st.cache_data
def load_data(data_path):
    """Loads the cleaned dataset for displaying info."""
    try:
        df = pd.read_csv(data_path)
        return df
    except FileNotFoundError:
        return None

# Load the data to get dynamic info
df = load_data('src/cars24_cleaned.csv')

# --- Header Section ---
with st.container():
    st.title("Second Hand Car Price Prediction App 🚗")
    st.subheader("Bringing Transparency to the Used Car Market with Machine Learning")
    st.write("---")

# --- Project Introduction & Objectives ---
with st.container():
    col1, col2 = st.columns((2, 1))
    with col1:
        st.header("📖 Project Introduction")
        st.write("""
        The second-hand car market in India is a rapidly growing, yet highly unorganized sector. Prices for used cars can vary significantly based on a multitude of factors, making it challenging for both buyers and sellers to determine a fair market value.

        This project aims to bring clarity to this complex market by leveraging the power of machine learning. We have developed a predictive model that estimates the price of a used car based on its key features.
        """)

    with col2:
        st.header("🎯 Objectives")
        st.markdown("""
        - **Predict** prices with >90% accuracy.
        - **Provide** an interactive EDA dashboard.
        - **Serve** as a practical tool for buyers and sellers.
        """)
st.write("---")

# --- About the Dataset Section ---
with st.container():
    st.header("💾 About the Dataset")
    if df is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Total Car Listings Analyzed", value=f"{len(df):,}")
        with col2:
            st.metric(label="Unique Car Brands Covered", value=df['Brand'].nunique())
    
    st.write("The model was trained on a comprehensive dataset of used car listings. The key features used in this analysis are:")

    # Using an expander for a cleaner look
    with st.expander("View Dataset Features"):
        st.markdown("""
        - **Year:** The year the car was manufactured.
        - **Car Model:** The full name of the car model (e.g., 'Maruti Swift Dzire').
        - **KM Driven:** The total number of kilometers the car has been driven.
        - **Fuel Type:** The type of fuel the car uses (e.g., Petrol, Diesel, CNG).
        - **Transmission Type:** The type of transmission in the car (Manual or Auto).
        - **Ownership:** The number of previous owners.
        - **Price(in Lakhs):** The target variable for prediction.
        """)
st.write("---")

# --- About Me Section ---
with st.container():
    st.header("👨‍💻 About Me")
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write("""
        Hello! I am a passionate Data Scientist and Machine Learning Engineer. I specialize in building end-to-end data products, from data collection and analysis to model deployment. This project showcases my skills in data cleaning, exploratory data analysis (EDA), model building, and creating interactive web applications with Streamlit.
        """)
    with col2:
        st.subheader("Connect with me:")
        st.markdown("""
        - **[LinkedIn](https://www.linkedin.com/)**
        - **[GitHub](https://github.com/)**
        - **[Portfolio](https://www.google.com/)**
        """)

# --- Final Call to Action ---
st.info("👈 Select a page from the sidebar to explore the EDA Dashboard or get a price prediction!")