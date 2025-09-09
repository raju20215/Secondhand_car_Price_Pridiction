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

# --- Title ---
st.title("Second Hand Car Price Prediction 🚗")
st.markdown("---")

# --- About Me Section ---
st.header("👨‍💻 About Me")
st.write("""
Hello! I am a passionate Data Scientist and Machine Learning Engineer. I specialize in building end-to-end data products, from data collection and analysis to model deployment. This project showcases my skills in data cleaning, exploratory data analysis (EDA), model building, and creating interactive web applications with Streamlit.

**Connect with me:**
- **LinkedIn:** [Your LinkedIn Profile URL]
- **GitHub:** [Your GitHub Profile URL]
- **Portfolio:** [Your Portfolio Website URL]
""")
st.markdown("---")

# --- Project Introduction ---
st.header("📖 Introduction to the Project")
st.write("""
The second-hand car market in India is a rapidly growing, yet highly unorganized sector. Prices for used cars can vary significantly based on a multitude of factors, making it challenging for both buyers and sellers to determine a fair market value.

This project aims to bring clarity to this complex market by leveraging the power of machine learning. We have developed a predictive model that estimates the price of a used car based on its key features.
""")

# --- Objective of the Project ---
st.header("🎯 Objective of the Project")
st.write("""
The primary objective of this project is to build a reliable and user-friendly machine learning application that can:
- **Predict the price** of a used car with a high degree of accuracy (targeting an R-squared score of 90% or higher).
- Provide an **interactive EDA dashboard** for users to explore and understand market trends.
- Serve as a practical tool for potential buyers and sellers to make informed decisions.
""")

# --- About the Dataset Section (Now with Dynamic Info) ---
st.header("💾 About the Dataset")

if df is not None:
    st.write(f"""
    The model was trained on a comprehensive dataset of **{len(df)}** used car listings, which includes **{df['Brand'].nunique()}** unique brands. The key features used in this analysis are:
    """)
else:
    st.write("""
    The model was trained on a comprehensive dataset of used car listings. The key features used in this analysis are:
    """)

st.markdown("""
- **Year:** The year the car was manufactured.
- **Car Model:** The full name of the car model (e.g., 'Maruti Swift Dzire').
- **KM Driven:** The total number of kilometers the car has been driven.
- **Fuel Type:** The type of fuel the car uses (e.g., Petrol, Diesel, CNG).
- **Transmission Type:** The type of transmission in the car (Manual or Auto).
- **Ownership:** The number of previous owners.
- **Price(in Lakhs):** The target variable. This is the price of the car in Indian Rupees (Lakhs).
""")

st.info("Select a page from the sidebar to explore the EDA Dashboard or get a price prediction!")