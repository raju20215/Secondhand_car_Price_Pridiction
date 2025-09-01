# File: app.py
import streamlit as st

st.set_page_config(
    page_title="Car Price Prediction App",
    page_icon="🚗",
    layout="wide"
)

st.title("Welcome to the Car Price Prediction App! 🚗")
st.markdown("---")

st.header("About This Project")
st.write("""
This application is a complete machine learning project that predicts the price of used cars based on their features.
It is built with Streamlit and uses an XGBoost Regressor model to make predictions.

**Navigate to the different pages using the sidebar on the left to:**
- **📊 EDA Dashboard:** Explore the dataset with interactive charts and graphs.
- **🚀 Price Prediction:** Get a price estimate for a car by entering its details.
""")

st.info("Select a page from the sidebar to get started.")