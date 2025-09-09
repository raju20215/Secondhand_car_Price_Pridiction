import streamlit as st
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Second-Hand Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# --- Custom CSS for Modern UI ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;700;900&display=swap');

    .stApp {
        background-color: #f8fafc;
        font-family: 'Roboto', sans-serif;
        color: #333;
    }

    /* Gradient Header */
    .main-header h1 {
        background: linear-gradient(90deg, #0d3b66, #17a2b8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 900;
        text-align: center;
    }
    .main-header h4 {
        text-align: center;
        color: #5a7d9a !important;
        font-weight: 500;
    }

    /* Card Containers */
    .content-card {
        background-color: #ffffff;
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 6px 20px rgba(0,0,0,0.08);
        margin-bottom: 2rem;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #0d3b66, #17a2b8);
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        text-align: center;
    }
    div[data-testid="stMetric"] * {
        color: white !important;
    }

    /* Expander Styling */
    .streamlit-expanderHeader {
        font-size: 1.1rem;
        color: #0d3b66 !important;
        font-weight: 700;
    }
    .streamlit-expander {
        background-color: #fafafa;
        border: 1px solid #e0e0e0;
        border-radius: 12px;
    }

    /* Highlight Box */
    .highlight-box {
        background-color: #e6f7ff;
        border-left: 6px solid #1890ff;
        padding: 1.5rem;
        border-radius: 10px;
        font-size: 1rem;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Data ---
@st.cache_data
def load_data(data_path):
    try:
        return pd.read_csv(data_path)
    except FileNotFoundError:
        return None

df = load_data("src/cars24_cleaned.csv")

# --- Header ---
st.markdown("<div class='main-header'><h1>🚗 Second-Hand Car Price Prediction</h1></div>", unsafe_allow_html=True)
st.markdown("<div class='main-header'><h4>Bringing Transparency to the Used Car Market with Machine Learning</h4></div>", unsafe_allow_html=True)
st.write("---")

# --- Objective & Business Context ---
st.markdown('<div class="content-card">', unsafe_allow_html=True)
st.subheader("🎯 Project Objective")
st.write("""
The primary objective of this project is to solve the problem of **price ambiguity** in the used car market.  
We aim to develop a **machine learning model** that can accurately predict the value of a second-hand car
based on key features like **age, brand, mileage, and fuel type**.
""")

st.subheader("💼 Business Context")
st.write("""
The second-hand car market is **large and rapidly growing**, but it often lacks transparency compared to the new car market.  
This uncertainty creates challenges:
- 🚘 **Buyers** risk **overpaying** for vehicles.  
- 🏷️ **Sellers** risk **undervaluing** their assets.  

A reliable prediction tool empowers stakeholders with an **unbiased, data-driven price estimate**, 
helping build trust, enabling fairer negotiations, and streamlining transactions in the automotive industry.
""")
st.markdown('</div>', unsafe_allow_html=True)

# --- Dataset Section ---
st.markdown('<div class="content-card">', unsafe_allow_html=True)
st.subheader("💾 About the Dataset")
if df is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Car Listings Analyzed", f"{len(df):,}")
    with col2:
        st.metric("Unique Car Brands Covered", df["Brand"].nunique())

    st.write("Our predictive model is trained on a rich dataset of used car listings with diverse features.")

    with st.expander("📂 View Dataset Features"):
        st.markdown("""
        - **Year**: Manufacturing year  
        - **Car Model**: Model name (e.g., Maruti Swift Dzire)  
        - **KM Driven**: Total kilometers driven  
        - **Fuel Type**: Petrol, Diesel, CNG, etc.  
        - **Transmission Type**: Manual / Automatic  
        - **Ownership**: Number of previous owners  
        - **Price (in Lakhs)**: Target variable for prediction  
        """)
else:
    st.warning("⚠️ Dataset not found. Please ensure 'src/cars24_cleaned.csv' is in the correct path.")
st.markdown('</div>', unsafe_allow_html=True)

# --- About Me ---
st.markdown('<div class="content-card">', unsafe_allow_html=True)
st.subheader("👨‍💻 About Me")
col1, col2 = st.columns([3, 1])
with col1:
    st.write("""
Hello! I am a passionate **Data Scientist & ML Engineer** specializing in building **end-to-end data products**.  
This project demonstrates my expertise in:
- 🔍 Data cleaning & preprocessing  
- 📊 Exploratory Data Analysis (EDA)  
- 🤖 Machine Learning model building  
- 🚀 Interactive apps using **Streamlit** """)
with col2:
    st.subheader("🔗 Connect with me:")
    st.markdown("""
    - [💼 LinkedIn](https://www.linkedin.com/)  
    - [🐙 GitHub](https://github.com/)  
    - [🌐 Portfolio](https://www.google.com/)  
    """)
st.markdown('</div>', unsafe_allow_html=True)

# --- Call to Action ---
st.markdown('<div class="highlight-box">👉 Use the sidebar to explore the <b>EDA Dashboard</b> or try out the <b>Car Price Prediction Tool</b>!</div>', unsafe_allow_html=True)

