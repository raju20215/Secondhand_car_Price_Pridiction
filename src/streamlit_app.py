import streamlit as st
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Second Hand Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# --- Custom CSS for Styling ---
st.markdown("""
    <style>
        /* Main app background */
        .stApp {
            background-color: #f8f9fa;
            font-family: 'Segoe UI', sans-serif;
            color: #2c3e50; /* default text color */
        }

        /* Titles */
        h1, h2, h3, h4, h5, h6 {
            color: #2c3e50 !important;
        }

        /* Paragraphs and labels */
        p, div, span, label {
            color: #2c3e50 !important;
            font-size: 16px;
        }

        /* Metrics cards */
        div[data-testid="stMetric"] {
            background: #ffffff;
            padding: 20px 10px;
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

        /* Expander */
        .streamlit-expanderHeader {
            font-weight: bold;
            font-size: 16px;
            color: #2c3e50 !important;
        }
    </style>
""", unsafe_allow_html=True)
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
    st.markdown("<h1 style='text-align: center;'>🚗 Second Hand Car Price Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<h4 style='text-align: center; color: gray;'>Bringing Transparency to the Used Car Market with Machine Learning</h4>", unsafe_allow_html=True)
    st.write("")

# --- Project Introduction & Objectives ---
with st.container():
    col1, col2 = st.columns((2, 1))
    with col1:
        st.subheader("📖 Project Introduction")
        st.write("""
        The second-hand car market in India is rapidly growing but remains highly unorganized. Prices vary
        significantly, making it difficult for buyers and sellers to assess fair market value.

        This project leverages machine learning to predict accurate used car prices, providing clarity and
        fairness in the market.
        """)
    with col2:
        st.subheader("🎯 Objectives")
        st.markdown("""
        - ✅ Predict prices with >90% accuracy.  
        - 📊 Provide an interactive EDA dashboard.  
        - 🤝 Serve as a practical tool for buyers and sellers.  
        """)
st.write("---")

# --- About the Dataset Section ---
with st.container():
    st.subheader("💾 About the Dataset")
    if df is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Total Car Listings Analyzed", value=f"{len(df):,}")
        with col2:
            st.metric(label="Unique Car Brands Covered", value=df['Brand'].nunique())
    
    st.write("Our predictive model is trained on a rich dataset of used car listings with diverse features.")
    
    with st.expander("📂 View Dataset Features"):
        st.markdown("""
        - **Year**: Manufacturing year of the car  
        - **Car Model**: Model name (e.g., Maruti Swift Dzire)  
        - **KM Driven**: Total kilometers driven  
        - **Fuel Type**: Petrol, Diesel, CNG, etc.  
        - **Transmission Type**: Manual / Automatic  
        - **Ownership**: Number of previous owners  
        - **Price(in Lakhs)**: Target variable for prediction  
        """)

st.write("---")

# --- About Me Section ---
with st.container():
    st.subheader("👨‍💻 About Me")
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write("""
        Hello! I am a passionate **Data Scientist & ML Engineer** specializing in building end-to-end data products.  
        This project demonstrates my expertise in:
        - Data cleaning & preprocessing  
        - Exploratory Data Analysis (EDA)  
        - Machine Learning model building  
        - Interactive apps using **Streamlit** 🚀
        """)
    with col2:
        st.subheader("🔗 Connect with me:")
        st.markdown("""
        - [💼 LinkedIn](https://www.linkedin.com/)  
        - [🐙 GitHub](https://github.com/)  
        - [🌐 Portfolio](https://www.google.com/)  
        """)

# --- Final Call to Action ---
st.success("👉 Use the sidebar to explore the **EDA Dashboard** or try out the **Car Price Prediction Tool**!")
