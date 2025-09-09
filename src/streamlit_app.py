import streamlit as st
import pandas as pd

# --- Page Configuration ---
st.set_page_config(
    page_title="Second Hand Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# --- Custom CSS for Modern UI ---
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;700&display=swap');

        /* Main app background and font */
        .stApp {
            background-color: #f0f2f6;
            font-family: 'Roboto', sans-serif;
            color: #333;
        }

        /* Titles and Headers */
        h1, h2, h3 {
            color: #0d3b66 !important; /* Dark Slate Blue */
            font-weight: 700 !important;
        }
        
        .main-header h1 {
            color: #0d3b66 !important;
            text-shadow: 2px 2px 4px #cccccc;
        }
        
        .main-header h4 {
            color: #5a7d9a !important; /* Lighter blue-grey */
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #0d3b66 !important; /* Dark Slate Blue */
        }
        section[data-testid="stSidebar"] * {
            color: #fafafa !important; /* Off-white text */
        }

        /* Metric Cards Styling */
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border-left: 6px solid #17a2b8; /* Teal accent */
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            text-align: center;
        }
        div[data-testid="stMetric"] label {
            font-weight: 700;
            color: #0d3b66 !important;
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
            border-radius: 10px;
        }
        
        /* Container and Card Styling */
        .content-card {
            background-color: #ffffff;
            padding: 2rem;
            border-radius: 15px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            margin-bottom: 2rem;
        }
        
        /* Custom Success Box */
        .custom-success {
            background-color: #e6f7ff;
            border-left: 5px solid #1890ff;
            padding: 1rem;
            border-radius: 8px;
            color: #0d3b66;
            font-weight: 500;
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
st.markdown("<div class='main-header'><h1 style='text-align: center;'>🚗 Second Hand Car Price Prediction</h1></div>", unsafe_allow_html=True)
st.markdown("<div class='main-header'><h4 style='text-align: center;'>Bringing Transparency to the Used Car Market with Machine Learning</h4></div>", unsafe_allow_html=True)
st.write("")
st.write("---")


# --- Project Introduction & Objectives in a Card ---
st.markdown('<div class="content-card">', unsafe_allow_html=True)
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
st.markdown('</div>', unsafe_allow_html=True)


# --- Dataset Section in a Card ---
st.markdown('<div class="content-card">', unsafe_allow_html=True)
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
else:
    st.warning("Dataset not found. Please ensure 'src/cars24_cleaned.csv' is in the correct path.")
st.markdown('</div>', unsafe_allow_html=True)


# --- About Me Section in a Card ---
st.markdown('<div class="content-card">', unsafe_allow_html=True)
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
st.markdown('</div>', unsafe_allow_html=True)


# --- Final Call to Action ---
st.markdown(
    '<div class="custom-success">👉 Use the sidebar to explore the <b>EDA Dashboard</b> or try out the <b>Car Price Prediction Tool</b>!</div>',
    unsafe_allow_html=True
)
