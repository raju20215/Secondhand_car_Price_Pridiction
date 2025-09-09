# File: pages/1_📊_EDA_Dashboard.py

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Car Price EDA Dashboard",
    page_icon="📊",
    layout="wide"
)

# --- 2. Custom CSS for Consistent UI ---
st.markdown("""
    <style>
        /* Global background & font */
        .stApp {
            background-color: #f8f9fa;
            font-family: 'Segoe UI', sans-serif;
            color: #2c3e50 !important;
        }

        /* Titles and text */
        h1, h2, h3, h4, h5, h6, p, label, div, span {
            color: #2c3e50 !important;
        }

        /* Dropdowns & Inputs */
        .stSelectbox, .stNumberInput, .stTextInput, .stRadio, .stMultiSelect {
            color: #2c3e50 !important;
        }
        .stSelectbox div, .stNumberInput div, .stTextInput input {
            color: #2c3e50 !important;
            background-color: #ffffff !important;
        }

        /* Metrics styling */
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

        /* Tabs styling */
        button[data-baseweb="tab"] {
            color: #2c3e50 !important;
            font-weight: 600 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            border-bottom: 3px solid #28a745 !important;
            color: #28a745 !important;
        }
    </style>
""", unsafe_allow_html=True)

# --- 3. Data Loading and Processing (CORRECTED) ---
@st.cache_data
def load_cleaned_data(file_path):
    """
    Loads the pre-cleaned dataset and ensures correct data types for plotting.
    """
    df = pd.read_csv(file_path)
    
    # Ensure 'Ownership' is treated as a categorical feature,
    # even though it's a number in the cleaned file.
    if 'Ownership' in df.columns:
        df['Ownership'] = df['Ownership'].astype('category')
    
    return df

# Load your pre-cleaned CSV file
df = load_cleaned_data('src/cars24_cleaned.csv')

# --- 4. Sidebar Filters ---
st.sidebar.header("Data Filters")
st.sidebar.write("Use the filters below to explore the dataset.")
selected_brands = st.sidebar.multiselect(
    'Filter by Car Brand',
    options=sorted(df['Brand'].unique()),
    default=sorted(df['Brand'].unique())[:5] # Default to first 5 brands
)
filtered_df = df[df['Brand'].isin(selected_brands)]

# --- 5. Main Dashboard ---
st.title("🔎 Exploratory Data Analysis Dashboard")
st.markdown("An interactive tool to visualize and understand the used car market.")

# --- Key Metrics ---
st.markdown("### Filtered Data at a Glance")
col1, col2, col3 = st.columns(3)
col1.metric("Total Listings", f"{len(filtered_df):,}")
col2.metric("Average Price (Lakhs)", f"₹{filtered_df['Price(in Lakhs)'].mean():.2f}"_
