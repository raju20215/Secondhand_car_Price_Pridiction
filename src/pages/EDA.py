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

# --- 3. Data Loading and Processing ---
@st.cache_data
def load_cleaned_data(file_path):
    """
    Loads the pre-cleaned dataset and ensures correct data types for plotting.
    """
    df = pd.read_csv(file_path)
    
    # Ensure 'Ownership' is treated as categorical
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
    default=sorted(df['Brand'].unique())[:5]  # Default to first 5 brands
)

filtered_df = df[df['Brand'].isin(selected_brands)]

# --- 5. Main Dashboard ---
st.title("🔎 Exploratory Data Analysis Dashboard")
st.markdown("An interactive tool to visualize and understand the used car market.")

# --- Key Metrics ---
st.markdown("### Filtered Data at a Glance")
col1, col2, col3 = st.columns(3)
col1.metric("Total Listings", f"{len(filtered_df):,}")
col2.metric("Average Price (Lakhs)", f"₹{filtered_df['Price(in Lakhs)'].mean():.2f}")
col3.metric("Average Kilometers Driven", f"{filtered_df['Kilometers Driven'].mean():,.0f} km")

# --- 6. Tabs for Analysis ---
tab1, tab2 = st.tabs(["📊 Univariate Analysis", "🔗 Bivariate Analysis"])

with tab1:
    st.subheader("Univariate Analysis")
    feature = st.selectbox("Select Feature for Distribution Plot", df.columns)

    if pd.api.types.is_numeric_dtype(df[feature]):
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(filtered_df[feature], kde=True, ax=ax, bins=30)
        plt.title(f"Distribution of {feature}")
        st.pyplot(fig)
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(y=feature, data=filtered_df, order=filtered_df[feature].value_counts().index)
        plt.title(f"Count of {feature}")
        st.pyplot(fig)

with tab2:
    st.subheader("Bivariate Analysis")
    x_feature = st.selectbox("Select X-axis Feature", df.columns, index=0)
    y_feature = st.selectbox("Select Y-axis Feature", df.columns, index=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    if pd.api.types.is_numeric_dtype(df[x_feature]) and pd.api.types.is_numeric_dtype(df[y_feature]):
        sns.scatterplot(x=x_feature, y=y_feature, data=filtered_df, ax=ax)
    else:
        sns.boxplot(x=x_feature, y=y_feature, data=filtered_df, ax=ax)
    plt.title(f"{y_feature} vs {x_feature}")
    st.pyplot(fig)
