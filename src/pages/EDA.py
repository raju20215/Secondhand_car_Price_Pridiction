# File: eda_dashboard.py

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

# --- 2. Data Loading and Processing (REVISED) ---
@st.cache_data
def load_and_clean_data(file_path):
    """
    Loads data, performs cleaning and feature engineering, and sets the
    correct data type for the 'Ownership' column.
    """
    df = pd.read_csv(file_path)
    
    # --- Feature Engineering ---
    # Clean Price Column
    df['Price(in Lakhs)'] = pd.to_numeric(df['Price(in Lakhs)'], errors='coerce')
    df.dropna(subset=['Price(in Lakhs)'], inplace=True)
    
    # Create new features
    df['Brand'] = df['Car Model'].apply(lambda x: x.split(' ')[0])
    df['Car Age'] = 2025 - df['Year']
    
    # **FIX:** Clean Ownership to be a number, then explicitly set it as a category
    df['Ownership'] = df['Ownership'].str.extract(r'(\d+)').astype(int)
    df['Ownership'] = df['Ownership'].astype('category') # Treat it as categorical
    
    return df

# Load the data using the corrected function
# Make sure to use your original raw data file here
df = load_and_clean_data('src/cars24_cleaned.csv') 

# --- 3. Dashboard Title ---
st.title("🔎 Exploratory Data Analysis ")
st.markdown("Analyze single variables (Univariate) and relationships between two variables (Bivariate).")

st.sidebar.header("Data Filters")
# Sidebar filter for brand
selected_brands = st.sidebar.multiselect(
    'Filter by Car Brand',
    options=sorted(df['Brand'].unique()),
    default=sorted(df['Brand'].unique())[:5]
)
filtered_df = df[df['Brand'].isin(selected_brands)]


# --- 4. Univariate Analysis Section (No changes needed here) ---
st.header("🔬 Univariate Analysis")
st.markdown("Explore the distribution and composition of individual features.")

feature_to_analyze = st.selectbox(
    "Select a Feature to Analyze",
    options=filtered_df.columns,
    index=list(filtered_df.columns).index('Price(in Lakhs)')
)

# This logic will now correctly identify 'Ownership' as non-numeric
if pd.api.types.is_numeric_dtype(filtered_df[feature_to_analyze]):
    # --- Analysis for NUMERIC feature ---
    st.subheader(f"Analysis of '{feature_to_analyze}' (Numeric)")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("#### Histogram")
        fig_hist, ax_hist = plt.subplots()
        sns.histplot(filtered_df, x=feature_to_analyze, kde=True, ax=ax_hist)
        ax_hist.set_title(f"Distribution of {feature_to_analyze}")
        st.pyplot(fig_hist)

    with col2:
        st.write("#### Box Plot")
        fig_box, ax_box = plt.subplots()
        sns.boxplot(x=filtered_df[feature_to_analyze], ax=ax_box)
        ax_box.set_title(f"Box Plot of {feature_to_analyze}")
        st.pyplot(fig_box)

else:
    # --- Analysis for CATEGORICAL feature ---
    st.subheader(f"Analysis of '{feature_to_analyze}' (Categorical)")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("#### Count Plot")
        fig_bar, ax_bar = plt.subplots()
        sns.countplot(y=filtered_df[feature_to_analyze], ax=ax_bar, order=filtered_df[feature_to_analyze].value_counts().index)
        ax_bar.set_title(f"Count of each category in {feature_to_analyze}")
        st.pyplot(fig_bar)
        
    with col2:
        st.write("#### Pie Chart")
        value_counts = filtered_df[feature_to_analyze].value_counts()
        fig_pie, ax_pie = plt.subplots()
        ax_pie.pie(value_counts, labels=value_counts.index, autopct='%1.1f%%', startangle=90)
        ax_pie.axis('equal')
        ax_pie.set_title(f"Proportion of each category in {feature_to_analyze}")
        st.pyplot(fig_pie)


st.markdown("---")


# --- 5. Bivariate Analysis Section (No changes needed here) ---
st.header("🔄 Bivariate Analysis")
st.markdown("Explore the relationship between two different features.")

col1, col2 = st.columns(2)
with col1:
    x_var = st.selectbox("Select X-axis", options=filtered_df.columns, index=list(filtered_df.columns).index('Car Age'))
with col2:
    y_var = st.selectbox("Select Y-axis", options=filtered_df.columns, index=list(filtered_df.columns).index('Price(in Lakhs)'))

is_x_numeric = pd.api.types.is_numeric_dtype(filtered_df[x_var])
is_y_numeric = pd.api.types.is_numeric_dtype(filtered_df[y_var])

st.subheader(f"Relationship between '{x_var}' and '{y_var}'")

fig_bivar, ax_bivar = plt.subplots(figsize=(8, 6))

if is_x_numeric and is_y_numeric:
    st.write("Displaying **Scatter Plot**.")
    sns.scatterplot(data=filtered_df, x=x_var, y=y_var, ax=ax_bivar, alpha=0.5)
    sns.regplot(data=filtered_df, x=x_var, y=y_var, scatter=False, color='red', ax=ax_bivar)
    ax_bivar.set_title(f"{y_var} vs. {x_var}")

elif not is_x_numeric and is_y_numeric:
    st.write("Displaying **Box Plot**.")
    sns.boxplot(data=filtered_df, x=x_var, y=y_var, ax=ax_bivar)
    ax_bivar.set_title(f"{y_var} distribution across {x_var}")
    ax_bivar.tick_params(axis='x', rotation=45)

elif is_x_numeric and not is_y_numeric:
    st.write("Displaying **Box Plot**.")
    sns.boxplot(data=filtered_df, x=y_var, y=x_var, ax=ax_bivar)
    ax_bivar.set_title(f"{x_var} distribution across {y_var}")
    ax_bivar.tick_params(axis='x', rotation=45)

else:
    st.write("Displaying **Heatmap**.")
    crosstab = pd.crosstab(filtered_df[x_var], filtered_df[y_var])
    sns.heatmap(crosstab, annot=True, fmt='d', cmap='YlGnBu', ax=ax_bivar)
    ax_bivar.set_title(f"Heatmap of {x_var} vs. {y_var}")

st.pyplot(fig_bivar)