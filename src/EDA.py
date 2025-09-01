# File: eda_dashboard.py

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. Page Configuration ---
# Set the layout, title, and icon for the browser tab
st.set_page_config(
    page_title="Car Price EDA Dashboard",
    page_icon="📊",
    layout="wide"
)

# --- 2. Data Loading and Processing ---
# Use st.cache_data to load and process the data only once, making the app faster.
@st.cache_data
def load_and_clean_data(file_path):
    """
    Loads data from the specified CSV, performs necessary cleaning,
    and engineers new features like Brand, Model, Car Age, and Ownership.
    """
    df = pd.read_csv(file_path)
    return df

# Load the data using the function defined above.
df = load_and_clean_data('src/cars24_cleaned.csv')

# --- 3. Dashboard Title ---
st.title("🚗 Exploratory Data Analysis of Used Car Data")
st.markdown("Use the filters on the left to explore the dataset and interact with the charts.")

# --- 4. Sidebar for Filters ---
st.sidebar.header("Filter Controls")

# Create a multi-select widget for car brands.
selected_brands = st.sidebar.multiselect(
    'Filter by Car Brand',
    options=sorted(df['Brand'].unique()),
    default=sorted(df['Brand'].unique()) # All brands are selected by default
)

# Create a multi-select widget for fuel types.
selected_fuel = st.sidebar.multiselect(
    'Filter by Fuel Type',
    options=df['Fuel Type'].unique(),
    default=df['Fuel Type'].unique()
)

# Create a multi-select widget for transmission types.
selected_transmission = st.sidebar.multiselect(
    'Filter by Transmission Type',
    options=df['Transmission Type'].unique(),
    default=df['Transmission Type'].unique()
)

# Apply the filters to the DataFrame.
filtered_df = df[
    (df['Brand'].isin(selected_brands)) &
    (df['Fuel Type'].isin(selected_fuel)) &
    (df['Transmission Type'].isin(selected_transmission))
]

# --- 5. Main Page Content ---

# Display a summary of the filtered data.
st.header("Filtered Data Overview")
st.write(f"Displaying **{len(filtered_df)}** records out of **{len(df)}** total records.")

# Add a checkbox to show or hide the raw data table.
if st.checkbox("Show Filtered Data Table"):
    st.dataframe(filtered_df.head(10))

# Display key summary statistics for numerical columns.
st.header("Summary Statistics")
st.write(filtered_df[['Price(in Lakhs)', 'KM Driven', 'Car Age', 'Ownership']].describe())

st.markdown("---")

# --- 6. Visualizations ---
st.header("📊 Data Visualizations")

# Create a two-column layout for better organization.
col1, col2 = st.columns(2)

with col1:
    # Plot 1: Price Distribution
    st.subheader("Distribution of Car Prices")
    fig, ax = plt.subplots()
    sns.histplot(filtered_df['Price(in Lakhs)'], kde=True, ax=ax, bins=30, color='skyblue')
    ax.set_title("Price Distribution (in Lakhs)")
    st.pyplot(fig)

    # Plot 2: Cars by Brand
    st.subheader("Top 10 Car Brands by Count")
    top_10_brands = filtered_df['Brand'].value_counts().nlargest(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=top_10_brands.index, y=top_10_brands.values, ax=ax, palette="viridis")
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig)

with col2:
    # Plot 3: Price vs. Car Age
    st.subheader("Price vs. Car Age")
    fig, ax = plt.subplots()
    sns.scatterplot(x='Car Age', y='Price(in Lakhs)', data=filtered_df, ax=ax, alpha=0.5, color='coral')
    ax.set_title("Price Tends to Decrease with Age")
    st.pyplot(fig)
    
    # Plot 4: Boxplot of Price by Fuel Type
    st.subheader("Price Distribution by Fuel Type")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(x='Fuel Type', y='Price(in Lakhs)', data=filtered_df, ax=ax, palette="plasma")
    ax.set_title("Price Variation Across Fuel Types")
    st.pyplot(fig)

# --- 7. Correlation Heatmap ---
st.header("Correlation Heatmap")
st.write("This heatmap shows the correlation between numerical features. A value close to 1.0 indicates a strong positive relationship, while a value close to -1.0 indicates a strong negative relationship.")

# Select only numeric columns for the correlation calculation.
numeric_cols = filtered_df.select_dtypes(include=['number'])
corr = numeric_cols.corr()

# Create the heatmap plot.
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5, ax=ax)
ax.set_title("Feature Correlation Heatmap")
st.pyplot(fig)