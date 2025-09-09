import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

@st.cache_data
def load_data(file_path):
    df = pd.read_csv(file_path)
    # Ensure Ownership is treated as a category for correct plotting
    if 'Ownership' in df.columns:
        df['Ownership'] = df['Ownership'].astype('category')
    return df

df = load_data('src/cars24_cleaned.csv')

st.title("📊 Exploratory Data Analysis Dashboard")
st.sidebar.header("Filter Controls")

selected_brands = st.sidebar.multiselect('Filter by Brand', options=sorted(df['Brand'].unique()), default=sorted(df['Brand'].unique()))
filtered_df = df[df['Brand'].isin(selected_brands)]

st.header("Filtered Data Overview")
st.write(f"Displaying **{len(filtered_df)}** records.")
if st.checkbox("Show Data Table"):
    st.dataframe(filtered_df.head())

st.header("Visualizations")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Distribution of Car Prices")
    fig, ax = plt.subplots()
    sns.histplot(filtered_df['Price(in Lakhs)'], kde=True, ax=ax)
    st.pyplot(fig)

with col2:
    st.subheader("Price vs. Car Age")
    fig, ax = plt.subplots()
    sns.scatterplot(x='Car Age', y='Price(in Lakhs)', data=filtered_df, ax=ax, alpha=0.5)
    st.pyplot(fig)
    