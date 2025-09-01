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
st.title("🔎 Advanced Exploratory Data Analysis")
st.markdown("Analyze single variables (Univariate) and relationships between two variables (Bivariate).")

st.sidebar.header("Data Filters")
# Sidebar filter for brand
selected_brands = st.sidebar.multiselect(
    'Filter by Car Brand',
    options=sorted(df['Brand'].unique()),
    default=sorted(df['Brand'].unique())[:5] # Default to first 5 brands for performance
)
filtered_df = df[df['Brand'].isin(selected_brands)]


# --- 4. Univariate Analysis Section ---
st.header("🔬 Univariate Analysis")
st.markdown("Explore the distribution and composition of individual features.")

# Create a selectbox for the user to choose a feature
feature_to_analyze = st.selectbox(
    "Select a Feature to Analyze",
    options=filtered_df.columns,
    index=list(filtered_df.columns).index('Price(in Lakhs)') # Default to 'Price'
)

# Check if the selected feature is numeric or categorical
if pd.api.types.is_numeric_dtype(filtered_df[feature_to_analyze]):
    # --- Analysis for NUMERIC feature ---
    st.subheader(f"Analysis of '{feature_to_analyze}' (Numeric)")
    
    # Create two columns for layout
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram
        fig_hist = px.histogram(
            filtered_df,
            x=feature_to_analyze,
            title=f"Distribution of {feature_to_analyze}",
            marginal="box" # Adds a box plot on top
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col2:
        # Summary statistics
        st.subheader("Summary Statistics")
        st.write(filtered_df[feature_to_analyze].describe())

else:
    # --- Analysis for CATEGORICAL feature ---
    st.subheader(f"Analysis of '{feature_to_analyze}' (Categorical)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Bar chart
        value_counts = filtered_df[feature_to_analyze].value_counts().reset_index()
        value_counts.columns = [feature_to_analyze, 'count']
        fig_bar = px.bar(
            value_counts,
            x=feature_to_analyze,
            y='count',
            title=f"Count of each category in {feature_to_analyze}"
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        
    with col2:
        # Pie chart
        fig_pie = px.pie(
            value_counts,
            names=feature_to_analyze,
            values='count',
            title=f"Proportion of each category in {feature_to_analyze}"
        )
        st.plotly_chart(fig_pie, use_container_width=True)


st.markdown("---")


# --- 5. Bivariate Analysis Section ---
st.header("🔄 Bivariate Analysis")
st.markdown("Explore the relationship between two different features.")

# Create two columns for variable selection
col1, col2 = st.columns(2)
with col1:
    x_var = st.selectbox(
        "Select the X-axis variable",
        options=filtered_df.columns,
        index=list(filtered_df.columns).index('Car Age')
    )
with col2:
    y_var = st.selectbox(
        "Select the Y-axis variable",
        options=filtered_df.columns,
        index=list(filtered_df.columns).index('Price(in Lakhs)')
    )

# Determine the type of plot based on the selected variable types
is_x_numeric = pd.api.types.is_numeric_dtype(filtered_df[x_var])
is_y_numeric = pd.api.types.is_numeric_dtype(filtered_df[y_var])

st.subheader(f"Relationship between '{x_var}' and '{y_var}'")

# --- Generate the appropriate plot ---
if is_x_numeric and is_y_numeric:
    # Numeric vs. Numeric -> Scatter Plot
    st.write("Displaying **Scatter Plot** for two numeric variables.")
    fig = px.scatter(
        filtered_df,
        x=x_var,
        y=y_var,
        title=f"{y_var} vs. {x_var}",
        trendline="ols" # Adds a regression line
    )
    st.plotly_chart(fig, use_container_width=True)

elif not is_x_numeric and is_y_numeric:
    # Categorical (X) vs. Numeric (Y) -> Box Plot
    st.write("Displaying **Box Plot** for a categorical and a numeric variable.")
    fig = px.box(
        filtered_df,
        x=x_var,
        y=y_var,
        title=f"{y_var} distribution across {x_var}"
    )
    st.plotly_chart(fig, use_container_width=True)

elif is_x_numeric and not is_y_numeric:
    # Numeric (X) vs. Categorical (Y) -> Box Plot (swapped)
    st.write("Displaying **Box Plot** for a numeric and a categorical variable.")
    fig = px.box(
        filtered_df,
        x=y_var,
        y=x_var,
        title=f"{x_var} distribution across {y_var}"
    )
    st.plotly_chart(fig, use_container_width=True)

else:
    # Categorical vs. Categorical -> Heatmap
    st.write("Displaying **Heatmap** for two categorical variables.")
    crosstab = pd.crosstab(filtered_df[x_var], filtered_df[y_var])
    fig = px.imshow(
        crosstab,
        text_auto=True,
        title=f"Heatmap of {x_var} vs. {y_var}"
    )
    st.plotly_chart(fig, use_container_width=True)