import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# --- Page Configuration ---
st.set_page_config(
    page_title="Car Price EDA Dashboard",
    page_icon="📊",
    layout="wide"
)

# --- Custom UI Styling ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;700&display=swap');

    /* Main app background and font */
    .stApp {
        background-color: #f0f2f6;
        font-family: 'Roboto', sans-serif;
        color: #333;
    }

    /* Titles */
    h1, h2, h3 {
        color: #0d3b66 !important;
        font-weight: 700 !important;
    }
    
    h3 {
        font-size: 1.1rem !important;
        color: #5a7d9a !important;
        margin-bottom: 0.5rem !important;
        font-weight: 400 !important;
        text-transform: uppercase;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0d3b66 !important;
    }
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3, 
    section[data-testid="stSidebar"] label {
        color: #fafafa !important;
    }
    
    /* Dropdowns in sidebar */
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] span,
    section[data-testid="stSidebar"] .stMultiSelect div[data-baseweb="select"] span {
        color: #333 !important;
    }

    /* Custom Metric Cards */
    .metrics-container {
        display: flex;
        justify-content: space-around;
        gap: 1.5rem;
        margin: 1rem 0 2rem 0;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        text-align: center;
        flex: 1;
        border-bottom: 5px solid #17a2b8;
    }
    .metric-card p {
        font-size: 2.25rem;
        font-weight: 700;
        color: #0d3b66 !important;
        margin: 0;
    }

    /* Tabs Styling */
    .stTabs [role="tab"] {
        background-color: #e9ecef;
        color: #333;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        font-weight: 700;
        transition: background-color 0.3s, color 0.3s;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0d3b66 !important;
        color: white !important;
    }
    
    /* Plot styling */
    .stPlot {
        border-radius: 10px;
        padding: 1rem;
        background-color: #ffffff;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
</style>
""", unsafe_allow_html=True)

# --- Data Loading and Processing ---
@st.cache_data
def load_cleaned_data(file_path):
    df = pd.read_csv(file_path)
    if 'Ownership' in df.columns:
        df['Ownership'] = df['Ownership'].astype('category')
    return df

# Load your pre-cleaned CSV file
df = load_cleaned_data('src/cars24_cleaned.csv')

# --- Sidebar Filters ---
st.sidebar.header("📊 EDA Options")
st.sidebar.write("Choose Analysis Type")

analysis_type = st.sidebar.radio(
    "Choose Analysis Type",
    ["Single Feature Analysis", "Two-Feature Relationship", "Correlation Insights"]
)

all_brands = sorted(df['Brand'].unique())
top_brands_default = df['Brand'].value_counts().nlargest(5).index.tolist()

selected_brands = st.sidebar.multiselect(
    'Filter by Car Brand',
    options=all_brands,
    default=top_brands_default
)

if not selected_brands:
    st.warning("Please select at least one car brand from the sidebar.")
    st.stop()

filtered_df = df[df['Brand'].isin(selected_brands)]

# --- Main Dashboard ---
st.title("🔎 Exploratory Data Analysis Dashboard")
st.markdown("An interactive tool to visualize and understand the used car market.")

# --- Key Metrics ---
st.markdown("### Filtered Data at a Glance")

total_listings = f"{len(filtered_df):,}"
avg_price = f"₹{filtered_df['Price(in Lakhs)'].mean():.2f}"
avg_age = f"{filtered_df['Car Age'].mean():.1f}"

st.markdown(f"""
<div class="metrics-container">
    <div class="metric-card">
        <h3>Total Listings</h3>
        <p>🚗 {total_listings}</p>
    </div>
    <div class="metric-card">
        <h3>Average Price (Lakhs)</h3>
        <p>💰 {avg_price}</p>
    </div>
    <div class="metric-card">
        <h3>Average Car Age (Years)</h3>
        <p>📅 {avg_age}</p>
    </div>
</div>
""", unsafe_allow_html=True)

st.write("---")

# --- Analysis Sections ---
if analysis_type == "Single Feature Analysis":
    st.header("📊 Single Feature Analysis")
    feature_to_analyze = st.selectbox(
        "Select a Feature to Analyze",
        options=filtered_df.columns,
        index=list(filtered_df.columns).index('Price(in Lakhs)')
    )

    if pd.api.types.is_numeric_dtype(filtered_df[feature_to_analyze]):
        col1, col2 = st.columns(2)
        with col1:
            st.write("#### Histogram")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(filtered_df, x=feature_to_analyze, kde=True, ax=ax, color="#17a2b8")
            st.pyplot(fig, use_container_width=True)

        with col2:
            st.write("#### Box Plot")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(x=filtered_df[feature_to_analyze], ax=ax, color="#17a2b8")
            st.pyplot(fig, use_container_width=True)

    else:
        col1, col2 = st.columns(2)
        with col1:
            st.write("#### Count Plot")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(
                y=filtered_df[feature_to_analyze],
                ax=ax,
                order=filtered_df[feature_to_analyze].value_counts().index,
                palette='viridis'
            )
            st.pyplot(fig, use_container_width=True)

        with col2:
            st.write("#### Pie Chart")
            value_counts = filtered_df[feature_to_analyze].value_counts()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.pie(value_counts, labels=value_counts.index, autopct='%1.1f%%', startangle=90, wedgeprops=dict(width=0.4))
            st.pyplot(fig, use_container_width=True)

elif analysis_type == "Two-Feature Relationship":
    st.header("🔗 Two-Feature Relationship")

    col1, col2 = st.columns(2)
    with col1:
        x_var = st.selectbox("Select X-axis Variable", options=filtered_df.columns,
                             index=list(filtered_df.columns).index('Car Age'), key="x_var")
    with col2:
        y_var = st.selectbox("Select Y-axis Variable", options=filtered_df.columns,
                             index=list(filtered_df.columns).index('Price(in Lakhs)'), key="y_var")

    is_x_numeric = pd.api.types.is_numeric_dtype(filtered_df[x_var])
    is_y_numeric = pd.api.types.is_numeric_dtype(filtered_df[y_var])

    fig, ax = plt.subplots(figsize=(7, 5))

    if is_x_numeric and is_y_numeric:
        st.write("Scatter Plot")
        sns.scatterplot(data=filtered_df, x=x_var, y=y_var, ax=ax, alpha=0.6, color="#0d3b66")
        sns.regplot(data=filtered_df, x=x_var, y=y_var, scatter=False, color='#e63946', ax=ax)

    elif not is_x_numeric and is_y_numeric:
        st.write("Box Plot")
        sns.boxplot(data=filtered_df, x=x_var, y=y_var, ax=ax, palette="Blues")
        ax.tick_params(axis='x', rotation=45)

    elif is_x_numeric and not is_y_numeric:
        st.write("Box Plot")
        sns.boxplot(data=filtered_df, x=y_var, y=x_var, ax=ax, palette="Blues")
        ax.tick_params(axis='x', rotation=45)

    else:
        st.write("Heatmap")
        crosstab = pd.crosstab(filtered_df[x_var], filtered_df[y_var])
        sns.heatmap(crosstab, annot=True, fmt='d', cmap='YlGnBu', ax=ax)

    st.pyplot(fig, use_container_width=True)

elif analysis_type == "Correlation Insights":
    st.header("📈 Correlation Insights: Heatmap")

    corr = filtered_df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax, cbar=True)
    st.pyplot(fig, use_container_width=True)
