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
        color: #0d3b66 !important; /* Dark Slate Blue */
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
        background-color: #0d3b66 !important; /* Dark Slate Blue */
    }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] label {
        color: #fafafa !important; /* Off-white text */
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
        border-bottom: 5px solid #17a2b8; /* Teal accent */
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
        background-color: #0d3b66 !important; /* Dark blue for active tab */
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
    """ Loads the pre-cleaned dataset and ensures correct data types for plotting. """
    df = pd.read_csv(file_path)
    if 'Ownership' in df.columns:
        df['Ownership'] = df['Ownership'].astype('category')
    return df

# Load your pre-cleaned CSV file
df = load_cleaned_data('src/cars24_cleaned.csv')

# --- Sidebar Filters ---
st.sidebar.header("📊 Data Filters")
st.sidebar.write("Use the filters below to explore the dataset.")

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

# --- Analysis Tabs ---
tab1, tab2 = st.tabs(["🔬 Single Feature Analysis", "🔄 Feature Relationships"])

with tab1:
    st.header("Analyze Single Variables")
    st.markdown("Explore the distribution and composition of individual features.")

    feature_to_analyze = st.selectbox(
        "Select a Feature to Analyze",
        options=filtered_df.columns,
        index=list(filtered_df.columns).index('Price(in Lakhs)')
    )

    plot_container = st.container()
    with plot_container:
        if pd.api.types.is_numeric_dtype(filtered_df[feature_to_analyze]):
            st.subheader(f"Analysis of '{feature_to_analyze}' (Numeric)")
            col1, col2 = st.columns(2)
            with col1:
                st.write("#### Histogram")
                fig, ax = plt.subplots() 
                sns.histplot(filtered_df, x=feature_to_analyze, kde=True, ax=ax, color="#17a2b8")
                ax.set_title(f"Distribution of {feature_to_analyze}")
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True, use_container_width=True)

            with col2:
                st.write("#### Box Plot")
                fig, ax = plt.subplots()
                sns.boxplot(x=filtered_df[feature_to_analyze], ax=ax, color="#17a2b8")
                ax.set_title(f"Box Plot of {feature_to_analyze}")
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True, use_container_width=True)

        else:
            st.subheader(f"Analysis of '{feature_to_analyze}' (Categorical)")
            col1, col2 = st.columns(2)
            with col1:
                st.write("#### Count Plot")
                fig, ax = plt.subplots()
                sns.countplot(
                    y=filtered_df[feature_to_analyze],
                    ax=ax,
                    order=filtered_df[feature_to_analyze].value_counts().index,
                    palette='viridis'
                )
                ax.set_title(f"Count of each category in {feature_to_analyze}")
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True, use_container_width=True)

            with col2:
                st.write("#### Pie Chart")
                value_counts = filtered_df[feature_to_analyze].value_counts()
                fig, ax = plt.subplots()
                ax.pie(value_counts, labels=value_counts.index, autopct='%1.1f%%', startangle=90, wedgeprops=dict(width=0.4))
                ax.axis('equal')
                ax.set_title(f"Proportion of each category in {feature_to_analyze}")
                st.pyplot(fig, clear_figure=True, use_container_width=True)

with tab2:
    st.header("Analyze Relationships Between Two Variables")
    st.markdown("Explore how different features interact with each other.")

    col1, col2 = st.columns(2)
    with col1:
        x_var = st.selectbox("Select X-axis Variable", options=filtered_df.columns,
                             index=list(filtered_df.columns).index('Car Age'), key="x_var")
    with col2:
        y_var = st.selectbox("Select Y-axis Variable", options=filtered_df.columns,
                             index=list(filtered_df.columns).index('Price(in Lakhs)'), key="y_var")

    plot_container_2 = st.container()
    with plot_container_2:
        is_x_numeric = pd.api.types.is_numeric_dtype(filtered_df[x_var])
        is_y_numeric = pd.api.types.is_numeric_dtype(filtered_df[y_var])

        st.subheader(f"Relationship between '{x_var}' and '{y_var}'")
        fig_bivar, ax_bivar = plt.subplots()

        if is_x_numeric and is_y_numeric:
            st.write("Displaying **Scatter Plot**.")
            sns.scatterplot(data=filtered_df, x=x_var, y=y_var, ax=ax_bivar, alpha=0.6, color="#0d3b66")
            sns.regplot(data=filtered_df, x=x_var, y=y_var, scatter=False, color='#e63946', ax=ax_bivar)
            ax_bivar.set_title(f"{y_var} vs. {x_var}")

        elif not is_x_numeric and is_y_numeric:
            st.write("Displaying **Box Plot**.")
            sns.boxplot(data=filtered_df, x=x_var, y=y_var, ax=ax_bivar, palette="Blues")
            ax_bivar.set_title(f"{y_var} distribution across {x_var}")
            ax_bivar.tick_params(axis='x', rotation=45)

        elif is_x_numeric and not is_y_numeric:
            st.write("Displaying **Box Plot**.")
            sns.boxplot(data=filtered_df, x=y_var, y=x_var, ax=ax_bivar, palette="Blues")
            ax_bivar.set_title(f"{x_var} distribution across {y_var}")
            ax_bivar.tick_params(axis='x', rotation=45)

        else:
            st.write("Displaying **Heatmap**.")
            crosstab = pd.crosstab(filtered_df[x_var], filtered_df[y_var])
            sns.heatmap(crosstab, annot=True, fmt='d', cmap='YlGnBu', ax=ax_bivar)
            ax_bivar.set_title(f"Heatmap of {x_var} vs. {y_var}")
        
        fig_bivar.tight_layout()
        st.pyplot(fig_bivar, clear_figure=True, use_container_width=True)
