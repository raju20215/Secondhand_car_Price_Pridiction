# 🚗 Car Price Prediction - Intelligent Valuation Tool

![Project Status](https://img.shields.io/badge/Status-Completed-success)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42-red)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7-green)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-1.4-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

**An end-to-end Machine Learning web application that accurately predicts used car prices based on vehicle specifications, utilizing XGBoost and SHAP for transparent, data-driven valuations.**

---

## 📖 Table of Contents
- [Problem Statement](#-problem-statement)
- [Project Objective](#-project-objective)
- [Technical Architecture](#-technical-architecture)
- [Key Features](#-key-features)
- [Technologies Used](#-technologies-used)
- [Model Performance](#-model-performance)
- [Installation & Usage](#-installation--usage)
- [Project Structure](#-project-structure)
- [Future Enhancements](#-future-enhancements)
- [License](#-license)

---

## ❓ Problem Statement
The used car market is often opaque, with prices fluctuating wildly based on arbitrary factors. Sellers struggle to price their vehicles competitively, while buyers often face uncertainty about fair market value. Traditional valuation methods lack transparency and fail to account for the complex interplay of vehicle features like age, mileage, fuel type, and brand value simultaneously.

## 🎯 Project Objective
This project aims to democratize car valuation by building a robust Machine Learning model wrapped in a user-friendly interface.
*   **Accuracy:** Deliver precise price estimates using advanced ensemble learning techniques.
*   **Transparency:** Use Explainable AI (XAI) to show *why* a car accepts a specific valuation.
*   **Accessibility:** Provide an intuitive web dashboard for non-technical users to explore data and get instant predictions.

---

## 🏗️ Technical Architecture

The system follows a standard Data Science lifecycle integrated into a modern web app structure:

1.  **Data Ingestion & Cleaning:** Raw data from Cars24 containing ~9000 records.
2.  **Exploratory Data Analysis (EDA):** In-depth analysis of feature correlations and distributions.
3.  **Feature Engineering:**
    *   Derived metrics like `Car Age` from year.
    *   Categorical encoding (OneHotEncoding) for Brand, Model, Fuel, etc.
    *   Standard scaling for numerical inputs.
4.  **Model Development:**
    *   Tested Linear Regression, Random Forest, and XGBoost.
    *   Optimized **XGBoost Regressor** via `RandomizedSearchCV`.
5.  **Deployment:** Interactive Streamlit application with separate modules for EDA and Prediction.

---

## 🌟 Key Features

### 1. 📊 Interactive EDA Dashboard
*   **Univariate Analysis:** Visualize relationships between price and individual factors (e.g., "Do diesel cars hold value better?").
*   **Correlation Heatmaps:** Understand collinearity between features.
*   **Dynamic filtering:** Drill down into specific brands or fuel types.

### 2. 🧠 Smart Prediction Engine
*   **Instant Valuation:** Users input car details (Brand, Model, Km Driven, etc.) and get a price in real-time.
*   **Robust Preprocessing:** Handles missing data and scales inputs automatically.

### 3. 🔍 Explainable AI (SHAP)
*   **Transparency First:** Integrated **SHAP (SHapley Additive exPlanations)** to visualize feature importance.
*   **Force Plots:** See exactly how specific features (e.g., "Low Mileage") push the price up or down from the baseline.

---

## 🛠️ Technologies Used

| Category | Technologies |
| :--- | :--- |
| **Language** | Python 3.11 |
| **Frontend** | Streamlit, HTML/CSS (Custom styling) |
| **ML Libraries** | Scikit-learn, XGBoost, SHAP |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **DevOps** | Git, Docker (Optional) |

---

## 📈 Model Performance

After rigorous hyperparameter tuning, the **XGBoost** model achieved the best performance, outperforming Linear Regression and Random Forest.

| Metric | Score | Description |
| :--- | :--- | :--- |
| **R² Score (Test)** | **0.8952** | The model explains ~90% of the variance in car prices. |
| **MAE** | **0.95 Lakhs** | On average, predictions are within ₹95k of the actual price. |

*Key Insights from Training:*
*   **Car Age** and **Kilometers Driven** are the strongest negative predictors of price.
*   **Transmission Type (Automatic)** and specific **Brands** significantly boost valuation.

---

## 💻 Installation & Usage

### Prerequisites
*   Python 3.8+
*   pip

### Steps

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/raju20215/Secondhand_car_Price_Pridiction.git
    cd Car_Price_Prediction
    ```

2.  **Create a Virtual Environment**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Application**
    ```bash
    streamlit run src/streamlit_app.py
    ```

5.  **Access the App**
    Open your browser and navigate to `http://localhost:8501`.

---

## 📂 Project Structure

```
Car_Price_Prediction/
├── src/
│   ├── pages/
│   │   ├── EDA.py              # Exploratory Data Analysis Dashboard
│   │   └── Prediction.py       # Main Prediction Interface logic
│   ├── streamlit_app.py        # Entry point for the App
│   ├── car24-price-prediction.ipynb  # Jupyter Notebook for Training & Experiments
│   ├── car_price_predictor.pkl # Serialized Machine Learning Pipeline
│   └── cars24_cleaned.csv      # Processed Dataset
├── .gitignore
├── requirements.txt            # Python Dependencies
├── README.md                   # Project Documentation
└── LICENSE                     # MIT License
```

---

## 🚀 Future Enhancements
*   **Deep Learning Integration:** Experiment with Neural Networks for potential accuracy gains.
*   **Live Data Fetching:** Integreate web scraping to keep market data current.
*   **Mobile App:** Convert the interface to a React Native mobile application.
*   **OCR Support:** Allow users to upload RC/Maintenance documents to auto-fill details.

---

## 📄 License
Distributed under the MIT License. See `LICENSE` for more information.

---

### 👤 Author
**Raju**
*   [LinkedIn](https://linkedin.com/in/yourprofile)
*   [GitHub](https://github.com/raju20215)
