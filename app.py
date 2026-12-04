
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Salary Prediction Model",
    page_icon="📊",
    layout="wide"
)

# Load the trained regression model
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "salary_model.joblib")


model = load_model()

# Training data boundaries
MIN_EXPERIENCE = 1.1
MAX_EXPERIENCE = 13.5

slope = model.coef_[0]
intercept = model.intercept_

# Application header
st.title("Salary Prediction")
st.caption("A machine learning application using Simple Linear Regression")

st.markdown(
    "Estimate salary based on professional experience "
    "using a trained Linear Regression model."
)

st.divider()

# Sidebar
st.sidebar.title("Project Overview")

st.sidebar.markdown("""
**Algorithm:** Linear Regression

**Learning Type:** Supervised Learning

**Feature:** Years of Experience

**Target:** Salary

**Training Split:** 80%

**Testing Split:** 20%

**Dataset Source:** Kaggle
""")

st.sidebar.divider()

st.sidebar.markdown("""
**Developed by**

Mohsin Raza
BSc Computing
Arden University, UK

""")

# Application tabs
predictor_tab, performance_tab, methodology_tab = st.tabs([
    "Salary Predictor",
    "Model Performance",
    "Methodology"
])

with predictor_tab:

    st.subheader("Estimate Your Salary")

    left, right = st.columns([1, 2])

    with left:

        experience = st.slider(
            "Years of professional experience",
            min_value=MIN_EXPERIENCE,
            max_value=MAX_EXPERIENCE,
            value=5.0,
            step=0.1
        )

        input_data = pd.DataFrame({
            "YearsExperience": [experience]
        })

        prediction = model.predict(input_data)[0]

        st.metric(
            "Estimated Salary",
            f"{prediction:,.2f}"
        )

        st.caption("Amount expressed in dataset salary units.")

        st.metric(
            "Estimated Increase Per Year",
            f"{slope:,.2f}"
        )

        st.info(
            "Predictions are restricted to the experience "
            "range covered by the training dataset."
        )

    with right:

        # Generate predictions across the training range
        experience_range = np.linspace(
            MIN_EXPERIENCE,
            MAX_EXPERIENCE,
            100
        )

        graph_data = pd.DataFrame({
            "YearsExperience": experience_range
        })

        salary_range = model.predict(graph_data)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=experience_range,
            y=salary_range,
            mode="lines",
            name="Regression Line",
            line=dict(color="#2563EB", width=3)
        ))

        fig.add_trace(go.Scatter(
            x=[experience],
            y=[prediction],
            mode="markers",
            name="Your Prediction",
            marker=dict(color="#16A34A", size=13)
        ))

        fig.update_layout(
            title="Salary vs Years of Experience",
            xaxis_title="Years of Experience",
            yaxis_title="Predicted Salary",
            height=420,
            legend=dict(orientation="h")
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Regression Equation")

    st.latex(
        r"\hat{y} = mx + c"
    )

    st.code(
        f"Salary = {slope:.2f} × Experience + {intercept:.2f}",
        language="text"
    )

    st.write(
        "The slope represents the estimated change in salary "
        "for each additional year of experience."
    )


with performance_tab:

    st.subheader("Model Evaluation")

    st.caption(
        "Performance measured on the held-out testing dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("R² Score", "0.8914")
    col2.metric("MAE", "6,692.36")
    col3.metric("RMSE", "7,467.38")
    col4.metric("MSE", "55,761,791.31")

    st.divider()

    st.subheader("Understanding the Results")

    evaluation = pd.DataFrame({
        "Metric": ["MAE", "RMSE"],
        "Value": [6692.36, 7467.38]
    })

    error_chart = px.bar(
        evaluation,
        x="Metric",
        y="Value",
        text_auto=".2f",
        title="Prediction Error Comparison",
        color="Metric"
    )

    error_chart.update_layout(
        showlegend=False,
        yaxis_title="Salary Units"
    )

    st.plotly_chart(
        error_chart,
        use_container_width=True
    )

    st.markdown("""
    - **R²:** The model accounts for approximately 89.14%
      of salary variation in the testing dataset.
    - **MAE:** The average absolute prediction error.
    - **MSE:** The average squared prediction error.
    - **RMSE:** The square root of the mean squared error.
    """)

    st.info(
        "R² measures explained variation. It does not mean "
        "that 89.14% of predictions are correct."
    )


with methodology_tab:

    st.subheader("Project Methodology")

    st.markdown("""
    ### 1. Data Collection

    The salary dataset was obtained from Kaggle and
    loaded into Google Colab using Pandas.

    ### 2. Data Exploration

    The dataset was examined using descriptive statistics,
    missing-value checks and duplicate checks.

    ### 3. Exploratory Data Analysis

    Scatter plots and correlation analysis were used
    to examine the relationship between experience
    and salary.

    ### 4. Data Splitting

    The dataset was divided into training and testing
    subsets using an 80:20 ratio.

    A random state of 42 was selected for reproducibility.

    ### 5. Model Training

    Simple Linear Regression was trained using
    the Scikit-learn library.

    The algorithm estimates the slope and intercept
    by minimising the sum of squared residuals.

    ### 6. Model Evaluation

    The model was evaluated using MAE, MSE, RMSE
    and the R-squared score.

    ### 7. Deployment

    The trained model was exported using Joblib
    and integrated into a Streamlit web application.
    """)

    st.divider()

    st.subheader("Dataset Source")

    st.markdown(
        "[Salary Dataset — Kaggle]"
        "(https://www.kaggle.com/rsadiq/salary/data)"
    )

    st.subheader("Model Limitations")

    st.markdown("""
    - The model uses only one independent variable.
    - The dataset contains a limited number of observations.
    - Education, industry, location and job role are excluded.
    - The model assumes a linear relationship.
    - Predictions should not be treated as actual salary offers.
    """)

    st.warning(
        "This application is an educational machine learning "
        "project, not a professional salary assessment tool."
    )

st.divider()
