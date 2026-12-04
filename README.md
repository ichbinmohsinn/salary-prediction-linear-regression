
# Salary Prediction using Linear Regression

A supervised machine learning project that estimates salary based on years of professional experience.

The model was developed and evaluated in Google Colab and integrated into an interactive Streamlit application.

## Live Demo

https://salary-prediction-linear-regression-mrk.streamlit.app/

## Project Objectives

- Explore the relationship between experience and salary.
- Apply Simple Linear Regression to a numerical dataset.
- Evaluate model performance using regression metrics.
- Deploy a trained machine learning model.

## Dataset

Source: Kaggle

https://www.kaggle.com/rsadiq/salary/data

Features:

- YearsExperience: Independent variable
- Salary: Dependent variable

## Methodology

1. Data collection and exploration
2. Data quality checks
3. Exploratory Data Analysis
4. Feature and target separation
5. Train-test split (80:20)
6. Linear Regression training
7. Model evaluation
8. Model serialization
9. Streamlit deployment

## Model Performance

| Metric | Result |
|---|---:|
| R2 Score | 0.8914 |
| MAE | 6,692.36 |
| MSE | 55,761,791.31 |
| RMSE | 7,467.38 |

The model accounted for approximately 89.14% of the observed salary variation in the testing dataset.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Plotly
- Streamlit
- Google Colab

## Application Features

- Interactive salary prediction
- Dynamic regression visualization
- Model performance dashboard
- Regression equation
- Project methodology

## Installation

Install the required dependencies:

    python -m pip install -r requirements.txt

Run the application:

    python -m streamlit run app.py

## Limitations

The model uses a small dataset and considers only
professional experience. Other factors affecting
salary are not included.

This project is intended for educational purposes.

## Author

Mohsin Raza 
