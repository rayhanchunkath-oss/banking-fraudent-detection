
# Banking Fraud Detection Using Machine Learning

## Project Overview

This project uses Machine Learning to identify potentially fraudulent credit card transactions. It analyses transaction data and predicts whether a transaction is legitimate or fraudulent.

The project is developed using Python and Streamlit.

## Machine Learning Algorithms

Two machine learning algorithms are used:

1. Logistic Regression
2. Random Forest Classifier

## Project Features

- Interactive web application using Streamlit.
- Credit card transaction analysis.
- Fraud and legitimate transaction prediction.
- Fraud probability estimation.
- Comparison of Logistic Regression and Random Forest.
- Model performance evaluation.
- Confusion matrix visualization.
- CSV download of prediction results.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib

## Dataset

This project uses the Credit Card Fraud Detection dataset.

The dataset contains anonymized transaction features (V1–V28), transaction time, amount, and class labels.

The dataset is not included in this repository. Download it from its authorised source and place the file at:

`dataset/creditcard.csv`

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rayhanchunkath-oss/banking-fraud-detection.git
```

### 2. Open the project folder

```bash
cd banking-fraud-detection
```

### 3. Install the required libraries

```bash
pip install streamlit pandas numpy scikit-learn matplotlib
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your web browser.

## Project Objective

The main objective is to demonstrate how machine learning can help identify suspicious credit card transactions and compare the performance of different classification algorithms.

## Disclaimer

This project is developed for educational purposes only. It is not a production banking fraud detection system. Predictions are not guaranteed to identify every fraudulent transaction.

## Author

**Mohammed Rayhan**

B.Tech Computer Science and Engineering (Data Science)
