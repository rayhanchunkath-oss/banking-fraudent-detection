
import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Banking Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Banking Fraud Detection System")
st.caption("Machine Learning Based Credit Card Fraud Detection")

# DATASET
DATA_PATH = "dataset/creditcard.csv"

FEATURES = ["Time", "Amount"] + [
    f"V{i}" for i in range(1, 29)
]

# TRAIN BOTH MODELS
@st.cache_resource
def train_models():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "creditcard.csv not found in dataset folder."
        )

    data = pd.read_csv(DATA_PATH)

    X = data[FEATURES]
    y = data["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    preprocessor = ColumnTransformer(
        [
            ("scale", StandardScaler(), ["Time", "Amount"])
        ],
        remainder="passthrough"
    )

    models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            ))
        ]),

        "Random Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ])
    }

    results = {}

    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "pr_auc": average_precision_score(
                y_test, probabilities
            ),
            "matrix": confusion_matrix(y_test, predictions),
            "report": classification_report(
                y_test, predictions, zero_division=0
            )
        }

    return data, results

# LOAD MODELS
try:
    with st.spinner("Training machine learning models..."):
        data, results = train_models()

except Exception as e:
    st.error(str(e))
    st.stop()

# SIDEBAR
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Model Comparison",
        "Confusion Matrix",
        "Fraud Detection"
    ]
)

# DASHBOARD
if page == "Dashboard":

    st.header("📊 Dashboard")

    total = len(data)
    fraud = int(data["Class"].sum())
    legitimate = total - fraud

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", f"{total:,}")
    col2.metric("Fraud Transactions", f"{fraud:,}")
    col3.metric("Legitimate Transactions", f"{legitimate:,}")

    st.subheader("Transaction Distribution")

    chart_data = pd.DataFrame({
        "Transaction Type": ["Legitimate", "Fraud"],
        "Count": [legitimate, fraud]
    })

    st.bar_chart(
        chart_data.set_index("Transaction Type")
    )

    st.subheader("Fraud Percentage")

    st.write(
        f"Fraud transactions represent "
        f"{fraud / total * 100:.3f}% of the dataset."
    )

    st.subheader("Dataset Preview")
    st.dataframe(data.head(10), use_container_width=True)

# MODEL COMPARISON
elif page == "Model Comparison":

    st.header("🤖 Model Comparison")

    comparison = pd.DataFrame({
        name: {
            "Accuracy": result["accuracy"],
            "Precision": result["precision"],
            "Recall": result["recall"],
            "F1 Score": result["f1"],
            "PR-AUC": result["pr_auc"]
        }
        for name, result in results.items()
    }).T

    st.dataframe(
        comparison.style.format("{:.4f}"),
        use_container_width=True
    )

    st.subheader("Performance Graph")

    st.bar_chart(comparison)

    best_model = max(
        results,
        key=lambda name: results[name]["pr_auc"]
    )

    st.success(
        f"Best model by PR-AUC: {best_model}"
    )

# CONFUSION MATRIX
elif page == "Confusion Matrix":

    st.header("📈 Confusion Matrix")

    selected = st.selectbox(
        "Select Model",
        list(results.keys())
    )

    matrix = results[selected]["matrix"]

    fig, ax = plt.subplots()

    ax.imshow(matrix, cmap="Blues")

    ax.set_title(selected + " Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_yticklabels(["Legitimate", "Fraud"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    st.pyplot(fig)
    plt.close(fig)

    st.write("0 = Legitimate | 1 = Fraud")

    st.subheader("Classification Report")
    st.code(results[selected]["report"])

# FRAUD DETECTION
elif page == "Fraud Detection":

    st.header("🔍 Check Transaction")

    st.info(
        "Enter transaction values to check "
        "whether a transaction is potentially fraudulent."
    )

    selected = st.selectbox(
        "Choose Machine Learning Model",
        list(results.keys())
    )

    time = st.number_input(
        "Transaction Time",
        min_value=0.0,
        value=1000.0
    )

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=100.0
    )

    st.subheader("Enter V1 to V28")

    values = {}

    with st.expander("Transaction Features V1–V28", expanded=True):

        for i in range(1, 29):

            values[f"V{i}"] = st.number_input(
                f"V{i}",
                value=0.0,
                format="%.6f",
                key=f"feature_{i}"
            )

    if st.button("Check Transaction", type="primary"):

        input_data = pd.DataFrame(
            [[time, amount] + list(values.values())],
            columns=FEATURES
        )

        model = results[selected]["model"]

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][
            list(model.classes_).index(1)
        ] * 100

        st.divider()
        st.subheader("Detection Result")

        st.metric(
            "Fraud Probability",
            f"{probability:.2f}%"
        )

        if prediction == 1:
            st.error("⚠️ Potential Fraudulent Transaction Detected!")
        else:
            st.success("✅ Transaction Classified as Legitimate")

        st.caption(
            "Educational demonstration only. "
            "This is not a production banking security system."
        )

        # SAVE RESULT FOR DOWNLOAD
        result_row = {
            "Time": time,
            "Amount": amount,
            "Model": selected,
            "Fraud Probability (%)": probability,
            "Prediction": "Fraud" if prediction == 1 else "Legitimate"
        }

        report = pd.DataFrame([result_row])

        st.download_button(
            "⬇️ Download Transaction Report",
            data=report.to_csv(index=False),
            file_name="fraud_detection_report.csv",
            mime="text/csv"
        )

