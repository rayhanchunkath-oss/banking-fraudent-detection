
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

# 1. Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# 2. Separate input and output
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Scale Time and Amount
scaler = StandardScaler()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# 5. Create model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

# 6. Train model
print("Training model...")
model.fit(X_train, y_train)

# 7. Predict transactions
predictions = model.predict(X_test)

# 8. Evaluate model
print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, predictions))

# 9. Precision-recall evaluation
probabilities = model.predict_proba(X_test)[:, 1]

print(
    "\nPR-AUC:",
    average_precision_score(y_test, probabilities)
)

# 10. Save model and scaler
joblib.dump(model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nMODEL TRAINED AND SAVED SUCCESSFULLY!")
