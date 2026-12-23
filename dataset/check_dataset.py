
import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/creditcard.csv")

# Display first five transactions
print("FIRST FIVE TRANSACTIONS:")
print(data.head())

# Display dataset information
print("\nDATASET SHAPE:")
print(data.shape)

# Count legitimate and fraudulent transactions
print("\nTRANSACTION CLASS COUNTS:")
print(data["Class"].value_counts())

# Check for missing values
print("\nMISSING VALUES:")
print(data.isnull().sum().sum())
