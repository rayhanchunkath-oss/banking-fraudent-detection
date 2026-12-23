
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# 1. Fraud vs legitimate transactions
print("Transaction distribution:")
print(data["Class"].value_counts())

plt.figure(figsize=(7, 5))
sns.countplot(x="Class", data=data)
plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.show()

# 2. Transaction amount distribution
plt.figure(figsize=(8, 5))
sns.histplot(data["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.show()

# 3. Compare transaction amounts
plt.figure(figsize=(8, 5))
sns.boxplot(x="Class", y="Amount", data=data)
plt.title("Transaction Amount: Fraud vs Legitimate")
plt.show()

# 4. Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(data.corr(), cmap="coolwarm")
plt.title("Transaction Correlation Heatmap")
plt.show()

print("EDA completed successfully!")
plt.yscale("log")
plt.show()