# InternNova Week 4 - Task 4
# Model Evaluation and Comparison

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score
)

# ==========================================
# 1. CLASSIFICATION MODEL EVALUATION
# ==========================================

dataset = load_breast_cancer()
X = dataset.data
y = dataset.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
log_model = LogisticRegression(max_iter=5000)
log_model.fit(X_train_scaled, y_train)
log_predictions = log_model.predict(X_test_scaled)

# Decision Tree
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)
tree_predictions = tree_model.predict(X_test)

# Metrics
log_accuracy = accuracy_score(y_test, log_predictions)
log_precision = precision_score(y_test, log_predictions)
log_recall = recall_score(y_test, log_predictions)

tree_accuracy = accuracy_score(y_test, tree_predictions)
tree_precision = precision_score(y_test, tree_predictions)
tree_recall = recall_score(y_test, tree_predictions)

print("=== CLASSIFICATION MODEL EVALUATION ===")

print("\nLogistic Regression")
print("Accuracy:", round(log_accuracy, 4))
print("Precision:", round(log_precision, 4))
print("Recall:", round(log_recall, 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, log_predictions))

print("\nDecision Tree")
print("Accuracy:", round(tree_accuracy, 4))
print("Precision:", round(tree_precision, 4))
print("Recall:", round(tree_recall, 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, tree_predictions))

# Classification comparison table
classification_comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree"],
    "Accuracy": [log_accuracy, tree_accuracy],
    "Precision": [log_precision, tree_precision],
    "Recall": [log_recall, tree_recall]
})

print("\nClassification Comparison:")
print(classification_comparison)

classification_comparison.to_csv(
    "Task4_Evaluation/classification_comparison.csv", index=False
)

# Classification comparison visualization
classification_comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall"]
].plot(kind="bar", figsize=(8, 5))

plt.title("Classification Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("Task4_Evaluation/classification_comparison.png")
plt.show()

# ==========================================
# 2. REGRESSION MODEL EVALUATION
# ==========================================

regression_data = pd.read_csv(
    "Task3_Regression/student_marks_dataset.csv"
)

X_reg = regression_data[["Study_Hours"]]
y_reg = regression_data["Marks"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

reg_model = __import__("sklearn.linear_model", fromlist=["LinearRegression"]).LinearRegression()
reg_model.fit(X_train_reg, y_train_reg)

reg_predictions = reg_model.predict(X_test_reg)

mae = mean_absolute_error(y_test_reg, reg_predictions)
mse = mean_squared_error(y_test_reg, reg_predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test_reg, reg_predictions)

print("\n=== REGRESSION MODEL EVALUATION ===")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

regression_comparison = pd.DataFrame({
    "Model": ["Linear Regression"],
    "MAE": [mae],
    "MSE": [mse],
    "RMSE": [rmse],
    "R2 Score": [r2]
})

print("\nRegression Comparison:")
print(regression_comparison)

regression_comparison.to_csv(
    "Task4_Evaluation/regression_comparison.csv", index=False
)

# Regression metrics visualization
plt.figure(figsize=(8, 5))
plt.bar(["MAE", "MSE", "RMSE"], [mae, mse, rmse])
plt.title("Linear Regression Error Metrics")
plt.ylabel("Error")
plt.tight_layout()
plt.savefig("Task4_Evaluation/regression_metrics.png")
plt.show()

print("\nAll evaluation results and graphs saved successfully!")