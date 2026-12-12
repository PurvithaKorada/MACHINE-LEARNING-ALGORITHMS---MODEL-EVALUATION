# InternNova Week 4 - Task 5
# Mini Project: Machine Learning Model Comparison
# Breast Cancer Classification

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# 1. Problem Definition
print("MINI PROJECT: BREAST CANCER CLASSIFICATION")

# 2. Load Dataset
dataset = load_breast_cancer()

df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
df["target"] = dataset.target

print("\nDataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# Save dataset
df.to_csv("Task5_Mini_Project/breast_cancer_dataset.csv", index=False)

# 3. Data Analysis
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nClass Distribution:")
print(df["target"].value_counts())

# Visualization 1: Class distribution
plt.figure(figsize=(6, 4))
sns.countplot(x=df["target"])
plt.title("Breast Cancer Dataset - Class Distribution")
plt.xlabel("Target (0 = Malignant, 1 = Benign)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("Task5_Mini_Project/class_distribution.png")
plt.show()

# 4. Feature Selection
X = df.drop("target", axis=1)
y = df["target"]

# 5. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Model 1: Logistic Regression
log_model = LogisticRegression(max_iter=5000)
log_model.fit(X_train_scaled, y_train)

log_predictions = log_model.predict(X_test_scaled)

# 8. Model 2: Decision Tree
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

# 9. Predictions
print("\nLogistic Regression Predictions:")
print(log_predictions[:10])

print("\nDecision Tree Predictions:")
print(tree_predictions[:10])

# 10. Evaluation
models = {
    "Logistic Regression": log_predictions,
    "Decision Tree": tree_predictions
}

results = []

for model_name, predictions in models.items():
    results.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions)
    })

comparison = pd.DataFrame(results)

print("\n--- MODEL COMPARISON ---")
print(comparison)

comparison.to_csv(
    "Task5_Mini_Project/model_comparison.csv", index=False
)

# Detailed reports
print("\nLogistic Regression Report:")
print(classification_report(
    y_test, log_predictions, target_names=dataset.target_names
))

print("\nDecision Tree Report:")
print(classification_report(
    y_test, tree_predictions, target_names=dataset.target_names
))

# Visualization 2: Model Comparison
comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(kind="bar", figsize=(9, 5))

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("Task5_Mini_Project/model_comparison.png")
plt.show()

# Visualization 3: Logistic Regression Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(
    confusion_matrix(y_test, log_predictions),
    annot=True,
    fmt="d",
    cmap="Blues"
)
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("Task5_Mini_Project/logistic_regression_confusion_matrix.png")
plt.show()

# Visualization 4: Decision Tree Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(
    confusion_matrix(y_test, tree_predictions),
    annot=True,
    fmt="d",
    cmap="Greens"
)
plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("Task5_Mini_Project/decision_tree_confusion_matrix.png")
plt.show()

print("\nMini Project Completed Successfully!")
print("Dataset, comparison table and visualizations saved!")