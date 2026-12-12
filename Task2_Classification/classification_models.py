# InternNova Week 4 - Task 2
# Classification Models: Logistic Regression and Decision Tree

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load Dataset
dataset = load_breast_cancer()

df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
df["target"] = dataset.target

print("Dataset Loaded Successfully!")
print("\nDataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# 2. Explore Dataset
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df["target"].value_counts())

# 3. Select Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# 5. Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Train Logistic Regression Model
log_model = LogisticRegression(max_iter=5000)
log_model.fit(X_train_scaled, y_train)

log_predictions = log_model.predict(X_test_scaled)

# 7. Train Decision Tree Model
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_test)

# 8. Evaluate Logistic Regression
log_accuracy = accuracy_score(y_test, log_predictions)

print("\n--- Logistic Regression ---")
print("Accuracy:", log_accuracy)
print(classification_report(y_test, log_predictions, target_names=dataset.target_names))

# 9. Evaluate Decision Tree
tree_accuracy = accuracy_score(y_test, tree_predictions)

print("\n--- Decision Tree Classifier ---")
print("Accuracy:", tree_accuracy)
print(classification_report(y_test, tree_predictions, target_names=dataset.target_names))

# 10. Confusion Matrices
log_cm = confusion_matrix(y_test, log_predictions)
tree_cm = confusion_matrix(y_test, tree_predictions)

# 11. Visualize Confusion Matrices
plt.figure(figsize=(6, 4))
sns.heatmap(log_cm, annot=True, fmt="d", cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("Task2_Classification/logistic_regression_cm.png")
plt.show()

plt.figure(figsize=(6, 4))
sns.heatmap(tree_cm, annot=True, fmt="d", cmap="Greens")
plt.title("Decision Tree - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("Task2_Classification/decision_tree_cm.png")
plt.show()

# 12. Model Comparison
comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree"],
    "Accuracy": [log_accuracy, tree_accuracy]
})

print("\n--- Model Comparison ---")
print(comparison)

comparison.to_csv("Task2_Classification/model_comparison.csv", index=False)

# 13. Save Dataset
df.to_csv("Task2_Classification/breast_cancer_dataset.csv", index=False)

print("\nDataset and comparison results saved successfully!")