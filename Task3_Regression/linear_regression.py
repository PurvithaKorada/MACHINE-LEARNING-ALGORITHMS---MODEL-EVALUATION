# InternNova Week 4 - Task 3
# Linear Regression - Student Marks Prediction

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Create Dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                    2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "Marks": [35, 40, 45, 50, 55, 60, 65, 70, 75, 80,
              42, 48, 52, 58, 62, 68, 72, 78, 82, 88]
}

df = pd.DataFrame(data)

# 2. Explore Dataset
print("Dataset:")
print(df)

print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# Save dataset
df.to_csv("Task3_Regression/student_marks_dataset.csv", index=False)

# 3. Select Features and Target
X = df[["Study_Hours"]]
y = df["Marks"]

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 5. Train Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Predictions
predictions = model.predict(X_test)

results = pd.DataFrame({
    "Study Hours": X_test["Study_Hours"].values,
    "Actual Marks": y_test.values,
    "Predicted Marks": predictions.round(2)
})

print("\nActual vs Predicted Results:")
print(results)

results.to_csv("Task3_Regression/prediction_results.csv", index=False)

# 7. Evaluate Model
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, predictions)

print("\n--- Linear Regression Evaluation ---")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 8. Visualization
plt.figure(figsize=(8, 5))
plt.scatter(X, y, label="Actual Data")
plt.plot(X, model.predict(X), label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Student Marks Prediction - Linear Regression")
plt.legend()
plt.tight_layout()
plt.savefig("Task3_Regression/regression_visualization.png")
plt.show()

print("\nDataset, predictions and visualization saved successfully!")