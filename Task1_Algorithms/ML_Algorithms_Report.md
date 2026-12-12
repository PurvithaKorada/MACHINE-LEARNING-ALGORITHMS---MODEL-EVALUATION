# Machine Learning Algorithms

## 1. Logistic Regression

**What is it?**  
Logistic Regression is a supervised Machine Learning algorithm used for classification problems. It predicts the probability of a data point belonging to a particular class.

**How it works:**  
It uses a mathematical function called the sigmoid function to convert predictions into probabilities between 0 and 1. Based on a threshold, it classifies the data into categories.

**Where it is used:**  
- Medical diagnosis
- Spam detection
- Customer churn prediction

**Real-world application:**  
Logistic Regression can predict whether a patient has a particular disease based on medical test results.

**Advantages:**
- Simple and easy to implement.
- Computationally efficient.
- Easy to interpret.

**Limitations:**
- Works best when relationships are approximately linear in the log-odds.
- May not perform well on complex datasets.
- Sensitive to outliers and feature scaling in some situations.

## 2. Decision Tree Classifier

**What is it?**  
A Decision Tree Classifier is a supervised Machine Learning algorithm that classifies data using a tree-like structure of decisions.

**How it works:**  
It splits the dataset into smaller groups based on features. Each internal node represents a decision, each branch represents an outcome, and each leaf represents a final class.

**Where it is used:**
- Healthcare
- Banking
- Customer analysis

**Real-world application:**  
Banks can use Decision Trees to decide whether a customer is eligible for a loan based on income, credit score and other factors.

**Advantages:**
- Easy to understand and visualize.
- Handles numerical and categorical data.
- Requires little data preparation.

**Limitations:**
- Can overfit the training data.
- Small changes in data may create a different tree.
- Deep trees may have poor generalization.

## 3. K-Nearest Neighbors (KNN)

**What is it?**  
K-Nearest Neighbors is a supervised Machine Learning algorithm used for classification and regression. It predicts based on the nearest data points.

**How it works:**  
KNN calculates the distance between a new data point and existing points. It selects the K nearest neighbors and assigns the class that appears most frequently among them.

**Where it is used:**
- Image recognition
- Recommendation systems
- Pattern recognition

**Real-world application:**  
KNN can classify flowers into different species based on measurements such as petal length, petal width, sepal length and sepal width.

**Advantages:**
- Simple to understand.
- No complex training process.
- Useful for classification and regression.

**Limitations:**
- Slow with large datasets.
- Sensitive to feature scaling.
- Performance depends on the selected K value.

## 4. Linear Regression

**What is it?**  
Linear Regression is a supervised Machine Learning algorithm used to predict continuous numerical values.

**How it works:**  
It finds the best-fitting linear relationship between independent variables and a dependent variable. It minimizes the difference between actual and predicted values.

**Where it is used:**
- Sales forecasting
- Price prediction
- Trend analysis

**Real-world application:**  
Linear Regression can predict house prices based on size, location-related features and number of rooms.

**Advantages:**
- Easy to understand and implement.
- Computationally efficient.
- Provides interpretable results.

**Limitations:**
- Assumes a linear relationship.
- Sensitive to outliers.
- May not capture complex patterns.

## Conclusion

Machine Learning algorithms help computers learn patterns from data and make predictions. Logistic Regression, Decision Trees and KNN are useful for classification, while Linear Regression is used for predicting numerical values. Selecting the appropriate algorithm depends on the dataset, problem type and evaluation results.