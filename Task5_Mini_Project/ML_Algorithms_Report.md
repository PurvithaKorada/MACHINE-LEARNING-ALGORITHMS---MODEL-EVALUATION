# Machine Learning Algorithms Report

## 1. Logistic Regression

### What is it?
Logistic Regression is a supervised Machine Learning algorithm used for classification problems. It predicts the probability of an input belonging to a particular class.

### How it works
It uses a mathematical function called the sigmoid function to convert predictions into probabilities between 0 and 1. Based on a threshold, it classifies data into different categories.

### Where it is used
- Binary classification
- Spam detection
- Medical classification
- Customer churn prediction

### Real-world application
Logistic Regression can be used to classify tumors as malignant or benign based on medical measurements.

### Advantages
- Simple and easy to implement.
- Computationally efficient.
- Provides probability-based predictions.
- Works well for linearly separable data.

### Limitations
- May not perform well with complex nonlinear relationships.
- Sensitive to multicollinearity.
- Assumes a linear relationship between features and log-odds.

---

## 2. Decision Tree Classifier

### What is it?
Decision Tree is a supervised Machine Learning algorithm used for classification and regression. It makes decisions using a tree-like structure of conditions.

### How it works
The algorithm splits the dataset into smaller groups based on feature values. It selects splitting conditions to improve class separation using measures such as Gini impurity or entropy.

### Where it is used
- Classification
- Decision-making systems
- Customer segmentation
- Risk analysis

### Real-world application
A bank can use a Decision Tree to decide whether a loan applicant should be approved based on income, credit score and other features.

### Advantages
- Easy to understand and visualize.
- Handles numerical and categorical features.
- Requires little data preprocessing.
- Can capture nonlinear relationships.

### Limitations
- Can overfit the training data.
- Sensitive to changes in the dataset.
- Deep trees may become complex.

---

## 3. K-Nearest Neighbors (KNN)

### What is it?
K-Nearest Neighbors is a supervised Machine Learning algorithm used for classification and regression. It predicts the output based on the nearest data points.

### How it works
KNN calculates the distance between a new data point and existing data points. It selects the K nearest neighbors. For classification, the majority class among these neighbors determines the prediction.

### Where it is used
- Image classification
- Recommendation systems
- Pattern recognition
- Classification problems

### Real-world application
KNN can classify a flower into a species based on measurements such as petal length, petal width, sepal length and sepal width.

### Advantages
- Simple and easy to understand.
- No complex training process.
- Useful for smaller datasets.
- Can handle classification and regression.

### Limitations
- Computationally expensive for large datasets.
- Sensitive to feature scaling.
- Sensitive to the choice of K.
- Performance may decrease with high-dimensional data.

---

## 4. Linear Regression

### What is it?
Linear Regression is a supervised Machine Learning algorithm used to predict continuous numerical values by modeling the relationship between independent variables and a dependent variable.

### How it works
It fits a straight line to the data by minimizing the sum of squared differences between actual and predicted values.

The equation is:

**Y = mX + c**

Where:
- Y = Predicted output
- X = Input feature
- m = Slope
- c = Intercept

### Where it is used
- Price prediction
- Sales forecasting
- Trend analysis
- Numerical prediction

### Real-world application
Linear Regression can predict student marks based on the number of hours they study.

### Advantages
- Simple and easy to implement.
- Easy to interpret.
- Computationally efficient.
- Useful for understanding linear relationships.

### Limitations
- Assumes a linear relationship.
- Sensitive to outliers.
- May not capture complex nonlinear patterns.

---

## Conclusion

Machine Learning algorithms are useful for solving classification and regression problems. Logistic Regression and Decision Tree Classifier are commonly used for classification, KNN makes predictions based on nearby data points, and Linear Regression predicts continuous numerical values. Choosing the appropriate algorithm depends on the dataset, problem type and evaluation results.