# Machine Learning Model Comparison – Breast Cancer Classification

## 1. Problem Statement

The objective of this mini-project is to build and compare Machine Learning classification models to classify breast cancer tumors as malignant or benign based on diagnostic features. The project demonstrates how Machine Learning can support data analysis and classification tasks.

## 2. Dataset Description

The Breast Cancer Wisconsin dataset from Scikit-learn was used. It contains 569 records and 30 numerical features related to cell nuclei measurements. The target variable contains two classes: malignant and benign. The dataset was checked for missing values and none were found.

## 3. Data Preprocessing

The dataset was loaded and explored using Pandas. Features and the target variable were separated. The data was divided into 80% training data and 20% testing data. StandardScaler was applied for Logistic Regression to scale the features.

## 4. Models Selected

Two classification models were implemented:

- Logistic Regression
- Decision Tree Classifier

Both models were trained using the training dataset and evaluated using the test dataset.

## 5. Results

Logistic Regression achieved 98.25% accuracy, 98.61% precision, 98.61% recall and 98.61% F1 score.

Decision Tree achieved 91.23% accuracy, 95.59% precision, 90.28% recall and 92.86% F1 score.

## 6. Best Performing Model

Logistic Regression performed better than Decision Tree on the selected test split. It achieved higher accuracy, precision, recall and F1 score. Therefore, Logistic Regression was selected as the better-performing model for this experiment.

## 7. Visualizations

The project includes the following visualizations:

1. Dataset class distribution.
2. Classification model performance comparison.
3. Logistic Regression confusion matrix.
4. Decision Tree confusion matrix.

These visualizations help understand the distribution of the dataset and the performance of both models.

## 8. Limitations and Future Improvements

The dataset may not represent all real-world cases. The project is an educational demonstration and is not intended for medical diagnosis. Future improvements could include cross-validation, hyperparameter tuning, additional classification algorithms and evaluation using different datasets.

## 9. Conclusion

This project demonstrated the Machine Learning workflow from data loading and preprocessing to model training, prediction, evaluation and comparison. Logistic Regression performed better than Decision Tree on this experiment's test split. The project helped develop practical understanding of classification algorithms and model evaluation.

