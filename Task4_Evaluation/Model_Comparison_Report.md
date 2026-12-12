# Model Evaluation and Comparison

## Classification Model Comparison

Two classification algorithms, Logistic Regression and Decision Tree Classifier, were evaluated using the Breast Cancer Wisconsin dataset.

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression | 98.25% | 98.61% | 98.61% |
| Decision Tree | 91.23% | 95.59% | 90.28% |

### Best Classification Model

Logistic Regression performed better than the Decision Tree Classifier based on the accuracy, precision and recall values reported in the evaluation. Logistic Regression achieved an accuracy of 98.25%, while Decision Tree achieved 91.23%.

Logistic Regression performed well because feature scaling was applied and the model was trained using the selected features. The Decision Tree model is easier to interpret, but its performance was lower on this test split.

### Limitations

- The dataset may not represent all real-world cases.
- Model performance may change with different datasets.
- High accuracy alone does not guarantee reliable predictions in every situation.
- These models are educational demonstrations and are not intended for medical diagnosis.

## Regression Model Evaluation

The Linear Regression model was trained to predict student marks based on study hours.

| Metric | Value |
|---|---:|
| MAE | 1.58 |
| MSE | 2.58 |
| RMSE | 1.60 |
| R² Score | 0.9922 |

### Regression Analysis

The Linear Regression model achieved an R² score of 0.9922. The MAE of 1.58 indicates that the model's predictions differed from actual marks by approximately 1.58 marks on average in the test set.

The low error values and high R² score indicate a strong fit for this small dataset.

### Limitations

- The dataset is small and artificially created for educational purposes.
- The model assumes a linear relationship.
- Study hours alone may not determine student performance.
- Other factors such as attendance, learning environment and preparation may affect marks.

## Conclusion

Based on the evaluation results, Logistic Regression performed better than Decision Tree in the classification task. Linear Regression also performed well on the student marks prediction dataset. Evaluation metrics help us understand model performance and choose suitable Machine Learning algorithms for different problems.