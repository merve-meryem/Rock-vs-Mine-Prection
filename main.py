
import pandas as pd

from sklearn.model_selection import train_test_split

from logistic_regression import create_logistic_regression_model
from ann_model import create_ann_model

from model_comparison import (
    evaluate_model,
    cross_validate_model,
    compare_results
)


# 1. Load Dataset
sonar_data = pd.read_csv(
    'data/sonar data.csv',
    header=None
)

print("Dataset loaded successfully!")
print("Dataset shape:", sonar_data.shape)

# 2. Separate Features and Labels
X = sonar_data.drop(columns=60)
Y = sonar_data[60]

print("\nClass Distribution:")
print(Y.value_counts())

# 3. Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.20,
    stratify=Y,
    random_state=1
)

print("\nTraining samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])

# 4. Create Models
logistic_model = create_logistic_regression_model()
ann_model = create_ann_model()

# 5. Evaluate Logistic Regression
logistic_results = evaluate_model(
    logistic_model,
    X_train,
    X_test,
    Y_train,
    Y_test,
    'Logistic Regression'
)

# 6. Evaluate ANN
ann_results = evaluate_model(
    ann_model,
    X_train,
    X_test,
    Y_train,
    Y_test,
    'Artificial Neural Network'
)

# 7. Cross Validation
print("\nCROSS VALIDATION RESULTS")
print("=========================")

logistic_cv = cross_validate_model(
    create_logistic_regression_model(),
    X,
    Y,
    'Logistic Regression'
)

ann_cv = cross_validate_model(
    create_ann_model(),
    X,
    Y,
    'Artificial Neural Network'
)

# 8. Model Comparison
results = [
    logistic_results,
    ann_results
]

compare_results(results)

# 9. Final Result
print("\nCROSS VALIDATION SUMMARY")
print("========================")

print("Logistic Regression CV:", logistic_cv)
print("ANN CV:", ann_cv)

if logistic_cv > ann_cv:
    print("\nLogistic Regression performed better in cross-validation.")
elif ann_cv > logistic_cv:
    print("\nANN performed better in cross-validation.")
else:
    print("\nBoth models achieved the same cross-validation accuracy.")

print("\nProject completed successfully!")
