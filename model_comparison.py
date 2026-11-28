
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.model_selection import StratifiedKFold, cross_val_score


def evaluate_model(model, X_train, X_test, Y_train, Y_test, model_name):

    # Train model
    model.fit(X_train, Y_train)

    # Predictions
    train_prediction = model.predict(X_train)
    test_prediction = model.predict(X_test)

    # Evaluation metrics
    results = {
        'Model': model_name,
        'Training Accuracy': accuracy_score(Y_train, train_prediction),
        'Test Accuracy': accuracy_score(Y_test, test_prediction),
        'Precision': precision_score(
            Y_test, test_prediction, pos_label='M'
        ),
        'Recall': recall_score(
            Y_test, test_prediction, pos_label='M'
        ),
        'F1-Score': f1_score(
            Y_test, test_prediction, pos_label='M'
        )
    }

    print(f"\n{model_name} Classification Report")
    print("-----------------------------------")
    print(classification_report(Y_test, test_prediction))

    # Confusion Matrix
    cm = confusion_matrix(
        Y_test,
        test_prediction,
        labels=['R', 'M']
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Rock', 'Mine'],
        yticklabels=['Rock', 'Mine']
    )

    plt.title(f'{model_name} - Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('Actual Label')
    plt.tight_layout()

    os.makedirs('results', exist_ok=True)

    filename = model_name.lower().replace(' ', '_')
    plt.savefig(f'results/{filename}_confusion_matrix.png')
    plt.close()

    return results


def cross_validate_model(model, X, Y, model_name):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=1
    )

    scores = cross_val_score(
        model,
        X,
        Y,
        cv=cv,
        scoring='accuracy'
    )

    print(f"\n{model_name} 5-Fold Cross Validation")
    print("Individual Scores:", scores)
    print("Mean Accuracy:", scores.mean())
    print("Standard Deviation:", scores.std())

    return scores.mean()


def compare_results(results):

    results_df = pd.DataFrame(results)

    print("\nMODEL PERFORMANCE COMPARISON")
    print("============================")
    print(results_df.to_string(index=False))

    os.makedirs('results', exist_ok=True)

    # Save comparison results
    results_df.to_csv(
        'results/model_comparison.csv',
        index=False
    )

    # Accuracy comparison chart
    plt.figure(figsize=(8, 5))

    results_df.plot(
        x='Model',
        y=['Training Accuracy', 'Test Accuracy'],
        kind='bar',
        figsize=(8, 5)
    )

    plt.title('Logistic Regression vs ANN - Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Model')
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig('results/accuracy_comparison.png')
    plt.close()

    # F1-score comparison
    plt.figure(figsize=(8, 5))

    plt.bar(
        results_df['Model'],
        results_df['F1-Score']
    )

    plt.title('F1-Score Comparison')
    plt.ylabel('F1-Score')
    plt.ylim(0, 1)
    plt.tight_layout()

    plt.savefig('results/f1_comparison.png')
    plt.close()

    print("\nResults saved successfully in the results folder.")
