# Rock vs Mine Prediction Using Machine Learning and Artificial Neural Networks

## Project Overview

This project aims to classify underwater objects as Rock (R) or Mine (M) using sonar signal data.

Two different supervised machine learning approaches are implemented and compared:

1. Logistic Regression
2. Artificial Neural Networks (ANN) using Multi-Layer Perceptron (MLP)

The main objective is to evaluate the performance of traditional machine learning and neural network models on sonar signal classification.

## Dataset

The project uses the Sonar dataset.

- 208 observations
- 60 numerical input features
- 2 target classes:
  - R: Rock
  - M: Mine

## Technologies Used

- Python 3.11
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Models

### 1. Logistic Regression

A traditional supervised classification algorithm.

### 2. Artificial Neural Networks (ANN)

A Multi-Layer Perceptron classifier with:

- Input features: 60
- Hidden Layer 1: 64 neurons
- Hidden Layer 2: 32 neurons
- Activation Function: ReLU
- Optimizer: Adam

## Machine Learning Workflow

1. Dataset Loading
2. Exploratory Data Analysis
3. Feature and Label Separation
4. Train-Test Split
5. Feature Scaling
6. Logistic Regression Training
7. ANN Training
8. Model Evaluation
9. 5-Fold Stratified Cross Validation
10. Model Performance Comparison

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- 5-Fold Cross Validation

## Project Structure

```text
rock-vs-mine-prediction/
├── data/
│   └── sonar data.csv
├── results/
├── main.py
├── logistic_regression.py
├── ann_model.py
├── model_comparison.py
├── requirements.txt
├── environment.yml
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/rock-vs-mine-prediction.git
cd rock-vs-mine-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```

## Results

The project automatically generates:

- Logistic Regression Confusion Matrix
- ANN Confusion Matrix
- Accuracy Comparison Chart
- F1-Score Comparison Chart
- Model Comparison CSV

All generated results are saved in the `results/` directory.

## Future Improvements

- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- Hyperparameter Optimization
- Deep Learning Architectures
- ROC Curve and AUC Analysis

## Author

Machine Learning and Artificial Neural Networks Project
# Rock-vs-Mine-Prediction
