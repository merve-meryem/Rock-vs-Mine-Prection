
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier


def create_ann_model():

    model = Pipeline([
        ('scaler', StandardScaler()),

        ('classifier', MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            max_iter=2000,
            early_stopping=False,
            random_state=1,
            learning_rate_init=0.001
        ))
    ])

    return model
