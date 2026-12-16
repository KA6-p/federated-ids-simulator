"""
centralized.py
Baseline: one Perceptron trained on ALL training data pooled together.
"""
from perceptron import Perceptron
from preprocessing import FederatedScaler


class CentralizedTrainer:
    def __init__(self, X_train, y_train, X_test, y_test,
                 batch_size=32, seed=0):
        scaler = FederatedScaler().fit([FederatedScaler.local_stats(X_train)])
        self.X, self.y = scaler.transform(X_train), y_train
        self.X_test, self.y_test = scaler.transform(X_test), y_test
        self.model = Perceptron(X_train.shape[1], batch_size=batch_size, seed=seed)

    def run(self, epochs):
        """Returns test accuracy after each epoch."""
        history = []
        for _ in range(epochs):
            self.model.fit_epochs(self.X, self.y, epochs=1)
            history.append(self.model.accuracy(self.X_test, self.y_test))
        return history